"""Paths, environment, networks, checkpoints. The character is a setting everywhere."""

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from sts_env import EVAL_BIT, VecEnv, eval_seed  # noqa: F401

CHARACTERS = ("defect", "watcher", "silent", "ironclad")
# The share of the card PyTorch may reserve. It keeps freed memory for later, and passes of ever new
# lengths let that grow past the card. Windows then moves it to main memory: ten times slower, no error.
GPU_SHARE = 0.8
ENC = "meta=1,acts=1,final=1,paths=1,history=1,gold=1,route=1"
# mlp: a stand-in for today's small networks. t128: about 3M weights. t256: the public networks' size.
ARCHS = {
    "mlp": {"model": "mlp", "hidden": 512},
    "t128": {"model": "transformer", "d_model": 128, "layers": 4, "heads": 4},
    "t256": {"model": "transformer", "d_model": 256, "layers": 8, "heads": 8},
}


def apotheosis():
    """The checkout of StS-Apotheosis/Apotheosis at v2.0.0 (its MIT model code and public weights)."""
    root = Path(os.environ.get("APOTHEOSIS", "Apotheosis")).resolve()
    if not (root / "python/sts_train/models.py").is_file():
        raise SystemExit(f"Set APOTHEOSIS to a checkout of Apotheosis v2.0.0 (looked in {root})")
    if str(root / "python") not in sys.path:
        sys.path.insert(0, str(root / "python"))
    return root


def env_config(character):
    if character not in CHARACTERS:
        raise SystemExit(f"Unknown character {character}")
    return {
        "illegal": "raise",
        "stall_turns": 20,
        "turn_stall_plays": 400,
        "caps_lose": True,
        "stall_best": True,
        "revive_turn_cap": 50,
        "invincible_turn_plays": 15,
        "turn_card_plays": 70,
        "decision_cap": 9600,
        "turn_cap": 84,
        "sts": {
            "character": character,
            "episode": "run",
            "content": "masked:implemented",
            "neow_ascension": 20,
            "neow_fraction": 1.0,
            "final_act": True,
            "free_kill": True,
            "gold_escrow": True,
            "match_game_auto": True,
            "auto_claim_potions": True,
            "deck_select_no_potions": True,
            "afterstate_nodes": True,
            "discard_only_for_waiting_potion": True,
            "run_ends_at_kill": True,
            "secret_portal_decline": True,
        },
    }


def make_env(n, seed, character, threads):
    return VecEnv(n, num_threads=threads, seed=seed, config=env_config(character))


def build(arch, env, amp=False):
    apotheosis()
    from sts_train.models import build_agent

    args = dict(ARCHS[arch], value_heads="kind")
    if args["model"] == "mlp":
        args["tables"] = (
            "scalars,cards,cards_b,hand_dmg,monsters,powers,potions,relics,orbs,intents,options,paths"
        )
    else:
        args.update(policy_heads="kind3", stacks="one", enc=ENC, buckets=4, amp=amp)
    return build_agent(args, env.schema(), env)


def one_step_bias(block, same, src, sib, key_bias, intent):
    """`Block.relation_bias` of Apotheosis as one 1x1 convolution in place of nine operations.

    The idea and the measurement are Apotheosis' own (`sts_bridge.search_torch.convolved_bias`, MIT): the same
    numbers, and a whole pass 1.3 times as fast on an RTX 4070. Hidden keys get -1e4 for -inf, since 0 * -inf is
    no number: the softmax gives them 0 either way.
    """
    with torch.autocast(same.device.type, enabled=False):  # the plain form adds in 32 bits too
        maps = getattr(same, "_maps", None)
        if maps is None:  # every block of a pass reads the same relations
            none = torch.zeros_like(same)
            hidden = torch.isinf(key_bias).to(same.dtype).expand(same.shape)
            maps = [same, src, none if sib is None else sib, none if intent is None else intent]
            maps = same._maps = torch.cat([*maps, hidden], 1)
        zero = torch.zeros_like(block.beta_same)
        betas = [
            block.beta_same,
            block.beta_src,
            zero if block.beta_sib is None else block.beta_sib,
            block.beta_intent,
            torch.full_like(zero, -1e4),
        ]
        return torch.nn.functional.conv2d(maps, torch.stack(betas, 1)[:, :, None, None])


def fast_bias(device="cuda"):
    """Use `one_step_bias` for tensors on this kind of device, in every network of the process."""
    from sts_train.encoding.model import Block

    if device == "cuda":  # else the convolution would round the biases
        torch.backends.cudnn.allow_tf32 = False
    plain = getattr(Block.relation_bias, "plain", Block.relation_bias)

    def choose(block, same, *rest):
        return (one_step_bias if same.device.type == device else plain)(block, same, *rest)

    choose.plain = plain
    Block.relation_bias = choose


def load_public(net, name):
    """Start from a public v2.0.0 network. Values are relearned: ours has another reward."""
    path = apotheosis() / "models" / name / "agent.npz"
    with np.load(path, allow_pickle=False) as z:
        state = net.state_dict()
        for key in state:
            if key.startswith("v."):
                continue
            if key not in z.files or tuple(z[key].shape) != tuple(state[key].shape):
                raise SystemExit(f"{name} does not fit this architecture at {key}: use --arch t256")
            state[key] = torch.from_numpy(z[key].copy())
        net.load_state_dict(state)
    with torch.no_grad():
        net.v[-1].weight.mul_(0.1)
        net.v[-1].bias.zero_()


def replace(temp, path):
    """Put a finished file in place. On Windows this fails while anyone reads the old one: try again."""
    for left in reversed(range(60)):
        try:
            return os.replace(temp, path)
        except PermissionError:
            if not left:
                raise
            time.sleep(0.5)


def save(path, record):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    torch.save(record, temp)
    replace(temp, path)


def load(path, device):
    return torch.load(path, map_location=device, weights_only=True)


def load_net(path, env, device, amp=False, raw=False):
    record = load(path, device)
    net, tables = build(record["args"]["arch"], env, amp)
    net.load_state_dict(record["net" if raw else "ema"])
    if device.type == "cuda":
        fast_bias()
    return net.to(device).eval(), tables, record


def hold(path):
    """A lock on this file for as long as this process lives; None when another one has it."""
    f = open(path, "a+")  # noqa: SIM115
    try:
        if os.name == "nt":
            import msvcrt

            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


def claim_gpu(name):
    """Wait until no other training on this machine uses the card: two at once take far longer than in turn."""
    if name == "cpu" or not torch.cuda.is_available():
        return None
    card = "".join(c for c in os.environ.get("CUDA_VISIBLE_DEVICES", "") if c.isalnum())
    path, told = Path(tempfile.gettempdir()) / f"a20train-gpu{card}.lock", False
    while (held := hold(path)) is None:
        if not told:
            print("Another training is using the GPU: waiting for it to end", flush=True)
            told = True
        time.sleep(10)
    return held


def device_of(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("This PyTorch sees no CUDA device")
    if name == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.cuda.set_per_process_memory_fraction(GPU_SHARE)
    return torch.device(name)


def fast16(device):
    """16-bit trunks where they are fast: CUDA, and CPUs with AMX."""
    return device.type == "cuda" or torch.cpu._is_amx_tile_supported()


def to_device(obs, tables, rows, device):
    return {
        k: torch.from_numpy(np.ascontiguousarray(obs[k][rows])).to(device, non_blocking=True)
        for k in tables
    }


def with_mask(tables):
    return list(dict.fromkeys(["scalars", "mask", *tables]))


def masked(logits, mask):
    return logits.float().masked_fill(mask == 0, -1e9)


def likeliest(logits):
    """The first of the best actions: equal cards tie, and rounding must not choose between them."""
    return (logits >= logits.max(-1, keepdim=True).values - 1e-4).to(torch.uint8).argmax(-1)


class Greedy:
    """Whole runs from Neow on fixed seeds, the likeliest legal action every time."""

    def __init__(self, net, tables, character, device, envs, threads):
        self.net, self.tables, self.device = net, with_mask(tables), device
        self.character, self.envs, self.threads = character, envs, threads

    @torch.no_grad()
    def play(self, seed, indices):
        indices = list(indices)
        n = min(self.envs, len(indices))
        env = make_env(n, 1, self.character, self.threads)
        schema = env.schema()
        queues = [indices[i::n] for i in range(n)]
        for i, q in enumerate(queues):
            env.set_seed_queue(i, [int(eval_seed(seed, j)) for j in q])
        ring, slot = env.alloc_ring(T=2), 0
        env.reset()
        left = np.array([len(q) for q in queues])
        rows = []
        stat = {
            k: schema.col("ep_stats", k)
            for k in ("act", "floor", "hp", "heart_killed", "decisions")
        }
        outcome = schema.col("ep_stats", "outcome")
        keys = [schema.col("scalars", f"{c}_key") for c in ("ruby", "emerald", "sapphire")]
        mode = self.net.training
        self.net.eval()
        while left.any():
            obs = {k: ring[k][slot] for k in self.tables}
            mask = obs["mask"]
            actions = mask.argmax(1).astype(np.int32)
            ask = np.flatnonzero((left > 0) & (mask.sum(1) > 1))
            if len(ask):
                x = to_device(obs, self.tables, ask, self.device)
                actions[ask] = likeliest(masked(self.net(x)[0], x["mask"])).cpu().numpy()
            held = obs["scalars"][:, keys].sum(1)
            slot ^= 1
            env.step(actions, out_slot=slot)
            over = (ring["terminated"][slot] > 0) | (ring["truncated"][slot] > 0)
            for i in np.flatnonzero(over & (left > 0)):
                s = ring["ep_stats"][slot, i]
                index = queues[i][len(queues[i]) - left[i]]
                rows.append(
                    dict(
                        index=int(index),
                        game_seed=str(int(eval_seed(seed, index))),
                        **{k: int(s[c]) for k, c in stat.items()},
                        keys=int(held[i]),
                        outcome=schema.enums["outcome"][int(s[outcome])],
                    )
                )
                left[i] -= 1
        self.net.train(mode)
        return sorted(rows, key=lambda r: r["index"])


GOALS = {
    "act2": 17,
    "boss2": 33,
    "act3": 34,
    "boss3a": 50,
    "boss3b": 51,
    "act4": 55,
    "heart_fight": 56,
}


def summary(rows):
    out = {"runs": len(rows), "mean_floor": round(float(np.mean([r["floor"] for r in rows])), 2)}
    out.update({k: sum(r["floor"] >= f for r in rows) for k, f in GOALS.items()})
    out["hearts"] = sum(r["heart_killed"] for r in rows)
    return out


def dump(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
