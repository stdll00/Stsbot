"""Rebuild a character's floor 33 evaluator from the published boss entrances."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from sts_env import EVAL_BIT, train_seed, vocab_names
from sts_env._native import EnvEpisode
from torch.nn import functional as F

from scripts.model_versions import V1_7_MODELS as MODELS
from stsbot.a20.combat_value import TurnFeatures, TurnValue
from stsbot.a20.environment import Runs, config_for
from stsbot.a20.long_train import device_batch, dump
from stsbot.a20.student import Student

SOURCE = Path("experiments/browser-v1.6/encounters.jsonl.gz")
SOURCES = ("act2", "focus")
COHORTS = {"silent": SOURCES, "defect": ("defect",), "watcher": ("watcher",)}
TRAIN_MASTER = 37402511
WIDTH = 384
BOSSES = ["BronzeAutomaton", "Champ", "TheCollector"]
MONSTERS = [vocab_names()["monster"].index(name) + 1 for name in BOSSES]


def boss_hp(obs, schema):
    data = obs["monsters"]
    bosses = np.isin(data[:, :, schema.col("monsters", "monster_id")], MONSTERS)
    return (data[:, :, schema.col("monsters", "hp")].clip(0) * bosses).sum(1)


def character(source):
    return "silent" if source in SOURCES else source


def fold_of(seed):
    if not 0 <= seed < EVAL_BIT:
        raise ValueError("Only training seeds may enter the boss bank")
    return "fit" if seed % 20 < 14 else "dev" if seed % 20 < 17 else "test"


def entrances(source, fold):
    hero = character(source)
    if source not in COHORTS.get(hero, ()) or fold not in ("fit", "dev"):
        raise ValueError("Unexpected training cohort")
    path = (
        SOURCE if hero == "silent" else Path(f"experiments/browser-v1.7/{hero}-encounters.jsonl.gz")
    )
    with gzip.open(path, "rt") as stream:
        for row in map(json.loads, stream):
            if row["source"] == source and row["fold"] == fold:
                seed = row["seed"]
                actual = fold_of(seed)
                if hero != "silent":
                    if seed != train_seed(TRAIN_MASTER, 0, row["index"]):
                        raise ValueError("Unexpected training parent")
                    actual = "fit" if seed % 20 < 17 else "dev"
                if actual != fold:
                    raise ValueError("Boss fights must stay in the training split of their parent")
                yield row


def bank(source, fold, rows=None):
    for row in entrances(source, fold) if rows is None else rows:
        if row["fold"] != fold or (rows is not None and fold_of(row["seed"]) != fold):
            raise ValueError("Invalid parent fold")
        ep = EnvEpisode(config_for(character(source)), row["seed"])
        for move in row["actions"][:-1]:
            if ep.step(move):
                raise ValueError("Incomplete boss entrance")
        yield ep, row["actions"][-1], row["seed"]


@torch.inference_mode()
def collect(root, source, fold, device, *, rows=None, seed=None):
    hero = character(source)
    if seed is None:
        seed = 71200732 + COHORTS[hero].index(source) + 10 * (fold == "dev")
    rng = np.random.default_rng(seed)
    pool = list(bank(source, fold, rows))
    if not pool:
        raise ValueError("No boss entrances in this fold")
    width, steps = WIDTH, 2100 if fold == "fit" else 360
    if hero != "silent":
        steps = 3000 if fold == "fit" else 640
    if rows is not None:
        # Visit every new start before repeating any parent. Keep the original
        # sampling order and rollout budget for published-model reproduction.
        steps = max(360, 2 * len(pool))
        order = list(rng.permutation(len(pool)))
    g = Runs(width, 9831, character=hero, threads=3)
    model = Student.load(MODELS[hero], hero).to(device)
    # The original rollout policy predates the floor 33 head.
    model.city = model.endgame = None
    encode = model.encoder(g.schema)
    sc = g.schema
    fields = {name: sc.col("scalars", name) for name in ("turn", "floor", "decision_kind", "hp")}
    combat = sc.code("decision_kind", "COMBAT_TURN")
    clear = sc.col("events", "combat_won")
    features = TurnFeatures(sc)
    ids = np.zeros(width, dtype=int)
    prev = np.zeros(width, dtype=int)
    maximum = np.zeros(width, dtype=int)
    labels = []
    states = []
    origins = []
    games = won = 0

    def restart(i):
        if rows is not None:
            if not order:
                order.extend(rng.permutation(len(pool)))
            template, move, parent = pool[order.pop()]
        else:
            template, move, parent = pool[rng.integers(len(pool))]
        ids[i] = len(labels)
        labels.append([0, 0, 0, 0, parent])
        prev[i] = 0
        ep = template.copy()
        if rng.random() >= 0.06:
            ep.determinize(int(rng.integers(1, EVAL_BIT)))
        if ep.step(move):
            raise ValueError("Unexpected terminal boss entrance")
        g.env.load_episode(i, ep)
        current = g.observe()
        for key, value in ep.observation().items():
            current[key][i] = value[0]

    for i in range(width):
        restart(i)
    for t in range(steps):
        obs = g.observe()
        scalars = obs["scalars"]
        if (scalars[:, fields["floor"]] != 33).any() or (
            g.env.episode_seeds() & np.uint64(EVAL_BIT)
        ).any():
            raise ValueError("Only Act 2 training fights are allowed")
        hp = boss_hp(obs, sc)
        fresh = prev == 0
        maximum[fresh] = hp[fresh]
        if not maximum.all():
            raise ValueError("Missing boss")
        turn = scalars[:, fields["turn"]]
        changed = np.flatnonzero((prev != turn) & (scalars[:, fields["decision_kind"]] == combat))
        if len(changed):
            states.append(features(obs, changed).astype(np.float16))
            origins.append(ids[changed])
            prev[changed] = turn[changed]
        x = device_batch(encode(obs), device)
        moves = x.actions.gather(1, model(x)[0].argmax(1, keepdim=True))
        out = g.step(moves.flatten().cpu().numpy())
        win = out["events"][:, clear] > 0
        done = win | (out["terminated"] > 0)
        games += int(done.sum())
        won += int(win.sum())
        for i in np.flatnonzero(done):
            # On a loss the engine has already reset. Read the final pre-action boss HP.
            remaining = 0 if win[i] else hp[i]
            life = int(out["scalars"][i, fields["hp"]]) if win[i] else 0
            labels[ids[i]][:4] = [int(win[i]), life, remaining, maximum[i]]
            restart(i)
    ids = np.concatenate(origins)
    outcomes = np.asarray(labels, dtype=np.int64)[ids]
    keep = outcomes[:, 3] > 0
    x = np.concatenate(states)
    states.clear()
    root.mkdir(parents=True, exist_ok=True)
    name = "fresh" if rows is not None else source
    target = root / f"{name}-{fold}.npz"
    temp = target.with_suffix(".tmp.npz")
    np.savez_compressed(
        temp,
        x=x[keep],
        y=outcomes[keep, :4],
        games=games,
        won=won,
        parents=outcomes[keep, 4],
        seed=seed,
    )
    temp.replace(target)
    print(hero, name, fold, games, "fights", keep.sum(), "turns", flush=True)


def balanced_weights(groups):
    """Each group gets equal total weight. Within each group all parents count equally."""
    weights = []
    seen = set()
    for group in groups:
        parents, indices, counts = np.unique(group, return_inverse=True, return_counts=True)
        if not len(parents) or not seen.isdisjoint(parents):
            raise ValueError("Overlapping or empty parent groups")
        seen.update(parents)
        weights.append(1.0 / (len(parents) * counts[indices]))
    weights = np.concatenate(weights)
    return weights / weights.mean()


def dataset(root, fold, device, hero, *, fresh=None):
    x, y, origins = [], [], []
    counts = {}
    sources = (
        {}
        if fold == "test"
        else {
            source: (root, {r["seed"] for r in entrances(source, fold)}) for source in COHORTS[hero]
        }
    )
    if fresh is not None:
        if not fresh[1] or any(fold_of(seed) != fold for seed in fresh[1]):
            raise ValueError("Invalid fresh fold")
        sources["fresh"] = fresh
    if not sources:
        raise ValueError("Test requires fresh parents")
    for source, (folder, expected) in sources.items():
        with np.load(folder / f"{source}-{fold}.npz") as z:
            ids = z["parents"]
            parents = np.unique(ids)
            if ids.ndim != 1 or len(ids) != len(z["y"]) or set(map(int, parents)) != expected:
                raise ValueError("Mixed folds")
            won, hp, left, initial = z["y"].T
            if np.any(initial <= 0) or np.any((won > 0) & (left > 0)):
                raise ValueError("Invalid boss outcome")
            labels = np.column_stack([won, hp.clip(0, 80) / 80, 1 - (left / initial).clip(0, 1)])
            states = z["x"]
            if len(states) != len(ids) or not np.isfinite(states).all():
                raise ValueError("Invalid boss states")
            origins.append(ids)
            x.append(torch.from_numpy(states).to(device))
            y.append(torch.tensor(labels, dtype=torch.float32, device=device))
            counts[source] = {
                "games": int(z["games"]),
                "wins": int(z["won"]),
                "parents": len(parents),
                "states": len(labels),
            }
    weights = None
    if fresh is not None:
        groups = [np.concatenate(origins[:-1]), origins[-1]] if len(origins) > 1 else origins
        weights = torch.tensor(balanced_weights(groups), dtype=torch.float32, device=device)
    return torch.cat(x), torch.cat(y), counts, weights


def fit(root, output, device, epochs, hero="silent", *, fresh=None, seed=71321010):
    torch.manual_seed(seed)
    if fresh is not None and set(fresh) != {"fit", "dev"}:
        raise ValueError("Fit and dev are the only training folds")
    extra = fresh or {}
    x, y, train, w = dataset(root, "fit", device, hero, fresh=extra.get("fit"))
    vx, vy, dev, vw = dataset(root, "dev", device, hero, fresh=extra.get("dev"))
    cols = torch.nonzero(x.amax(0) != x.amin(0)).flatten()
    net = TurnValue(cols).to(device)
    x, vx = (a.index_select(1, cols) for a in (x, vx))
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, fused=device == "cuda")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00015)
    weight = torch.tensor([1.0, 1.1, 0.65], device=device)
    history = []
    best = float("inf")
    print(train, dev, len(cols), flush=True)
    for epoch in range(1, epochs + 1):
        net.train()
        for rows in torch.randperm(len(x), device=device).split(1536):
            logits = net.net(x[rows].float())
            batch_weight = weight if w is None else weight * w[rows, None]
            loss = F.binary_cross_entropy_with_logits(logits, y[rows], weight=batch_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        schedule.step()
        with torch.inference_mode():
            net.eval()
            pred = torch.cat([net.net(b.float()).sigmoid() for b in vx.split(4096)])
            squared = (vy - pred).square()
            errors = (squared if vw is None else squared * vw[:, None]).mean(0)
            score = float((weight * errors).sum())
            history.append({"epoch": epoch, "mse": errors.tolist(), "score": score})
            if score < best:
                best = score
                net.save(output)
            print(epoch, round(score, 6), round(best, 6))
    dump(
        output.with_suffix(".json"),
        {"fit": train, "dev": dev, "columns": len(cols), "history": history, "best": best},
    )
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--character", choices=COHORTS, default="silent")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--reuse", action="store_true", help="Reuse generated turn observations")
    args = parser.parse_args()
    if args.output is None:
        args.output = Path("runs/train-city")
        if args.character != "silent":
            args.output /= args.character
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.reuse:
        for source in COHORTS[args.character]:
            for fold in ("fit", "dev"):
                collect(args.output, source, fold, args.device)
    fit(args.output, args.output / "city.npz", args.device, 18, args.character)


if __name__ == "__main__":
    main()
