import os
from pathlib import Path

import numpy as np
import pytest
import torch
from a20train import common, team
from a20train.common import (
    apotheosis,
    build,
    likeliest,
    load_public,
    make_env,
    masked,
    to_device,
    with_mask,
)
from a20train.snapshots import Store, first_steps, write
from a20train.train import CROSSED, Rewards, Trainer, advantages, parser, passes, scaled

here = pytest.mark.skipif(
    "APOTHEOSIS" not in os.environ, reason="needs a checkout of Apotheosis v2.0.0"
)


def args(folder, *more):
    return parser().parse_args(
        [
            "--arch",
            "mlp",
            "--envs",
            "8",
            "--steps",
            "24",
            "--batch",
            "64",
            "--device",
            "cpu",
            "--eval-every",
            "0",
        ]
        + ["--output", str(folder), "--practice", "0", *more]
    )


def test_forced_moves_do_not_change_advantages():
    """A game with forced moves is worth what the same game without them is."""
    gamma, lam = 0.9, 0.8
    rewards = np.array([[1.0], [2.0], [0.5], [4.0], [1.0]], np.float32)
    done = np.array([[0], [0], [0], [1], [0]], bool)
    real = np.array([[1], [0], [1], [0], [1]], bool)
    values = np.array([[0.3], [9.0], [0.7], [9.0], [0.2]], np.float32)
    got = advantages(rewards, done, real, values, np.array([0.6], np.float32), gamma, lam)
    short = advantages(
        np.array([[3.0], [4.5], [1.0]], np.float32),
        np.array([[0], [1], [0]], bool),
        np.ones((3, 1), bool),
        np.array([[0.3], [0.7], [0.2]], np.float32),
        np.array([0.6], np.float32),
        gamma,
        lam,
    )
    assert np.allclose(got[[0, 2, 4]], short)
    assert np.allclose(short[2], 1 + gamma * 0.6 - 0.2)
    assert np.allclose(short[1], 4.5 - 0.7)  # nothing of the next game leaks into this one
    assert np.allclose(short[0], 3 + gamma * 0.7 - 0.3 + gamma * lam * short[1])


def test_every_act_gets_its_own_scale():
    rng = torch.Generator().manual_seed(1)
    floor = torch.tensor([3.0, 16.0, 17.0, 51.0, 56.0]).repeat(200)
    size = torch.tensor([0.01, 0.01, 0.1, 1.0, 5.0]).repeat(200)
    adv, choice = size * torch.randn(1000, generator=rng) + 0.3, torch.ones(1000, dtype=bool)
    whole, apart = scaled(adv, choice), scaled(adv, choice, floor)
    assert whole.std() == pytest.approx(1, abs=1e-3) and whole[floor < 17].std() < 0.05
    for act in (floor < 17, floor == 17, floor == 51, floor == 56):
        assert apart[act].mean() == pytest.approx(0, abs=1e-3)
        assert apart[act].std() == pytest.approx(1, abs=1e-3)
    few = scaled(adv[:20], choice[:20], floor[:20])  # too few to know a scale for each act
    assert torch.equal(few, scaled(adv[:20], choice[:20]))


def test_first_steps_are_fights():
    floors, turns = np.array([15, 16, 16, 16, 17, 33, 33]), np.array([1, 0, 1, 2, 0, 0, 1])
    assert first_steps(floors, turns) == {16: 2, 33: 6}


def test_equal_actions_tie_to_the_first():
    assert likeliest(torch.tensor([[0.0, 3.0, 3.00001], [1.0, 2.0, 2.1]])).tolist() == [1, 2]


def test_rewards_of_a_run_add_up():
    a = parser().parse_args([])
    env = make_env(64, 5, "defect", 2)
    schema, ring = env.schema(), env.alloc_ring(T=2)
    env.reset()
    pay, slot, rng = Rewards(schema, a), 0, np.random.default_rng(0)
    total, start, ended = np.zeros(64), pay.potential(ring["scalars"][0]).copy(), 0
    for _ in range(300):
        mask = ring["mask"][slot]
        action = (rng.random(mask.shape) * (mask > 0)).argmax(1).astype(np.int32)
        before = ring["scalars"][slot].copy()
        slot ^= 1
        env.step(action, out_slot=slot)
        done = ring["terminated"][slot] > 0
        stats = ring["ep_stats"][slot]
        total += pay(before, ring["scalars"][slot], done, stats)
        for i in np.flatnonzero(done):
            floor = stats[i, pay.end_floor]
            keys = before[i, pay.keys].sum()
            due = 0.02 * floor + sum(v for f, v in CROSSED.items() if floor >= f) + 0.05 * keys
            assert total[i] == pytest.approx(due - start[i], abs=1e-4)
            total[i], start[i] = 0, pay.potential(ring["scalars"][slot])[i]
            ended += 1
    assert ended > 50


@here
def test_resuming_goes_on_with_the_same_games(tmp_path):
    t = Trainer(args(tmp_path))
    t.run(4)
    last = {k: v[t.a.steps].copy() for k, v in t.ring.items() if k in t.keep}
    t.checkpoint()
    again = Trainer(args(tmp_path, "--resume"))
    assert (again.decisions, again.updates) == (t.decisions, t.updates)
    for k, v in last.items():
        assert np.array_equal(v, again.ring[k][0]), k
    for a, b in zip(t.net.state_dict().values(), again.net.state_dict().values()):
        assert torch.equal(a, b)
    again.run(1)


@here
def test_settings_that_change_the_policy_are_checked_on_resuming(tmp_path):
    first = Trainer(args(tmp_path, "--sharpen", "2"))
    first.run(1)
    first.checkpoint()
    with pytest.raises(SystemExit):
        Trainer(args(tmp_path, "--resume"))
    more = ["--resume", "--sharpen", "2", "--value-lr", "1e-3"]  # one more group in the optimizer
    again = Trainer(args(tmp_path, *more))
    again.run(1)
    assert again.updates == 2
    with pytest.raises(SystemExit):
        other = args(tmp_path / "b", "--anchor", str(tmp_path / "last.pt"))
        other.character = "watcher"
        Trainer(other)


@here
def test_the_anchor_holds_the_policy(tmp_path):
    """The same games learned with and without the anchor: with it, the policy moves less."""
    start = Trainer(args(tmp_path / "a", "--practice", "0"))
    start.checkpoint("start.pt")
    path, moved = str(tmp_path / "a" / "start.pt"), []
    for weight in ("0", "300"):
        more = ["--anchor", path, "--anchor-weight", weight, "--warmup", "1", "--value-lr", "1e-3"]
        t = Trainer(args(tmp_path / weight, *more, "--lr", "3e-3", "--target-kl", "1000"))
        t.net.load_state_dict(start.net.state_dict())
        t.run(1)
        old, new = start.net.state_dict(), t.net.state_dict()
        assert all(k.startswith("v.") == (not torch.equal(old[k], new[k])) for k in old)
        t.run(4)
        obs = {k: v[0] for k, v in t.ring.items()}
        x = to_device(obs, t.keep, np.arange(8), t.device)
        with torch.no_grad():
            p, q = (torch.log_softmax(masked(n(x)[0], x["mask"]), -1) for n in (start.net, t.net))
        moved.append(float((p.exp() * (p - q)).masked_fill(x["mask"] == 0, 0).sum(-1).mean()))
    assert moved[1] < 0.5 * moved[0]


@here
def test_public_network_plays_as_published():
    from sts_bridge.net import Net

    env = make_env(4, 3, "silent", 2)
    net, tables = build("t256", env)
    load_public(net.eval(), "silent_sbc3")
    ref = Net.load(apotheosis() / "models/silent_sbc3", env.schema())
    ring, slot = env.alloc_ring(T=2), 0
    env.reset()
    for _ in range(25):
        obs = {k: ring[k][slot] for k in env.schema().obs_tables}
        with torch.no_grad():
            x = to_device(obs, with_mask(tables), np.arange(4), "cpu")
            logits = masked(net(x)[0], x["mask"])
        for i in range(4):
            legal = obs["mask"][i] > 0
            want = ref.logits({k: v[i] for k, v in obs.items()}, obs["mask"][i])
            assert np.abs(want - logits[i].numpy())[legal].max() < 1e-3
        slot ^= 1
        env.step(likeliest(logits).numpy().astype(np.int32), out_slot=slot)


@here
def test_leader_averages_by_decisions(tmp_path, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(team.time, "time", lambda: clock[0])
    monkeypatch.setattr(team.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + max(s, 0.1)))
    root = tmp_path / "team"
    (root / "in").mkdir(parents=True)
    zero = {"w": torch.zeros(2), "n": torch.tensor(3)}
    team.save(
        root / "global.pt",
        {"round": 0, "decisions": 0, "net": zero, "ema": zero, "args": {}, "until": 1060.0},
    )
    report = {"neow": {"runs": 1}, "practice": {}, "entropy": 1.0, "kl": 0.0, "explained": 0.0}
    for i, (move, n, r) in enumerate(
        [(1.0, 100, 0), (4.0, 300, 0), (50.0, 100, -1)]
    ):  # the last one is stale
        row = {
            "round": r,
            "decisions": n,
            "move": {"w": torch.full((2,), move).half()},
            "runs": report,
            "errors": 0,
        }
        team.save(root / "in" / f"m{i:03d}.pt", row)
    options = {
        "team": str(root),
        "slot": 60,
        "grace": 5,
        "ema": 0.5,
        "keep": 6,
        "hours": 0.02,
        "arch": "",
        "character": "",
        "init": "",
        "local": "",
    }
    team.lead(type("A", (), options))
    g = team.read(root / "global.pt")
    assert g["round"] == 1 and g["decisions"] == 400
    assert torch.allclose(g["net"]["w"], torch.full((2,), 3.25))
    assert torch.allclose(g["ema"]["w"], torch.full((2,), 1.625))
    assert g["net"]["n"] == 3 and g["until"] > clock[0] - 60


@here
def test_a_restarted_member_keeps_the_round_it_was_in(tmp_path):
    first = Trainer(args(tmp_path / "first"))
    net = first.net.state_dict()
    root = tmp_path / "team"
    root.mkdir()
    until = team.time.time() + 900
    about = {"arch": "mlp", "character": "defect"}
    team.save(
        root / "global.pt",
        {"round": 3, "decisions": 50, "net": net, "ema": net, "args": about, "until": until},
    )
    more = ("--team", str(root), "--slot", "600")
    t = Trainer(args(tmp_path / "m", *more))
    t.run(2)
    again = Trainer(args(tmp_path / "m", *more, "--resume"))
    assert again.team.mine == t.team.mine > 0 and again.team.round == 3
    assert all(torch.equal(a, b) for a, b in zip(t.net.parameters(), again.net.parameters()))
    assert any(not torch.equal(again.net.state_dict()[k], v) for k, v in again.team.base.items())


@here
def test_training_can_start_from_a_checkpoint_of_ours(tmp_path):
    t = Trainer(args(tmp_path / "a"))
    t.run(1)
    path = str(tmp_path / "a/last.pt")
    again = Trainer(args(tmp_path / "b", "--init", path))
    assert again.decisions == 0
    assert all(torch.equal(a, b) for a, b in zip(t.net.parameters(), again.net.parameters()))
    again.run(1)
    assert not again.last["warmup"]
    with pytest.raises(SystemExit, match="--character defect"):
        Trainer(args(tmp_path / "c", "--init", path, "--character", "silent"))


def recorded(path, floors, bit=1 << 63):
    """A file of starts as a20train.snapshots writes them."""
    write(path, "defect", {f: [[str(bit | i), [0] * (i + 1)] for i in range(4)] for f in floors})


def test_own_starts_never_push_out_the_recorded_ones(tmp_path):
    recorded(tmp_path / "given.gz", (33, 50))
    store = Store("defect", tmp_path / "given.gz", size=3)
    for i in range(10):
        store.add(33, i, [0] * i)
    assert store.counts()[33] == [4, 3] and store.counts()[50] == [4, 0]
    assert [r[0] for r in store.own[33]] == ["7", "8", "9"]
    rng = np.random.default_rng(0)
    own = sum(len(store.pick(33, rng)[0]) < 5 for _ in range(1000))
    assert 420 < own < 580
    store.write(tmp_path / "saved.gz")
    again = Store("defect", tmp_path / "given.gz", tmp_path / "saved.gz", size=3)
    assert (again.given, again.own) == (store.given, store.own)


def test_hopeless_starts_fade(tmp_path):
    recorded(tmp_path / "given.gz", (33,))
    store, rng = Store("defect", tmp_path / "given.gz"), np.random.default_rng(0)
    open_fight = store.given[33][0]
    for start in store.given[33]:
        for i in range(40):
            store.note(start, start is open_fight and i % 2)
    drawn = [store.pick(33, rng) is open_fight for _ in range(1000)]
    assert 650 < sum(drawn) < 900


def test_a_file_from_before_the_two_were_kept_apart_is_sorted_out(tmp_path):
    """Own starts had replaced recorded ones there: resuming with --starts brings those back."""
    recorded(tmp_path / "given.gz", (33,))
    recorded(tmp_path / "old.gz", (33,), bit=0)
    store = Store("defect", tmp_path / "given.gz", tmp_path / "old.gz")
    assert store.counts()[33] == [4, 4]


def test_a_file_that_is_being_read_is_replaced_a_little_later(tmp_path, monkeypatch):
    real, tries = os.replace, []

    def busy(a, b):
        tries.append(1)
        if len(tries) < 3:
            raise PermissionError
        real(a, b)

    monkeypatch.setattr(common.os, "replace", busy)
    monkeypatch.setattr(common.time, "sleep", lambda _: None)
    (tmp_path / "a").write_text("new")
    common.replace(tmp_path / "a", tmp_path / "b")
    assert (tmp_path / "b").read_text() == "new" and len(tries) == 3


@here
def test_practice_results_go_to_their_start(tmp_path):
    path = Path(__file__).parents[1] / "exam-defect.json.gz"
    t = Trainer(args(tmp_path, "--practice", "1", "--starts", str(path)))
    t.run(8)
    played = [r for f in t.store.given.values() for r in f if r[2]]
    assert played and sum(r[2] for r in played) == sum(len(q) for q in t.drills.values())
    assert sum(r[3] for r in played) == sum(sum(q) for q in t.drills.values())


def test_passes_take_every_row_once_and_keep_to_the_budget():
    length = torch.tensor([30, 90, 10, 60, 60, 20, 90, 200])
    batch = torch.tensor([7, 0, 1, 2, 4, 6, 5])
    parts = passes(length, batch, 180)
    assert sorted(torch.cat(parts).tolist()) == sorted(batch.tolist())
    assert [len(p) for p in parts] == [1, 2, 3, 1]  # a row longer than the budget goes alone
    assert all(len(p) == 1 or len(p) * int(length[p].max()) <= 180 for p in parts)


@here
def test_fast_learns_the_same_gradient_in_fewer_tokens(tmp_path, monkeypatch):
    """Same games, same batch: sorted passes and the one-step bias change how it is computed, not what."""
    from sts_train.encoding import model

    found, tokens, pack = [], [0, 0], model.pack
    for fast in (0, 1):

        def count(*a, fast=fast):
            tokens[fast] += a[-2] * a[-1]
            return pack(*a)

        more = ["--envs", "16", "--steps", "12", "--batch", "192", "--micro", "64", "--epochs", "1"]
        a = args(tmp_path / str(fast), *more, "--fast" if fast else "--no-fast")
        a.arch = "t128"
        t = Trainer(a)
        t.net.min_bucket = 32
        batch = t.collect()
        assert len(t.length) == batch[-1].sum()
        monkeypatch.setattr(model, "pack", count)
        monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda p, _: torch.ones(()))
        monkeypatch.setattr(t.opt, "step", lambda: None)
        t.update(*batch)
        monkeypatch.setattr(model, "pack", pack)
        assert t.net.buckets == 4
        found.append(
            torch.cat([p.grad.flatten() for p in t.net.parameters() if p.grad is not None])
        )
    assert float((found[0] - found[1]).norm() / found[0].norm()) < 0.01  # 16-bit sums round
    assert tokens[1] < tokens[0]


@here
def test_the_one_step_bias_is_the_plain_one():
    from a20train.common import one_step_bias
    from sts_train.encoding.model import Block

    torch.manual_seed(0)
    block = Block(64, 4)
    for p in (block.beta_same, block.beta_src, block.beta_sib, block.beta_intent):
        torch.nn.init.normal_(p)
    same, src, sib, intent = (torch.rand(4, 3, 1, 9, 9) > 0.7).float()
    hidden = torch.zeros(3, 1, 1, 9)
    hidden[1, ..., 6:] = float("-inf")
    for other in (intent, None):
        plain = Block.relation_bias(block, same.clone(), src, sib, hidden, other)
        quick = one_step_bias(block, same.clone(), src, sib, hidden, other)
        seen = torch.isfinite(plain)
        torch.testing.assert_close(quick[seen], plain[seen])
        assert (quick[~seen] < -9000).all()


def test_a_second_training_waits_for_the_card(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(common.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(common.tempfile, "gettempdir", lambda: str(tmp_path))
    first, waits = common.claim_gpu("cuda"), []

    def sleep(seconds):
        waits.append(seconds)
        if len(waits) == 2:
            first.close()

    monkeypatch.setattr(common.time, "sleep", sleep)
    second = common.claim_gpu("auto")
    assert second and len(waits) == 2
    assert capsys.readouterr().out.count("waiting") == 1
    assert common.claim_gpu("cpu") is None
    second.close()


def test_pytorch_may_not_reserve_the_whole_card(monkeypatch):
    shares = []
    monkeypatch.setattr(common.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(common.torch.cuda, "set_per_process_memory_fraction", shares.append)
    assert common.device_of("cuda").type == "cuda"
    assert shares == [common.GPU_SHARE] and common.GPU_SHARE < 0.9
    common.device_of("cpu")
    assert len(shares) == 1
