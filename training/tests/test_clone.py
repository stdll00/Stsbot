import gzip
import json
import os

import numpy as np
import pytest
import torch
from a20train import clone
from a20train.common import make_env, with_mask
from sts_env import VecEnv

here = pytest.mark.skipif(
    "APOTHEOSIS" not in os.environ, reason="needs a checkout of Apotheosis v2.0.0"
)


def random_game(seed, rng):
    """One recorded run in the look-ahead's format, played with random legal moves."""
    env = VecEnv(1, num_threads=1, seed=1, config=clone.config("watcher"))
    env.set_seed_queue(0, [seed])
    schema, ring, slot = env.schema(), env.alloc_ring(T=2), 0
    env.reset()
    moves = []
    while True:
        move = int(rng.choice(np.flatnonzero(ring["mask"][slot, 0])))
        moves.append(move)
        slot ^= 1
        env.step(np.array([move], np.int32), out_slot=slot)
        if ring["terminated"][slot, 0]:
            stats = ring["ep_stats"][slot, 0]
            floor = int(stats[schema.col("ep_stats", "floor")])
            return {"index": seed, "seed": str(seed), "moves": moves, "floor": floor, "heart": 0}


@pytest.fixture(scope="module")
def records(tmp_path_factory):
    folder = tmp_path_factory.mktemp("records")
    rng = np.random.default_rng(3)
    games = [random_game(seed, rng) for seed in range(11, 19)]
    (folder / "a.jsonl").write_text("".join(json.dumps(g) + "\n" for g in games))
    return folder, games


def test_recorded_settings_are_stsbots():
    environment = pytest.importorskip("stsbot.a20.environment")
    assert clone.config("watcher") == environment.config_for("watcher")


def test_reads_the_deep_battle_files(records, tmp_path):
    """There `seed` is the seed of the whole set and `game_seed` the run's own."""
    folder, games = records
    rows = [
        {"seed": 770032, "index": g["index"], "game_seed": int(g["seed"]), "actions": g["moves"]}
        | {"floor": g["floor"], "heart_killed": g["heart"]}
        for g in games
    ]
    path = tmp_path / "deep.jsonl.gz"
    with gzip.open(path, "wt") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))
    read = [dict(r, seed=str(r["seed"])) for r in clone.read(path)]
    assert read == list(clone.read(folder / "a.jsonl"))


def test_returns_add_up(records):
    """Undiscounted, the first state is worth the floors climbed, less the HP it started with."""
    folder, games = records
    env = make_env(1, 1, "watcher", 1)
    schema = env.schema()
    rows = clone.Games([str(folder / "a.jsonl")], schema, ["scalars", "mask"], "watcher", None)
    obs, moves, _, keep = rows.replay(games[:1])
    assert len(moves) == len(games[0]["moves"])
    assert (obs["mask"][keep].sum(1) > 1).all()
    x = obs["scalars"]
    real = obs["mask"].sum(1) > 1
    value = rows.returns(x, real, games[0], False, gamma=1.0)
    hp = 0.3 * x[0, schema.col("scalars", "hp")] / x[0, schema.col("scalars", "max_hp")]
    bosses = sum(v for f, v in clone.CROSSED.items() if games[0]["floor"] >= f)
    assert value[0] == pytest.approx(0.02 * games[0]["floor"] + bosses - hp, abs=1e-3)
    victory = rows.returns(x, real, games[0], True, gamma=1.0)
    assert victory[0] - value[0] == pytest.approx(clone.CROSSED[52], abs=1e-3)


def test_returns_match_the_trainers_targets(records):
    """With values that are right already, the trainer's targets are these returns."""
    from types import SimpleNamespace

    from a20train.train import Rewards, advantages

    folder, games = records
    schema = make_env(1, 1, "watcher", 1).schema()
    rows = clone.Games([str(folder / "a.jsonl")], schema, ["scalars", "mask"], "watcher", None)
    obs, moves, value, _ = rows.replay(games[1:2])
    x, real = obs["scalars"], obs["mask"].sum(1) > 1
    done = np.arange(len(moves)) == len(moves) - 1
    stats = np.zeros_like(schema.alloc_ring(1, len(moves))["ep_stats"][0])
    stats[-1, schema.col("ep_stats", "floor")] = games[1]["floor"]
    weights = SimpleNamespace(
        floor_weight=0.02, boss_weight=1.0, key_weight=0.05, heart_weight=3.0, hp_weight=0.3
    )
    r = Rewards(schema, weights)(x, np.concatenate([x[1:], x[:1]]), done, stats)
    column = lambda v: v[:, None]
    adv = advantages(
        column(r), column(done), column(real), column(value), np.zeros(1, np.float32), 0.9995, 0.95
    )
    assert np.abs(adv[real]).max() < 1e-4


def test_a_wrong_record_is_refused(records):
    folder, games = records
    schema = make_env(1, 1, "watcher", 1).schema()
    rows = clone.Games([str(folder / "a.jsonl")], schema, ["scalars", "mask"], "watcher", None)
    with pytest.raises(SystemExit):
        rows.replay([dict(games[0], seed="999")])


def test_held_out_runs_stay_out(records):
    folder, games = records
    schema = make_env(1, 1, "watcher", 1).schema()
    rows = clone.Games(
        [str(folder / "a.jsonl")],
        schema,
        ["scalars", "mask"],
        "watcher",
        np.random.default_rng(1),
        held=0.5,
    )
    seen = {next(rows.stream)["index"] for _ in range(40)}
    assert seen == {g["index"] for g in games if clone.hash_index(g["index"]) >= 0.5}


def test_nothing_to_learn_from_is_an_error(records):
    folder, _ = records
    schema = make_env(1, 1, "watcher", 1).schema()
    rng = np.random.default_rng(1)
    rows = clone.Games(
        [str(folder / "a.jsonl")], schema, ["scalars", "mask"], "watcher", rng, held=1.1
    )
    with pytest.raises(SystemExit):
        next(rows.stream)
    assert len(rows.kept(3)) == 3


def test_blocks_prepared_ahead_are_the_same_ones(records):
    folder, _ = records
    schema = make_env(1, 1, "watcher", 1).schema()

    def games():
        rng, files = np.random.default_rng(4), [str(folder / "a.jsonl")]
        return clone.Games(files, schema, ["scalars", "mask"], "watcher", rng, runs=3)

    plain, ahead = games(), games().blocks(64)
    for _ in range(4):
        obs, moves, value, keep = plain.block()
        rows = np.array_split(plain.rng.permutation(keep), max(1, round(len(keep) / 64)))
        obs2, moves2, value2, rows2 = next(ahead)
        assert np.array_equal(obs["scalars"], obs2["scalars"])
        assert np.array_equal(moves, moves2) and np.array_equal(value, value2)
        assert all(np.array_equal(a, b) for a, b in zip(rows, rows2, strict=True))
    ahead.close()


@here
def test_learns_the_moves_and_writes_a_team_start(records, tmp_path):
    folder, _ = records
    out = tmp_path / "new" / "clone.pt"
    a = clone.parser().parse_args(
        [str(folder), "--pattern", "*.jsonl", "--arch", "mlp", "--device", "cpu", "--batch", "64"]
        + ["--decisions", "3000", "--lr", "1e-3", "--output", str(out)]
        + ["--exam-every", "5"]
    )
    c = clone.Cloner(a)
    obs, moves, value, keep = c.games.replay(list(clone.read(folder / "a.jsonl"))[:4])
    with torch.no_grad():
        before = float(c.losses(obs, moves, value, keep)[0].mean())
    c.run()
    c.net.eval()
    with torch.no_grad():
        after = float(c.losses(obs, moves, value, keep)[0].mean())
    assert after < before
    first = torch.load(out, weights_only=True)
    assert first["args"]["character"] == "watcher" and first["round"] == 0
    assert set(first["net"]) == set(c.net.state_dict()) and set(with_mask(c.tables)) == set(c.keep)
