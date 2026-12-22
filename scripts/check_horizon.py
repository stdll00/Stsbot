"""Verify the encounter trials, their development games and the paired Neow draws."""

import json
from pathlib import Path

import numpy as np
from sts_env import EVAL_BIT, replay_games, train_seed, vocab_names
from sts_env._native import EnvEpisode

from scripts import seed_audit
from scripts.check_double import ROOT as DOUBLE
from scripts.check_double import draw_seeds
from scripts.model_versions import MODELS, check_versions
from scripts.train_city import fold_of
from scripts.version_stats import paired_interval, summarize
from stsbot.a20.environment import Runs, config_for

ROOT = Path("experiments/search-v1.10")
FIRST = {"ironclad": 58, "silent": 33, "defect": 33, "watcher": 56}
HEROES = ("silent", "defect", "watcher")
VERSION = "v1.10"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def assignments(plan):
    """Each character gets a prefix of the same two independently drawn seed lists."""
    if (
        list(plan["masters"]) != ["draw1", "draw2"]
        or plan["counts"] != {"ironclad": 12, "silent": 768, "defect": 768, "watcher": 2048}
        or plan["primary"] != {"ironclad": 57, "silent": 34, "defect": 34, "watcher": 57}
        or plan["baseline"] != {h: "v1.9.1" if h == "watcher" else "v1.7" for h in MODELS}
        or plan["candidates"]
        != {
            "silent": [{"trials": 4, "turns": 2}],
            "defect": [{"trials": 4, "turns": 1}],
            "watcher": [{"trials": 4, "turns": 3}, {"trials": 8, "turns": 2}],
        }
    ):
        raise ValueError("Unexpected search plan")
    prior = read(DOUBLE / "draws.json")
    confirmation = read(DOUBLE / "confirm.json")
    masters = {
        **{"old_" + k: v for k, v in prior["masters"].items()},
        **confirmation["masters"],
        **plan["masters"],
    }
    seeds = draw_seeds(masters, prior["count"], prior["previous_draws"])
    return [
        (panel, h, i, seeds[panel][i])
        for panel in plan["masters"]
        for h in MODELS
        for i in range(plan["counts"][h])
    ]


def score_start(row, schema):
    """Replay the original public prefix once. Branch only when entering the target fight."""
    hero, seed = row["hero"], row["seed"]
    if not 0 <= seed < EVAL_BIT or fold_of(seed) == "test" or not row["prefix"]:
        raise ValueError("Expected a training start")
    floor = schema.col("scalars", "floor")
    hp = schema.col("monsters", "hp")
    game = EnvEpisode(config_for(hero), seed)
    for move in row["prefix"]:
        if game.step(move):
            raise ValueError("Terminal prefix")
    if game.observation()["scalars"][0, floor] != FIRST[hero]:
        raise ValueError("Unexpected training encounter")
    results = []
    for actions in row["moves"]:
        if not actions:
            raise ValueError("No moves in encounter")
        ep = game.copy()
        for move in actions[:-1]:
            if ep.step(move):
                raise ValueError("Actions after terminal state")
        before = ep.observation()
        if before["scalars"][0, floor] != FIRST[hero]:
            raise ValueError("Moves exceeded the intended encounter")
        remaining = int(before["monsters"][0, :, hp].clip(0).sum())
        terminal = ep.step(actions[-1])
        if ep.truncated:
            raise ValueError("Truncated combat")
        if hero == "watcher":
            if not terminal or ep.terminal not in ("VICTORY", "DEATH"):
                raise ValueError("Unfinished Heart fight")
            won = int(ep.terminal == "VICTORY")
        else:
            if not terminal and ep.observation()["scalars"][0, floor] != 34:
                raise ValueError("Unfinished City encounter")
            won = int(not terminal)
        results.append((won, 0 if won else remaining))
    return results


def development_sources():
    """Reconstruct the eligible parents without consulting outcomes."""
    earlier = {}
    for hero in ("silent", "defect"):
        path = ROOT.parent / "generalization-v1.7" / hero / "fresh.jsonl.gz"
        for row in seed_audit.read_rows(path):
            if row["fold"] == "dev":
                earlier[hero, row["seed"]] = row["actions"]
    for name in ("fresh", "previous"):
        for row in seed_audit.read_rows(DOUBLE / "watcher" / f"{name}.jsonl.gz"):
            if row["fold"] != "test":
                earlier["watcher", row["seed"]] = row["actions"]
    extra = {
        (hero, train_seed(spec["master"], 0, i))
        for hero, spec in read(ROOT / "development.json").items()
        for i in range(spec["starts"])
    }
    if len(extra) != 512 + 6144 or not extra.isdisjoint(earlier):
        raise ValueError("Invalid development seeds")
    return earlier, extra


def development(plan):
    earlier, extra = development_sources()
    additional = {h: [] for h in HEROES}
    schemas = {h: Runs(1, 1, character=h).schema for h in HEROES}
    totals = {h: [] for h in HEROES}
    seen = set()
    for name in ("city-dev", "heart-dev"):
        for row in seed_audit.read_rows(ROOT / f"{name}.jsonl.gz"):
            h = row["hero"]
            if (h == "watcher") != (name == "heart-dev") or (h, row["seed"]) in seen:
                raise ValueError("Inconsistent training parent")
            key = h, row["seed"]
            seen.add(key)
            if key not in extra:
                prefix = earlier.get(key)
                if not prefix or row["prefix"][: len(prefix)] != prefix:
                    raise ValueError("Unknown development parent")
            additional[h].append(key in extra)
            if len(row["moves"]) != 1 + len(plan["candidates"][h]):
                raise ValueError("Missing candidate sequence")
            totals[h].append(score_start(row, schemas[h]))
    if len(totals["silent"]) != 273 or len(totals["defect"]) != 200 or len(totals["watcher"]) != 53:
        raise ValueError("Incomplete development set")
    scores = {}
    for h, rows in totals.items():
        values = np.array(rows)
        wins = values[:, :, 0].sum(0).tolist()
        remaining = values[:, :, 1].sum(0).tolist()
        pick = max(range(1, len(wins)), key=lambda i: (wins[i], -remaining[i]))
        scores[h] = {"count": len(rows), "wins": wins, "budget": plan["candidates"][h][pick - 1]}
        delta = values[:, pick, 0] - values[:, 0, 0]
        scores[h]["gained"] = int((delta > 0).sum())
        scores[h]["lost"] = int((delta < 0).sum())
        if any(additional[h]):
            subset = values[additional[h], :, 0]
            scores[h]["additional"] = {"count": len(subset), "wins": subset.sum(0).tolist()}
        if h == "watcher":
            scores[h]["remaining"] = remaining
    return scores


def charts(plan, groups):
    result = []
    for h in MODELS:
        versions = [plan["baseline"][h]]
        if h in HEROES:
            versions.append(VERSION)
        arrays = []
        for panel in plan["masters"]:
            pair = np.asarray(groups[panel, h])
            if not np.array_equal(
                np.minimum(pair[:, 0], FIRST[h]), np.minimum(pair[:, 1], FIRST[h])
            ):
                raise ValueError("Changed outcome before the test encounter")
            arrays.append(pair[:, : len(versions)])
        data = summarize(h, versions, np.concatenate(arrays))
        data["stages"] = [v for v in data["stages"] if v["floor"] >= min(55, FIRST[h])]
        for v in data["stages"]:
            v["draws"] = [(x >= v["floor"]).sum(0).tolist() for x in arrays]
            if len(versions) > 1 and sum(v["rows"][1][1:]) >= 10:
                v["interval"] = paired_interval(v["rows"][1], data["count"]).round(2).tolist()
        result.append({"panel": "horizon", "primary": plan["primary"][h], **data})
    return result


def results():
    plan = read(ROOT / "plan.json")
    groups = seed_audit.grouped_floors(
        assignments(plan), seed_audit.read_rows(ROOT / "rows.jsonl.gz")
    )
    return charts(plan, groups)


def history():
    """Keep previously observed Heart starts out of the two fresh draws."""
    originals = (
        r
        for name in ("combined", "confirm")
        for r in seed_audit.read_rows(DOUBLE / f"{name}.jsonl.gz")
        if r["hero"] == "watcher" and r["floors"][1] >= 56
    )
    wins = [0, 0]
    count = 0
    rows = seed_audit.read_rows(ROOT / "history.jsonl.gz")
    for orig, r in zip(originals, rows, strict=True):
        if (
            seed_audit.row_key(orig) != seed_audit.row_key(r)
            or (orig["actions"][1] or orig["actions"][0]) != r["actions"][0]
            or orig["floors"][1] != r["floors"][0]
            or orig["hearts"][1] != r["hearts"][0]
        ):
            raise ValueError("Mismatched historical Heart fight")
        count += 1
        for i, win in enumerate(r["hearts"]):
            wins[i] += win
    if count != 58:
        raise ValueError("Missing historical Heart fight")
    return {"starts": count, "wins": wins}


def by_boss():
    """Post-hoc diagnostics only. The policy selection never reads these outcomes."""
    names = [""] + vocab_names()["monster"]
    schemas = {h: Runs(1, 1, character=h).schema for h in ("silent", "defect")}
    grouped = {}
    for row in seed_audit.read_rows(ROOT / "rows.jsonl.gz"):
        hero = row["hero"]
        if hero not in schemas or row["floors"][0] < 33:
            continue
        schema = schemas[hero]
        actions = np.asarray(row["actions"][0], np.int32)
        obs = schema.alloc_rows(len(actions), tables=["scalars", "mask", "monsters"])
        result = replay_games(
            config_for(hero),
            [int(row["seed"])],
            actions,
            [0, len(actions)],
            None,
            obs,
            num_threads=1,
        )
        if result["status"][0] or result["t"][0] != len(actions):
            raise ValueError("Invalid City replay")
        entry = np.flatnonzero(obs["scalars"][:, schema.col("scalars", "floor")] == 33)[0]
        boss = names[obs["monsters"][entry, 0, 0]]
        grouped.setdefault((hero, boss), []).append(row["floors"])
    for (hero, boss), rows in sorted(grouped.items()):
        wins = np.array(rows) >= 34
        yield hero, boss, len(rows), wins.sum(0).tolist()


def main():
    info = check_versions()
    plan = read(ROOT / "plan.json")
    dev = development(plan)
    if dev != read(ROOT / "selection.json"):
        raise ValueError("Budget selection differs from the training records")
    if any(dev[h]["budget"] != info["searchTrial"][h]["budget"] for h in HEROES):
        raise ValueError("Changed search budget")
    if history() != info["searchTrial"]["watcher"]["history"]:
        raise ValueError("Incorrect historical Heart results")
    seed_audit.replay(seed_audit.read_rows(ROOT / "history.jsonl.gz"), shared_until=FIRST)
    report = results()
    if report != info["searchAudit"]:
        raise ValueError("Published report differs from the recorded results")
    for item in report:
        print(item["hero"], item["count"], [s["rows"] for s in item["stages"]], flush=True)
    seed_audit.replay(seed_audit.read_rows(ROOT / "rows.jsonl.gz"), shared_until=FIRST)
    for hero, boss, count, wins in by_boss():
        print(hero, boss, count, wins, flush=True)
    print("Verified every search comparison", flush=True)


if __name__ == "__main__":
    main()
