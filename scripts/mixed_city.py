"""Train a floor-33 candidate on published and freshly sampled starts, grouped by parent."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sts_env import EVAL_BIT, train_seed
from sts_env._native import EnvEpisode

from scripts.model_versions import CITY_VALUES
from scripts.model_versions import V1_7_MODELS as MODELS
from scripts.seed_audit import draw_master
from scripts.train_city import COHORTS, SOURCE, collect, dataset, fit, fold_of
from stsbot.a20.combat_value import TurnValue
from stsbot.a20.environment import CONFIG, Runs, config_for
from stsbot.a20.keys import KeyGuard
from stsbot.a20.long_train import device_batch, dump
from stsbot.a20.student import Student

FOLDS = ("fit", "dev", "test")


def training_seeds(hero, master, count):
    if not 2**61 <= master < 2**62 or count < 1:
        raise ValueError("Invalid training plan")
    seeds = [train_seed(master, 0, i) for i in range(count)]
    path = (
        SOURCE if hero == "silent" else Path(f"experiments/browser-v1.7/{hero}-encounters.jsonl.gz")
    )
    with gzip.open(path, "rt") as stream:
        reserved = {r["seed"] for r in map(json.loads, stream)}
    if (
        len(set(seeds)) != count
        or not reserved.isdisjoint(seeds)
        or any(s & EVAL_BIT for s in seeds)
    ):
        raise ValueError("New starts must be unique, unseen training seeds")
    return seeds


@torch.inference_mode()
def fresh_entrances(hero, seeds, device, width=256, *, target=33):
    """Play new training starts up to the first decision of the requested boss."""
    if target not in (33, 50):
        raise ValueError("Expected floor 33 or 50")
    width = min(len(seeds), width)
    g = Runs(width, 9831, seeds[:width], character=hero, threads=2)
    model = Student.load(MODELS[hero], hero).to(device)
    encode = model.encoder(g.schema)
    floor = g.schema.col("scalars", "floor")
    index = np.arange(width)
    lengths = np.zeros(width, dtype=int)
    actions = np.empty((width, CONFIG["decision_cap"]), dtype=np.int32)
    cursor = width
    guard = KeyGuard(g.schema) if target == 50 else None

    def infer(view):
        x = device_batch(encode(view), device)
        return x.actions.gather(1, model(x)[0].argmax(1, keepdim=True)).flatten().cpu().numpy()

    while (active := index < len(seeds)).any():
        obs = g.observe()
        view = obs if active.all() else {k: v[active] for k, v in obs.items()}
        moves = obs["mask"].argmax(1)
        moves[active] = infer(view)
        if guard is not None:
            guard.correct(obs, active, moves, infer)
        actions[active, lengths[active]] = moves[active]
        lengths += active
        out = g.step(moves)
        done = out["terminated"] > 0
        arrived = (~done) & (out["scalars"][:, floor] == target)
        for i in np.flatnonzero(active & (arrived | done)):
            n = int(index[i])
            if arrived[i]:
                if int(g.env.episode_seeds()[i]) != seeds[n]:
                    raise ValueError("Seed drift at boss entrance")
                yield {
                    "seed": seeds[n],
                    "index": n,
                    "fold": fold_of(seeds[n]),
                    "actions": actions[i, : lengths[i]].tolist(),
                }
            else:
                g.result(i)
            index[i] = cursor
            lengths[i] = 0
            if cursor < len(seeds):
                ep = EnvEpisode(config_for(hero), seeds[cursor])
                g.env.load_episode(i, ep)
                for key, value in ep.observation().items():
                    out[key][i] = value[0]
                cursor += 1


def plan_and_seeds(root, hero):
    plan = json.loads((root / "mix.json").read_text(encoding="utf8"))
    if (
        plan["hero"] != hero
        or plan["policy"] != hashlib.sha256(MODELS[hero].read_bytes()).hexdigest()
    ):
        raise ValueError("Base policy changed since generating the bank")
    return plan, training_seeds(hero, plan["master"], plan["starts"])


def generate(root, hero, count, device, *, resume=False):
    root.mkdir(parents=True, exist_ok=True)
    path = root / "mix.json"
    if path.exists() and not resume:
        raise FileExistsError(f"{path} already exists. Use --resume or a new directory")
    if not path.exists():
        plan = {
            "hero": hero,
            "policy": hashlib.sha256(MODELS[hero].read_bytes()).hexdigest(),
            "starts": count,
            "master": draw_master(),
            "device": device,
        }
        with path.open("x", encoding="utf8") as stream:
            json.dump(plan, stream, indent=2)
    plan, seeds = plan_and_seeds(root, hero)
    if (root / "fresh.jsonl.gz").exists():
        return
    print(hero, plan, flush=True)
    counts = dict.fromkeys(FOLDS, 0)
    with gzip.open(root / "entrances.tmp", "wt") as stream:
        for row in fresh_entrances(hero, seeds, device):
            counts[row["fold"]] += 1
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    (root / "entrances.tmp").replace(root / "fresh.jsonl.gz")
    print(hero, "fresh parents", counts, flush=True)


def load_parents(root, hero):
    plan, seeds = plan_and_seeds(root, hero)
    parents = {fold: [] for fold in FOLDS}
    seen = set()
    with gzip.open(root / "fresh.jsonl.gz", "rt") as stream:
        for row in map(json.loads, stream):
            n = row["index"]
            if (
                not 0 <= n < len(seeds)
                or n in seen
                or row["seed"] != seeds[n]
                or row["fold"] != fold_of(seeds[n])
                or not row["actions"]
            ):
                raise ValueError("Duplicate or misplaced training parent")
            seen.add(n)
            parents[row["fold"]].append(row)
    if not all(parents.values()):
        raise ValueError("Need more starts for a nonempty three-way split")
    return plan, parents


@torch.inference_mode()
def evaluate(root, hero, device, held_out, candidate):
    x, y, counts, w = dataset(root, "test", device, hero, fresh=held_out)
    result = {"test": counts}
    for name, path in (("published", CITY_VALUES[hero]), ("candidate", candidate)):
        net = TurnValue.load(path).to(device)
        pred = torch.cat([net(b.float()).sigmoid() for b in x.split(4096)])
        errors = ((pred - y).square() * w[:, None]).mean(0)
        result[name] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "mse": errors.tolist(),
            "score": float(errors @ errors.new_tensor([1.0, 1.1, 0.65])),
        }
    return result


def train(root, hero, device):
    plan, parents = load_parents(root, hero)
    master = plan["master"]
    original = COHORTS[hero]
    for source in original:
        for fold in ("fit", "dev"):
            if not (root / f"{source}-{fold}.npz").exists():
                collect(root, source, fold, device)

    def sample(fold):
        rows = parents[fold]
        seed = train_seed(master, 1, FOLDS.index(fold))
        path = root / f"fresh-{fold}.npz"
        if not path.exists():
            collect(root, original[0], fold, device, rows=rows, seed=seed)
        with np.load(path) as data:
            if int(data["seed"]) != seed:
                raise ValueError("Rollout seed mismatch")
        return root, {r["seed"] for r in rows}

    fresh = {fold: sample(fold) for fold in ("fit", "dev")}
    # Neither the published model nor these candidates use the test parents to
    # select initialization, epoch, threshold, or search budget.
    selected = root / "selection.json"
    if not selected.exists():
        scores = {}
        for seed in (71321010, train_seed(master, 2, 0) % 2**32):
            path = root / f"init-{seed}.npz"
            scores[path.name] = fit(root, path, device, 18, hero, fresh=fresh, seed=seed)
        best = min(scores, key=scores.get)
        dump(
            selected,
            {
                "dev": scores,
                "candidate": best,
                "sha256": hashlib.sha256((root / best).read_bytes()).hexdigest(),
            },
        )
    choice = json.loads(selected.read_text(encoding="utf8"))
    candidate = root / choice["candidate"]
    if choice["sha256"] != hashlib.sha256(candidate.read_bytes()).hexdigest():
        raise ValueError("Selected weights changed")
    result = evaluate(root, hero, device, sample("test"), candidate)
    dump(root / "test.json", result)
    print(hero, result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--character", choices=COHORTS)
    parser.add_argument("--starts", type=int, default=3072)
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--resume", action="store_true", help="Use the saved draw and cached rollouts"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    for hero in [args.character] if args.character else COHORTS:
        root = args.root / hero
        generate(root, hero, args.starts, args.device, resume=args.resume)
        if not (root / "test.json").exists():
            train(root, hero, args.device)


if __name__ == "__main__":
    main()
