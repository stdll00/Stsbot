"""Play the published Silent policies on a local CPU, using the browser's seed format."""

import argparse
import hashlib
import json
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.model_versions import check_versions
from scripts.seed_pages import bundle_students
from stsbot.a20.environment import Runs
from stsbot.a20.review import V

ALPHABET = "0123456789ABCDEFGHIJKLMNPQRSTUVWXYZ"


def parse_seed(value):
    code = value.strip().upper().replace("O", "0")
    if not 1 <= len(code) <= 13 or not all(c in ALPHABET for c in code):
        raise argparse.ArgumentTypeError("Expected a 1–13 character seed")
    seed = 0
    for c in code:
        seed = seed * 35 + ALPHABET.index(c)
    if seed >= 1 << 64:
        raise argparse.ArgumentTypeError("Seed exceeds 64 bits")
    return seed


def metadata(game):
    schema = game.schema
    return {
        "v": V,
        "tables": [(k, v.dtype.str, v.shape[1:]) for k, v in game.observe().items()],
        "columns": {k: [c.name for c in v.columns] for k, v in schema.tables.items()},
        "enums": schema.enums,
    }


class NativeSearch:
    """Back the browser's batched lookahead with one native game and isolated branches."""

    def __init__(self, game, *, record=False):
        self.game = game
        self.branches = None
        self.steps = [] if record else None

    def advance(self, request):
        env = self.game.env
        indices, actions, seeds = request.T.astype(np.int64)
        block = env.alloc_pool_block(len(indices))
        if self.branches is None:
            assert (seeds >= 0).all()
            roots, failed = env.pool_roots(np.zeros_like(indices), seeds, strict=False)
            if len(failed):
                return None
            self.branches = env.pool_expand(roots, actions, block)
        else:
            assert (seeds == -1).all()
            env.pool_step(self.branches[indices], actions, block)
        if block["error_code"].any() or block["truncated"].any():
            raise RuntimeError("Invalid search branch")
        tables = (*self.game.schema.obs_tables, "events", "terminated")
        raw = b"".join(block[k].tobytes() for k in tables)
        if self.steps is not None:
            self.steps.append(
                {"request": request.tolist(), "sha256": hashlib.sha256(raw).hexdigest()}
            )
        return raw

    def predict(self, policy, obs):
        if self.steps is not None:
            self.steps = []
        try:
            return policy(obs)
        finally:
            self.branches = None
            self.game.env.pool_clear()


def play(seed, release, directory, load_policy):
    game = Runs(1, 2026, [seed], character="silent")
    bridge = NativeSearch(game)
    policy = load_policy(
        metadata(game), "silent", directory, search=release.get("search"), advance=bridge.advance
    )
    moves = []
    searches = changes = 0
    floor = game.schema.col("scalars", "floor")
    while True:
        obs = {k: v[0] for k, v in game.observe().items()}
        answer = bridge.predict(policy, obs)
        search = answer.get("search", {})
        searches += int("trials" in search)
        changes += int(search.get("changed", False))
        # Same precedence as web/combat.mjs. Action zero is valid.
        action = answer.get("keyGuard", {}).get("action", search.get("action", answer.get("guide")))
        if action is None:
            action = np.flatnonzero(obs["mask"])[np.argmax(answer["scores"])]
        if not obs["mask"][action]:
            raise RuntimeError("Illegal recommendation")
        moves.append((int(obs["scalars"][floor]), int(action)))
        if game.step([int(action)])["terminated"][0]:
            return {
                "version": release["version"],
                **game.result(0),
                "searches": searches,
                "changes": changes,
            }, moves


def main():
    manifest = check_versions()
    current = manifest["models"]["silent"]
    releases = [current, manifest["previous"]["silent"], *manifest["archive"]["silent"]]
    versions = {r["version"]: r for r in releases}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=parse_seed, help="Seed as displayed on the browser site")
    parser.add_argument("--version", choices=versions, default=current["version"])
    parser.add_argument("--compare", choices=versions, help="Also play this earlier release")
    parser.add_argument("--actions", action="store_true", help="Include [floor, action] pairs")
    args = parser.parse_args()
    result = {"seed": str(args.seed), "runs": []}
    first = None
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        bundle_students(out)
        load_policy = runpy.run_path(str(out / "policy.py"))["load_policy"]
        for version in dict.fromkeys([args.compare, args.version]):
            if not version:
                continue
            release = versions[version]
            if release["sha256"] != current["sha256"]:
                raise ValueError("Expected shared Silent policy weights")
            stats, moves = play(args.seed, release, out, load_policy)
            if args.actions:
                stats["actions"] = moves
            result["runs"].append(stats)
            if first is not None:
                result["first_difference"] = next(
                    (
                        {"step": i, "floor": a[0], "before": a[1], "after": b[1]}
                        for i, (a, b) in enumerate(zip(first, moves), 1)
                        if a != b
                    ),
                    None,
                )
            first = moves
    print(json.dumps(result, indent=None if args.actions else 2))


if __name__ == "__main__":
    main()
