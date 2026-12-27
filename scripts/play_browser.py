"""Play the published A20H policies on a local CPU, using the browser's seed format."""

import argparse
import hashlib
import json
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.model_versions import (
    MODELS,
    boss_release,
    check_versions,
    combined_release,
    deck_release,
    double_release,
    power_release,
    search_release,
    stance_release,
    supply_release,
    trial_release,
)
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


def ironclad_policy(game, release, bridge):
    from scripts.browser.protect import make_protection
    from stsbot.a20 import heart

    screen = game.schema.col("scalars", "decision_kind")
    protect = make_protection(game.schema, bridge.advance) if release.get("search") else None

    def predict(obs):
        kind = int(obs["scalars"][screen])
        action = heart.select(obs, kind)
        restriction = protect(obs) if protect else None
        if restriction and action in restriction[0]:
            reason = restriction[0][action]
            action = heart.select(dict(obs, mask=restriction[1]), kind)
            return {"keyGuard" if reason != "lethal" else "rescue": {"action": action}}
        return {"guide": action}

    return predict


def play(
    seed,
    release,
    directory,
    load_policy,
    hero="silent",
    *,
    prefix=(),
    start_floor=33,
    ascension=20,
    wrap=None,
):
    game = Runs(1, 2026, [seed], character=hero, ascension=ascension)
    bridge = NativeSearch(game)
    if hero == "ironclad":
        policy = ironclad_policy(game, release, bridge)
    else:
        previous = release["family"] != MODELS[hero].stem
        policy = load_policy(
            metadata(game),
            hero,
            directory,
            previous=previous,
            search=release.get("search"),
            advance=bridge.advance,
        )
    if wrap is not None:
        policy = wrap(game, policy)
    moves = []
    searches = changes = key_assists = rescues = 0
    floor = game.schema.col("scalars", "floor")
    heart_hp = heart_potions = None
    # These encounters have no persistent search state carried from earlier rooms.
    if prefix:
        if hero == "ironclad" or start_floor not in (33, 34, 50, 53, 54, 55, 56):
            raise ValueError("Expected a supported student encounter")
        for action in prefix:
            stage = int(game.observe()["scalars"][0, floor])
            if stage >= start_floor or game.step([action])["terminated"][0]:
                raise ValueError("Invalid encounter prefix")
            moves.append((stage, action))
        if game.observe()["scalars"][0, floor] != start_floor:
            raise ValueError(f"Expected a floor-{start_floor} entrance")
    while True:
        obs = {k: v[0] for k, v in game.observe().items()}
        if heart_hp is None and obs["scalars"][floor] == (56 if ascension == 20 else 55):
            heart_hp = int(obs["scalars"][game.schema.col("scalars", "hp")])
            potions = obs["potions"][:, game.schema.col("potions", "potion_id")]
            heart_potions = int((potions > 0).sum())
        answer = bridge.predict(policy, obs)
        search = answer.get("search", {})
        searches += int("trials" in search)
        changes += int(search.get("changed", False))
        key_assists += int("keyGuard" in answer)
        rescues += int("rescue" in answer)
        # Same precedence as web/combat.mjs. Action zero is valid.
        priority = answer.get("keyGuard") or answer.get("rescue") or search
        action = priority.get("action", answer.get("guide"))
        if action is None:
            action = np.flatnonzero(obs["mask"])[np.argmax(answer["scores"])]
        if not obs["mask"][action]:
            raise RuntimeError("Illegal recommendation")
        moves.append((int(obs["scalars"][floor]), int(action)))
        if game.step([int(action)])["terminated"][0]:
            return {
                "version": release["version"],
                **game.result(0),
                "heart_start_hp": heart_hp,
                "heart_start_potions": heart_potions,
                "searches": searches,
                "changes": changes,
                "key_assists": key_assists,
                "rescues": rescues,
            }, moves


def main():
    manifest = check_versions()
    options = argparse.ArgumentParser(add_help=False)
    options.add_argument("--character", choices=MODELS, default="silent")
    hero = options.parse_known_args()[0].character
    parser = argparse.ArgumentParser(description=__doc__, parents=[options])
    parser.add_argument("--teacher", type=Path, default=Path("runs/a20/teacher"))
    current = manifest["models"][hero]
    releases = [current, manifest["previous"][hero], *manifest["archive"].get(hero, [])]
    if trial := trial_release(manifest, hero):
        releases.append(trial)
    if double := double_release(manifest, hero):
        releases.append(double)
    if combined := combined_release(manifest, hero):
        releases.append(combined)
    if trial := search_release(manifest, hero):
        releases.append(trial)
    if supplies := supply_release(manifest, hero):
        releases.append(supplies)
    for variant in (deck_release, boss_release, power_release, stance_release):
        if experiment := variant(manifest, hero):
            releases.append(experiment)
    versions = {r["version"]: r for r in releases}
    parser.add_argument("seed", type=parse_seed, help="Seed as displayed on the browser site")
    parser.add_argument("--version", choices=versions, default=current["version"])
    parser.add_argument("--compare", choices=versions, help="Also play this earlier release")
    parser.add_argument("--actions", action="store_true", help="Include [floor, action] pairs")
    args = parser.parse_args()
    if hero == "ironclad":
        import torch

        from stsbot.a20 import heart

        torch.set_num_threads(1)
        heart.prepare(args.teacher, hero)
        heart._init(args.teacher, MODELS[hero], hero)
    result = {"character": hero, "seed": str(args.seed), "runs": []}
    first = None
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        bundle_students(out)
        load_policy = runpy.run_path(str(out / "policy.py"))["load_policy"]
        for version in dict.fromkeys([args.compare, args.version]):
            if not version:
                continue
            release = versions[version]
            stats, moves = play(args.seed, release, out, load_policy, hero)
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
