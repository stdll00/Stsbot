"""Search the archived world through turn 12 or 16. Verify every positive witness in the engine."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial

from scripts import watcher_lines as study
from scripts.watcher_archive import primary
from scripts.watcher_recorded_lines import RecordedLines
from stsbot.a20.review import restore


def search(row, *, width=24, carry=12, depth=16, turns=12):
    ep = study.entrance(row)
    if ep is None:
        return None
    game = study.game
    restore(game, ep)
    beam = RecordedLines(game, width=width, carry=carry, depth=depth)
    witness = beam.finish(turns=turns)
    hp = None
    if witness:
        # A win is counted only after executing every action in the original live state.
        restore(game, ep)
        for i, action in enumerate(witness):
            if not game.observe()["mask"][0, action]:
                raise ValueError("Illegal action in witness")
            if bool(game.step([action])["terminated"][0]) != (i + 1 == len(witness)):
                raise ValueError("Invalid terminal action")
        result = game.result(0)
        if not result["heart_killed"]:
            raise ValueError("Invalid victory")
        hp = result["hp"]
    return {
        "seed": str(row["seed"]),
        "actions": witness,
        "last_turn": beam.last_turn,
        "hp": hp,
        "nodes": beam.nodes,
        "invalid": beam.invalid,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", default=3, type=int)
    parser.add_argument(
        "--expanded", action="store_true", help="Wider beam through turn 16 on both panels"
    )
    args = parser.parse_args()
    if args.expanded:
        from scripts.watcher_coverage import sources

        inputs = (row for _, row in sources())
        worker = partial(search, width=72, carry=36, depth=20, turns=16)
        path = study.ROOT / "expanded.jsonl.gz"
        expected = 676
    else:
        inputs = primary()
        worker = search
        path = study.ROOT / "extended.jsonl.gz"
        expected = study.N
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".partial")
    n = won = 0
    with (
        ProcessPoolExecutor(args.workers, initializer=study.setup) as pool,
        gzip.open(tmp, "wt") as f,
    ):
        for r in pool.map(worker, inputs):
            if r is None:
                continue
            n += 1
            won += int(bool(r["actions"]))
            print(json.dumps(r, separators=(",", ":")), file=f)
            if n % 64 == 0:
                print(n, won, flush=True)
    if n != expected:
        raise ValueError("Incomplete archive")
    tmp.replace(path)
    print(n, won)


if __name__ == "__main__":
    main()
