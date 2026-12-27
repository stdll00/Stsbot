"""Compare public beam decisions with all first differences in the 13 Watcher losses."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from scripts import watcher_lines as study
from scripts.verify_watcher_lines import replay
from scripts.watcher_misses import forks, losses
from stsbot.a20.heart_beam import HeartBeam
from stsbot.a20.review import describe, restore, snapshot


class ObservedBeam(HeartBeam):
    """Watch the very same pruning and selection code used by the original policy."""

    def __init__(self, game, *, force=None, scale=1):
        super().__init__(game, "deep")
        self.force = force
        self.width *= scale
        self.carry_width *= scale
        self.cuts = Counter()
        self.survived = np.zeros((self.trials, len(self.allowed)), dtype=bool)

    def _search(self, turn, mask, legal):
        if self.force is not None:
            mask = mask & (np.arange(len(mask)) == self.force)
        return super()._search(turn, mask, legal)

    def _prune(self, sample, scores, bucket, opening, *, carry):
        keep = super()._prune(sample, scores, bucket, opening, carry=carry)
        dropped = np.ones(len(scores), dtype=bool)
        dropped[keep] = False
        same_key = np.isin(bucket * self.trials + sample, bucket[keep] * self.trials + sample[keep])
        for i in np.flatnonzero(dropped):
            self.cuts[int(sample[i]), int(opening[i]), carry, bool(same_key[i])] += 1
        return keep

    def _record(self, best, samples, first, scores, finished, dead):
        live = finished & ~dead
        self.survived[samples[live], first[live]] = True
        super()._record(best, samples, first, scores, finished, dead)

    def _select(self, best, legal):
        self.best = best
        self.legal = legal
        return super()._select(best, legal)

    def results(self, action):
        values = self.best[:, action]
        regrets = self._regrets(self.best, self.legal)
        if regrets is None or action not in self.legal:
            raise ValueError("No comparable action")
        regret = regrets[:, self.legal == action].mean()
        return {
            "status": [
                "live" if live else "loss_only" if np.isfinite(score) else "missing"
                for live, score in zip(self.survived[:, action], values, strict=True)
            ],
            "scores": [round(float(v), 3) if np.isfinite(v) else None for v in values],
            "regret": round(float(regret), 3),
            "rank": 1 + int((regrets.mean(0) < regret - 1e-8).sum()),
            "cuts": {
                label: [self.cuts[t, action, carry, same] for t in range(self.trials)]
                for label, carry, same in [
                    ("depth_width", False, False),
                    ("depth_duplicate", False, True),
                    ("carry_width", True, False),
                    ("carry_duplicate", True, True),
                ]
            },
        }


def search(turn, **options):
    beam = ObservedBeam(study.game, **options)
    beam.turns = 4 - turn if turn <= 3 else 2
    move = beam.choose()
    if move is None or not hasattr(beam, "best") or study.game.env.pool_live:
        raise ValueError("Expected an ordinary public decision")
    return beam, move


def diagnose(case):
    game = study.game
    ep = study.entrance(case["source"])
    played = case["played"]
    if replay(game, ep, played, "continued")[0]:
        raise ValueError("Expected a loss")
    for label, moves in case["known"].items():
        if not replay(game, ep, moves, label)[0]:
            raise ValueError("Expected a valid victory")
    for (i, other), sources in forks(played, case["known"]).items():
        restore(game, ep)
        for action in played[:i]:
            if game.step([action])["terminated"][0]:
                raise ValueError("Terminal prefix")
        obs = snapshot(game)
        turn = int(obs["scalars"][study.s["turn"]])
        beam, move = search(turn)
        if move != played[i]:
            raise ValueError("Different public move")
        row = {
            "seed": case["seed"],
            "hp": case["hp"],
            "step": i + 1,
            "turn": turn,
            "sources": sources,
            "chosen": int(move),
            "name": describe(obs, move),
            "alternative": other,
            "target": describe(obs, other),
            "selected": beam.results(move),
        }
        if other not in beam.legal:
            yield {**row, "excluded": True}
            continue
        wide, pick = search(turn, scale=2)
        isolated, _ = search(turn, force=other)
        scores = beam.best.copy()
        scores[:, other] = np.maximum(scores[:, other], isolated.best[:, other])
        yield {
            **row,
            "shared": beam.results(other),
            "wide": wide.results(other),
            "picked_wide": pick == other,
            "isolated": isolated.results(other),
            "picked_if_rescored": beam._select(scores, beam.legal) == other,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/watcher-lines/forks.json"))
    args = parser.parse_args()
    study.setup()
    rows = []
    for case in losses(study.game.schema):
        for row in diagnose(case):
            print(
                row["seed"],
                row["turn"],
                row["step"],
                row["name"],
                row["target"],
                [
                    row[k]["status"].count("live")
                    for k in ("shared", "wide", "isolated")
                    if k in row
                ],
                row.get("picked_wide"),
                row.get("picked_if_rescored"),
                flush=True,
            )
            rows.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
