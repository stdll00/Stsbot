"""Check a fixed cross-character hypothesis on training fights alone."""

import json

import numpy as np

from stsbot.a20.heart_value import FEATURES, PRIOR, ValueModel

from .files import digest, read
from .fit import matrix
from .ledger import RECORDS


def shared_weights(model):
    """Retain shared public features. Do not transfer a card, stance or orb valuation."""
    weights = PRIOR.copy()
    for i, name in enumerate(FEATURES):
        if name not in ("calm", "wrath", "divinity", "orbs") and not name.startswith("hand/"):
            weights[i] = model.weights[i]
    return weights


def compare(rows, candidates):
    """Each seed contributes the same total weight, however many lines were found."""
    scores = {key: [] for key in candidates}
    for seed in sorted({r["seed"] for r in rows if r["pairs"]}):
        x, weights = matrix([r for r in rows if r["seed"] == seed], None)
        for name, candidate in candidates.items():
            odds = x @ candidate / 100
            scores[name].append(
                {
                    "seed": seed,
                    "pairs": len(x),
                    "loss": round(float(weights @ np.logaddexp(0, -odds)), 6),
                    "accuracy": round(float(weights @ (odds > 0)), 6),
                }
            )
    result = {}
    for name, cases in scores.items():
        n = len(cases)
        result[name] = {
            "fights": cases,
            "loss": round(sum(r["loss"] for r in cases) / n, 6),
            "accuracy": round(sum(r["accuracy"] for r in cases) / n, 6),
        }
    return result


def report():
    """Use pre-specified archive boundaries so new trials do not revise this result."""
    candidates = {"prior": PRIOR}
    sources = {}
    for name in ("watcher", "ironclad"):
        record = read(RECORDS / name / "study/rounds/000/model.json")
        model = ValueModel.load(record)
        if model.character != name:
            raise ValueError("Different source character")
        candidates[name] = shared_weights(model)
        sources[name] = digest(record)
    candidates["average"] = (candidates["watcher"] + candidates["ironclad"]) / 2
    result = {"source_models": sources}
    for name, through in (("silent", 13), ("defect", 5)):
        root = RECORDS / name / "study/rounds"
        starts = [r for i in range(through) for r in read(root / f"{i:03d}/teacher.jsonl.gz")]
        endings = read(root / "012/endings.jsonl.gz") if name == "silent" else []
        result[name] = {
            "teachers": digest([starts, endings]),
            "through": through,
            "starts": compare(starts, candidates),
            **({"combined": compare(starts + endings, candidates)} if endings else {}),
        }
    return result


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True))
