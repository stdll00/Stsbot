"""Attach public margins to exactly the existing matched turns of training games."""

from collections import defaultdict

from stsbot.a20.heart_value import PRIOR

from . import battles, teacher
from .files import serialize
from .fit import encode


def jobs(train, evidence, endings):
    return [
        (source, row, ending)
        for (source, row), ending in zip(teacher.ending_jobs(train, evidence), endings, strict=True)
    ]


def contrasts(job):
    source, row, ending = job
    if source["seed"] != row["seed"] or row["seed"] != ending["seed"]:
        raise ValueError("Different training fight for public margins")
    entry, _ = battles.battles.entrance(source)

    def replay(last, expected):
        _, pairs = teacher.labels(entry, row["wins"], row["losses"], endings=last, limits=True)
        # JSON key ordering can change the enumeration of winning paths.
        # Match the exact multiset of original contrasts, including repeats.
        base = encode(({}, [(turn, delta[: len(PRIOR)]) for turn, delta in pairs]))["pairs"]
        by_key = defaultdict(list)
        for old, (_, full) in zip(base, pairs, strict=True):
            by_key[serialize(old)].append(full[len(PRIOR) :].tolist())
        result = []
        for old in expected["pairs"]:
            matches = by_key[serialize(old)]
            if not matches:
                raise ValueError("Different public state contrast")
            result.append(matches.pop())
        if len(result) != len(pairs):
            raise ValueError("Missing public state contrast")
        return result

    return {"seed": row["seed"], "starts": replay(False, row), "endings": replay(True, ending)}


def attach(evidence, endings, extra):
    matched = [row for row in evidence if row["labels"]]
    if any(row["pairs"] and not row["labels"] for row in evidence):
        raise ValueError("Missing branch labels for public margins")
    result = []
    for name, rows in (("starts", matched), ("endings", endings)):
        for row, record in zip(rows, extra, strict=True):
            if row["seed"] != record["seed"] or len(row["pairs"]) != len(record[name]):
                raise ValueError("Misaligned public margins")
            result.append(dict(row, margins=record[name], ending=name == "endings"))
    return result
