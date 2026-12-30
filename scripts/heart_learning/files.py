"""Small deterministic experiment artifacts. Only complete files become visible."""

import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter


def serialize(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False)


def digest(value):
    return hashlib.sha256(serialize(value).encode()).hexdigest()


def write(path: Path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    if path.suffix == ".gz":
        with (
            temporary.open("wb") as raw,
            gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as f,
        ):
            for row in value:
                f.write((serialize(row) + "\n").encode())
    else:
        temporary.write_text(
            json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf8"
        )
    temporary.replace(path)


def read(path: Path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf8") as f:
            return [json.loads(line) for line in f]
    return json.loads(path.read_text(encoding="utf8"))


class Elapsed:
    """Wall time through the last durable block. Exclude downtime between runs."""

    def __init__(self, path):
        self.path = path
        prior = read(path) if path.exists() else {}
        self.previous = prior.get("seconds", 0)
        self.done = prior.get("done", False)
        self.started = perf_counter()

    def checkpoint(self, *, done=False):
        if self.done:
            return self.previous
        seconds = round(self.previous + (perf_counter() - self.started), 6)
        write(self.path, {"seconds": seconds, "done": done})
        if done:
            self.previous = seconds
            self.done = True
        return seconds
