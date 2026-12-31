"""Look into a training that does not improve, while it goes on. Nothing of it is changed.

python -m a20train.diagnose FOLDER [--device cuda]

1. How many practice starts are still recorded ones.  2. The run's course.  3. Whether this device plays as the
CPU does.  4. The fixed boss-fight exam with the newest weights.
"""

import argparse
import gzip
import json
import shutil
import tempfile
import time
from pathlib import Path

from sts_env import EVAL_BIT

from .common import device_of, make_env
from .fights import make_policy, play, read_exam

HERE = Path(__file__).parents[1]


def quiet(path):
    """Wait for the time right after a save. On Windows a save fails while someone reads its file."""
    while True:
        age = time.time() - path.stat().st_mtime
        if 20 < age < 420 or age > 1500:  # saved every 10 minutes; older: it does not run any more
            return
        print("waiting for the next save", flush=True)
        time.sleep(20)


def starts(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        record = json.load(f)
    own = record.get("own", {})
    print("1. practice starts: floor, recorded, reached by the training itself")
    for floor, rows in record["starts"].items():
        old = sum(int(r[0]) & EVAL_BIT > 0 for r in rows) if not own else len(rows)
        print(" ", floor, old, len(rows) - old + len(own.get(floor, [])))


def course(path, every=500_000):
    print("2. million decisions | practice won at 16, 33, 50, 55 | act 2, its boss, act 3 | kl")
    last = -1
    for line in path.read_text(encoding="utf8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:  # the line being written
            continue
        if "update" not in r or r["decisions"] // every == last:
            continue
        last = r["decisions"] // every
        won, neow = r["practice"], r.get("neow", {})
        won = [won.get(k, [0, "-"])[1] for k in ("16", "33", "50", "55")]
        reached = [neow.get(k) for k in ("act2", "boss2", "act3")]
        print(f"  {r['decisions'] / 1e6:6.2f} |", *won, "|", *reached, "|", round(r["kl"], 4))


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("folder", type=Path)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--limit", type=int, default=300, help="fights per floor")
    a = p.parse_args()
    quiet(a.folder / "last.pt")
    with tempfile.TemporaryDirectory() as temp:
        for name in ("last.pt", "starts.json.gz"):
            shutil.copyfile(a.folder / name, Path(temp, name))
        starts(Path(temp, "starts.json.gz"))
        course(a.folder / "log.jsonl")
        device = device_of(a.device)
        character, rows = read_exam(HERE / "exam-defect.json.gz", (16, 33, 50), a.limit)
        env = make_env(1, 1, character, 1)
        text = (HERE / "exam-baseline/silent.jsonl").read_text(encoding="utf8")
        known = {(r["floor"], r["index"]): r["won"] for r in map(json.loads, text.splitlines())}
        result = lambda policy, some: {
            (r["floor"], r["index"]): r["won"] for r in play(some, policy, character)
        }
        here = result(
            make_policy("public:silent_sbc3", env, character, device),
            [r for r in rows if r[0] == 33],
        )
        print(
            f"3. the public network at floor 33, {len(here)} fights: won on the CPU, on {device}, same result"
        )
        print(
            " ",
            sum(known[k] for k in here),
            sum(here.values()),
            sum(known[k] == v for k, v in here.items()),
        )
        now = result(make_policy(str(Path(temp, "last.pt")), env, character, device), rows)
        print("4. fights won: floor, by the public network, by the newest weights")
        for floor in (16, 33, 50):
            some = [k for k in now if k[0] == floor]
            print(" ", floor, sum(known[k] for k in some), sum(now[k] for k in some))


if __name__ == "__main__":
    main()
