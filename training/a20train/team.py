"""Many machines, one network: everyone trains on their own games and the weights are averaged by the clock.

Members train until the end of each time slot, then write how far their weights moved. The leader
averages the moves, publishes the next weights, and the members go on from those. A member that is
late or gone is left out of that round, and a missing leader only makes the members train on alone.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from .common import load, save

LIVE = (
    "lr",
    "entropy",
    "practice",
    "deck_share",
    "epochs",
    "target_kl",
    "clip",
    "value_lr",
    "anchor_weight",
)  # settings.json may change these


def read(path):
    try:
        return load(path, "cpu")
    except (OSError, RuntimeError, EOFError, ValueError, KeyError):
        return None  # not there, or still being written by another machine


def slot_end(slot):
    """The next end of a slot that leaves at least half a slot to train."""
    return ((time.time() + slot / 2) // slot + 1) * slot


class Member:
    def __init__(self, trainer):
        a = trainer.a
        self.t, self.dir, self.id = trainer, Path(a.team), a.member
        self.slot, self.round = a.slot, -1
        (self.dir / "in").mkdir(parents=True, exist_ok=True)
        self.took = 60.0
        while not self.pull():
            print("Waiting for the leader's first weights", flush=True)
            time.sleep(10)

    def pull(self):
        g = read(self.dir / "global.pt")
        if g is None or g["round"] <= self.round:
            return False
        if g["args"]["arch"] != self.t.a.arch or g["args"]["character"] != self.t.a.character:
            raise SystemExit("The team trains another network or character")
        self.round = g["round"]
        self.t.net.load_state_dict(g["net"])
        self.t.ema.load_state_dict(g["net"])
        self.base = {k: v.clone() for k, v in g["net"].items() if v.is_floating_point()}
        self.t.decisions, self.t.team_round = g["decisions"], self.round
        self.mine = 0
        try:
            live = json.loads((self.dir / "settings.json").read_text(encoding="utf8"))
        except (OSError, ValueError):
            live = {}
        for k in LIVE:
            if k in live and hasattr(self.t.a, k):  # a20train.clone has fewer
                setattr(self.t.a, k, type(getattr(self.t.a, k))(live[k]))
        self.until = g["until"]
        if self.until < time.time():  # no leader for a while: train alone until it is back
            self.until = slot_end(self.slot)
        return True

    def go_on(self, saved):
        """After a restart within a round, keep the training of this round that is not sent yet."""
        number, mine = saved.get("team", [-1, 0])
        if number == self.round and mine:
            self.t.net.load_state_dict(saved["net"])
            self.t.ema.load_state_dict(saved["ema"])
            self.mine = mine

    def after(self, rows, seconds):
        """After an update: is there time for another one in this slot?"""
        self.mine += rows
        self.took = 0.5 * self.took + 0.5 * seconds
        if time.time() + self.took < self.until - self.t.a.margin:
            return
        t = self.t
        now = {k: v.float().cpu() for k, v in t.net.state_dict().items() if k in self.base}
        save(
            self.dir / "in" / f"m{self.id:03d}.pt",
            {
                "round": self.round, "decisions": self.mine,
                "move": {k: (now[k] - v).half() for k, v in self.base.items()},
                "runs": t.report(), "errors": t.errors, "updates": t.updates,
            },
        )  # fmt: skip
        # The leader publishes soon after the slot ends. Without it, keep training from here.
        while time.time() < self.until + self.t.a.patience:
            if self.pull():
                return
            time.sleep(2)
        print(f"No new weights after round {self.round}, going on alone", flush=True)
        self.until = slot_end(self.slot)


def lead(a):
    """Average the members' moves at the end of every slot."""
    root = Path(a.team)
    (root / "in").mkdir(parents=True, exist_ok=True)
    (root / "kept").mkdir(exist_ok=True)
    g = read(root / "global.pt")
    if g is None:
        from .train import Trainer, parser

        args = parser().parse_args(
            ["--arch", a.arch, "--character", a.character, "--init", a.init, "--envs", "1", "--practice", "0",
             "--device", "cpu", "--output", str(Path(a.local) / "first")]
        )  # fmt: skip
        t = Trainer(args)
        net = {k: v.clone() for k, v in t.net.state_dict().items()}
        g = {
            "round": 0,
            "decisions": 0,
            "net": net,
            "ema": net,
            "args": {"arch": a.arch, "character": a.character, "init": a.init},
        }
        g["until"] = slot_end(a.slot)
        save(root / "global.pt", g)
        print("Published the first weights", flush=True)
    g["ema"] = dict(g["ema"])  # the first file holds one set of weights for both
    begin = time.time()
    pool = ThreadPoolExecutor(8)
    while not a.hours or time.time() - begin < a.hours * 3600:
        if (
            g["until"] < time.time() - a.grace
        ):  # the leader was away: the members' last moves still count
            g["until"] = time.time()
        end = g["until"]
        time.sleep(max(0, end - a.grace - time.time()))
        got = {}
        while time.time() < end + a.grace:
            files = [p for p in (root / "in").glob("m*.pt") if p.name not in got]
            for p, r in zip(files, pool.map(read, files)):
                if r and r["round"] == g["round"]:
                    got[p.name] = r
            alive = [
                p for p in (root / "in").glob("m*.pt") if p.stat().st_mtime > end - 2.5 * a.slot
            ]
            if got and len(got) >= len(alive) and time.time() >= end:
                break
            time.sleep(1.5)
        if not got:
            g["until"] = slot_end(a.slot)
            save(root / "global.pt", g)
            continue
        total = sum(r["decisions"] for r in got.values())
        net = g["net"]
        with torch.no_grad():
            for r in got.values():
                bad = any(not torch.isfinite(v).all() for v in r["move"].values())
                if bad:
                    raise SystemExit("A member sent weights that are not finite")
            for k in next(iter(got.values()))["move"]:
                move = sum(r["move"][k].float() * (r["decisions"] / total) for r in got.values())
                net[k] = net[k] + move
            for k, v in net.items():
                g["ema"][k] = g["ema"][k].lerp(v, 1 - a.ema) if v.is_floating_point() else v
        g["round"] += 1
        g["decisions"] += total
        g["until"] = slot_end(a.slot)
        save(root / "global.pt", g)
        row = {"round": g["round"], "decisions": g["decisions"], "members": len(got), "new": total,
               "per_second": round(total / a.slot), "errors": sum(r["errors"] for r in got.values()),
               "who": [int(n[1:4]) for n in sorted(got)],
               "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}  # fmt: skip
        reports = [r["runs"] for r in got.values()]
        for part in ("neow", "practice"):
            sums = {}
            for r in reports:
                for k, v in r[part].items():
                    sums[k] = sums.get(k, 0) + v
            row[part] = sums
        for k in ("entropy", "kl", "explained"):
            row[k] = round(sum(r[k] for r in reports) / len(reports), 4)
        with open(root / "team.jsonl", "a", encoding="utf8") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        if g["round"] % a.keep == 0:
            save(root / "kept" / f"round-{g['round']:05d}.pt", {**g, "updates": g["round"]})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("team", help="a folder that every machine can write to")
    p.add_argument("--arch", default="t256")
    p.add_argument("--character", default="defect")
    p.add_argument("--init", default="")
    p.add_argument("--slot", type=int, default=600, help="seconds per round, the same for everyone")
    p.add_argument(
        "--grace", type=float, default=30, help="how long after a slot members may still arrive"
    )
    p.add_argument("--ema", type=float, default=0.8)
    p.add_argument(
        "--keep", type=int, default=6, help="rounds between the checkpoints that are kept"
    )
    p.add_argument("--hours", type=float, default=0)
    p.add_argument("--local", default="runs/leader")
    lead(p.parse_args())


if __name__ == "__main__":
    main()
