"""Self-play from a taught network, unattended: train a stage, grade it, go on only while it helps.

python -m a20train.grow start FOLDER     start or go on, in the background
python -m a20train.grow status FOLDER    how far it is
python -m a20train.grow stop FOLDER      stop; `start` goes on later

Each stage is graded without look-ahead on seed 88001. The policy is held close to the best stage
so far. Two stages in a row without a gain end the training. A better network then plays with deep
look-ahead against the one it started from, on seeds nobody has used.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

from .common import load, save, summary
from .compare import sign_test
from .teach import Course, Failed, Stopped, background, lock, read

ROOT = Path(__file__).resolve().parents[2]
START = ROOT / "models/a20/watcher/network.pt"
RECORDS = (
    "watcher-network/deep-770035.jsonl.gz",
    "watcher-network/deep-770050.jsonl.gz",
    "deep-battles/watcher-deep.jsonl.gz",
)
MILESTONES = (17, 33, 34, 50, 51, 55, 56)


def score(row):
    """Hurdles a run got past. Hearts alone are far too rare to tell two networks apart."""
    return sum(row["floor"] >= f for f in MILESTONES) + 3 * int(row["heart_killed"] > 0)


def gain(before, after):
    """Mean gain in score on the same starts, and how many standard errors it is."""
    old = {r["index"]: score(r) for r in before}
    d = np.array([score(r) - old[r["index"]] for r in after if r["index"] in old], float)
    se = d.std(ddof=1) / np.sqrt(len(d))
    return float(d.mean()), float(d.mean() / se) if se else 0.0


def standing(grades, least=1.0):
    """The best stage so far, and how many stages since then brought nothing."""
    best = 0
    for k in range(1, len(grades)):
        if gain(grades[best], grades[k])[1] >= least:
            best = k
    return best, len(grades) - 1 - best


class Growth(Course):
    def net(self, k):
        return self.dir / f"stage-{k:02}.pt"

    def step(self, name, command, output, **env):
        """Run a command that writes `output` once; the name appears only when it is complete."""
        if output.exists():
            return
        part = output.with_name(f"part-{output.name}")
        part.unlink(missing_ok=True)
        command = [sys.executable, "-u", "-m", *command, "--output", part]
        self.wait(name, self.launch(name, command, **env))
        os.replace(part, output)

    def queue(self):
        """The card is for one training at a time."""
        if not self.a.after:
            return
        log = Path(self.a.after) / "progress.log"
        told = False
        while True:
            lines = log.read_text(encoding="utf8").splitlines() if log.exists() else []
            if lines and ("DONE:" in lines[-1] or "FAILED:" in lines[-1]):
                return
            if not told:
                self.say(f"waiting for DONE in {log}")
                told = True
            if (self.games / "STOP").exists():
                raise Stopped
            time.sleep(30)

    def prepare(self):
        if not self.net(0).exists():
            self.keep(load(self.a.start, "cpu"), 0)
        starts = self.dir / "starts.json.gz"
        if not starts.exists():
            records = [ROOT / "experiments" / r for r in RECORDS]
            command = ["a20train.snapshots", *records, "--character", self.a.character]
            self.step("starts", command, starts)

    def keep(self, record, k):
        """Only the averaged weights: they are what is graded, and what the policy is held to."""
        weights = {n: v.float() if v.is_floating_point() else v for n, v in record["ema"].items()}
        kept = {x: record[x] for x in ("args", "decisions")}
        save(self.net(k), {"net": weights, "ema": weights, **kept})

    def train(self, k, best):
        if self.net(k).exists():
            return
        a, folder = self.a, self.dir / "training"
        last = folder / "last.pt"
        goal = min(a.decisions, k * a.stage)
        if not last.exists() or load(last, "cpu")["decisions"] < goal:
            command = [sys.executable, "-u", "-m", "a20train.train", "--output", folder, "--resume"]
            command += ["--character", a.character, "--arch", "t256", "--init", self.net(0)]
            command += ["--starts", self.dir / "starts.json.gz", "--anchor", self.net(best)]
            command += ["--anchor-weight", a.anchor_weight, "--sharpen", 3.3, "--scale-acts"]
            command += ["--lr", a.lr, "--value-lr", 3e-4, "--entropy", 0.002, "--eval-every", 0]
            command += ["--decisions", a.decisions, "--until", goal, "--save-minutes", 5]
            command += ["--envs", a.envs, "--micro", a.micro, "--device", a.device]
            self.say(f"stage {k}: training up to {goal:,} decisions")
            self.wait("train", self.launch("train", command))
        self.keep(load(last, "cpu"), k)

    def grade(self, k):
        output = self.dir / f"stage-{k:02}-88001.jsonl"
        command = ["a20train.evaluate", self.net(k), "--runs", self.a.grade_runs]
        self.step("grade", [*command, "--device", self.a.device], output)
        return read(output)

    def final(self, best):
        """Both networks with deep look-ahead, on the same unused starts."""
        a, played = self.a, []
        for name, k in (("start", 0), ("best", best)):
            output = self.dir / f"{name}-deep.jsonl"
            command = [sys.executable, "-u", "-m", "a20train.deep", self.net(k), "--character"]
            command += [a.character, "--seed", a.seed, "--runs", a.final_runs]
            command += ["--workers", a.workers, "--output", output]  # it goes on by itself
            self.say(f"{name}: {a.final_runs} runs with deep look-ahead")
            path = os.pathsep.join(map(str, (ROOT / "training", ROOT)))
            self.wait("deep", self.launch("deep", command, PYTHONPATH=path))
            played.append(sorted(read(output), key=lambda r: r["index"]))
        lines = []
        for name, hit in (
            ("act 3", lambda r: r["floor"] >= 34),
            ("Heart reached", lambda r: r["floor"] >= 56),
            ("Heart killed", lambda r: r["heart_killed"] > 0),
        ):
            x, y = ([bool(hit(r)) for r in rows] for rows in played)
            won, lost = sum(q > p for p, q in zip(x, y)), sum(q < p for p, q in zip(x, y))
            lines.append(f"{name} {sum(x)} -> {sum(y)} (p = {sign_test(won, lost):.2g})")
        return ", ".join(lines)

    def run(self):
        a, stop = self.a, self.games / "STOP"
        held = lock(self.dir)
        if held is None:
            raise SystemExit("Already running here")
        stop.unlink(missing_ok=True)
        self.say(f"started, process {os.getpid()}")
        try:
            self.queue()
            self.patient(self.prepare)
            grades = [self.patient(lambda: self.grade(0))]
            self.say(f"stage 0: {summary(grades[0])}")
            best = 0
            for k in range(1, -(-a.decisions // a.stage) + 1):
                self.patient(lambda k=k, best=best: self.train(k, best))
                grades.append(self.patient(lambda k=k: self.grade(k)))
                mean, errors = gain(grades[best], grades[k])
                self.say(f"stage {k}: {summary(grades[k])}")
                self.say(f"stage {k}: {mean:+.3f} hurdles against stage {best}, z = {errors:.1f}")
                best, since = standing(grades)
                if since >= 2:
                    self.say("two stages in a row without a gain: the training ends")
                    break
            if not best:
                self.say("DONE: self-play did not improve the network")
                return
            result = self.patient(lambda: self.final(best))
            self.say(f"DONE: best is {self.net(best).name}; with look-ahead: {result}")
        except Stopped:
            self.say("stopped: start goes on from here")
        except Failed as e:
            self.say(f"FAILED: {e}")
            raise SystemExit(1) from None

    def status(self):
        held = lock(self.dir)
        if held:
            held.close()
        print("not running" if held else "running")
        for name, lines in (("progress.log", 10), ("train.log", 2), ("deep.log", 1)):
            log = self.dir / name
            if log.exists():
                print(*log.read_text(encoding="utf8").splitlines()[-lines:], sep="\n")


def parser():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("command", choices=("start", "run", "status", "stop"))
    p.add_argument("folder")
    p.add_argument("--character", choices=("watcher",), default="watcher")
    p.add_argument("--after", default="", help="an a20train.teach folder to wait for")
    p.add_argument("--start", type=Path, default=START, help="the network to begin with")
    p.add_argument("--decisions", type=int, default=200_000_000)
    p.add_argument("--stage", type=int, default=20_000_000, help="decisions between grades")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--anchor-weight", type=float, default=0.3)
    p.add_argument("--envs", type=int, default=1024)
    p.add_argument("--micro", type=int, default=512)
    p.add_argument("--grade-runs", type=int, default=1024)
    p.add_argument("--seed", type=int, default=770060, help="for the last comparison only")
    p.add_argument("--final-runs", type=int, default=2048)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return p


def main():
    a = parser().parse_args()
    if a.seed in (88000, 88001, 88002):
        raise SystemExit("These seeds are for grading networks, not for the last comparison")
    growth = Growth(a)
    if a.command == "status":
        growth.status()
    elif a.command == "stop":
        (growth.games / "STOP").touch()
        print("Stopping: up to 5 minutes of training are played again later")
    elif a.command == "run":
        growth.run()
    else:
        for need in (a.start, *(ROOT / "experiments" / r for r in RECORDS)):
            if not need.exists():
                raise SystemExit(f"{need} is missing")
        held = lock(growth.dir)
        if held is None:
            raise SystemExit("Already running here")
        held.close()
        process = background(growth.dir, sys.argv[2:], "a20train.grow")
        time.sleep(10)
        print(
            "Failed at once: see run.log" if process.poll() else f"Started, process {process.pid}"
        )
        growth.status()


if __name__ == "__main__":
    main()
