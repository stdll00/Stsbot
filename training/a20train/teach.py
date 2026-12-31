"""From nothing to a graded network, unattended: look-ahead games on the CPU, then a copy taught on the GPU.

python -m a20train.teach start FOLDER     start or go on, in the background
python -m a20train.teach status FOLDER    how far it is
python -m a20train.teach stop FOLDER      stop; `start` goes on later

Run it from the Stsbot checkout: the games need its own environment (.venv, `uv sync --locked`).
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .common import dump, summary

BASELINE = Path(__file__).parents[1] / "baselines/stsbot-endgame-88001.jsonl"


class Stopped(Exception):
    pass


class Failed(Exception):
    pass


def lock(folder):
    """Held as long as this process lives: two of them would teach two networks into one file."""
    f = open(folder / "lock", "a+")  # noqa: SIM115
    try:
        if os.name == "nt":
            import msvcrt

            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


def read(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf8").splitlines()]


def share(rows, floor=34):
    return sum(r["floor"] >= floor for r in rows) / max(1, len(rows))


class Course:
    def __init__(self, a):
        self.a, self.dir = a, Path(a.folder).resolve()
        self.games = self.dir / "games"
        self.games.mkdir(parents=True, exist_ok=True)

    def say(self, text):
        line = f"{time.strftime('%m-%d %H:%M')} {text}"
        with open(self.dir / "progress.log", "a", encoding="utf8") as f:
            f.write(line + "\n")

    def files(self):
        return sorted(self.games.glob("*.jsonl"))

    def launch(self, name, command, **env):
        with open(self.dir / f"{name}.log", "a", encoding="utf8") as f:
            return subprocess.Popen(
                [str(x) for x in command],
                stdout=f,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                env={**os.environ, "PYTHONUTF8": "1", **env},
            )

    def wait(self, name, process):
        while process.poll() is None:
            if (self.games / "STOP").exists():
                process.terminate()
                process.wait()
                raise Stopped
            time.sleep(2)
        if process.returncode:
            raise Failed(f"{name} failed with code {process.returncode}: see {name}.log")

    def play(self):
        a = self.a
        command = [a.player, "-m", "scripts.deep_battles", "play", "--character", a.character]
        command += ["--side", "deep", "--seed", a.seed, "--episodes", a.runs]
        command += ["--workers", a.workers, "--output", self.games]
        return self.launch("games", command, PYTHONPATH="")

    def teach(self, name, decisions, runs):
        """Teach a copy and grade it on the selection seeds. A finished step is not repeated."""
        a, net, graded = self.a, self.dir / f"{name}.pt", self.dir / f"{name}-88001.jsonl"
        module = [sys.executable, "-u", "-m"]
        if not net.exists():
            part = self.dir / f"{name}.part.pt"
            command = [*module, "a20train.clone", self.games, "--pattern", "*.jsonl"]
            command += ["--character", a.character, "--arch", a.arch, "--init", a.init]
            command += ["--decisions", decisions, "--batch", a.batch, "--lr", a.lr]
            command += ["--device", a.device, "--output", part]
            self.say(f"{name}: teaching {decisions:,} decisions")
            self.wait(name, self.launch(name, command))
            os.replace(part, net)
        if not graded.exists():
            part = self.dir / f"{name}.part.jsonl"
            part.unlink(missing_ok=True)
            command = [*module, "a20train.evaluate", net, "--runs", runs]
            command += ["--device", a.device, "--output", part]
            self.wait(name, self.launch(name, command))
            os.replace(part, graded)
        rows = read(graded)
        self.say(f"{name}: {summary(rows)}")
        return rows

    def early(self):
        """The first runs already tell whether look-ahead play and copying it work at all."""
        a, first = self.a, []
        for f in self.files()[: a.early_files]:
            first += read(f)
        self.say(f"the first {len(first)} look-ahead runs: {share(first):.1%} reach act 3")
        if share(first) < 0.25:
            self.say("WARNING: look-ahead plays worse than measured before (32%)")
        rows = self.teach("early", a.early_decisions, a.early_runs)
        if share(rows) < 0.10:
            self.say("WARNING: the early copy is weak: below 10% in act 3 the plan is in doubt")
        else:
            self.say("the early copy passes: 10% or more reach act 3")

    def patient(self, step):
        """The card may be full for a while, say with a game: try three times, 10 minutes apart."""
        for left in (2, 1, 0):
            try:
                return step()
            except Failed as e:
                self.say(f"{e}, {left} tries left")
                if not left:
                    raise
                for _ in range(120):
                    if (self.games / "STOP").exists():
                        raise Stopped from None
                    time.sleep(5)

    def run(self):
        a, stop, early = self.a, self.games / "STOP", (self.dir / "early-88001.jsonl").exists()
        held = lock(self.dir)
        if held is None:
            raise SystemExit("Already running here")
        stop.unlink(missing_ok=True)
        self.say(f"started, process {os.getpid()}, {len(self.files())} files of games are there")
        games, tries = self.play(), 0
        try:
            while True:
                if stop.exists():
                    raise Stopped
                if not early and len(self.files()) >= a.early_files:
                    early = True
                    try:
                        self.patient(self.early)
                    except Failed:
                        self.say("WARNING: no early check, the games go on")
                if games.poll() is None:
                    time.sleep(5)
                elif games.returncode == 0:
                    break
                elif tries < 3:  # finished batches stay: only the rest is played again
                    tries += 1
                    self.say(f"the games stopped with code {games.returncode}: trying again")
                    games = self.play()
                else:
                    raise Failed("The games keep failing: see games.log")
            rows = self.patient(lambda: self.teach("copy", a.decisions, a.grade_runs))
            before = [r for r in read(BASELINE) if r["index"] < a.grade_runs]
            today = self.dir / "today-88001.jsonl"
            dump(today, before)
            command = [
                sys.executable,
                "-m",
                "a20train.compare",
                today,
                self.dir / "copy-88001.jsonl",
            ]
            self.wait("result", self.launch("result", command))
            better = share(rows) > share(before)
            self.say(
                f"DONE: act 3 {share(rows):.1%} against {share(before):.1%} today, "
                f"{'better' if better else 'not better'}: see result.log"
            )
        except Stopped:
            games.wait()  # every worker finishes the batch it is in
            self.say(f"stopped, {len(self.files())} files of games are kept")
        except Failed as e:
            self.say(f"FAILED: {e}")
            raise SystemExit(1) from None

    def status(self):
        files, a = self.files(), self.a
        done = 4 * len(files)
        held = lock(self.dir)
        if held:
            held.close()
        print("not running" if held else "running")
        print(f"{done} of {a.runs} runs played")
        if len(files) > 1 and done < a.runs:
            recent = [f.stat().st_mtime for f in files]
            recent = sorted(recent)[-200:]
            hours = (a.runs - done) / 4 * (recent[-1] - recent[0]) / (len(recent) - 1) / 3600
            print(f"about {hours:.1f} hours of games left at the recent pace")
        log = self.dir / "progress.log"
        if log.exists():
            print(*log.read_text(encoding="utf8").splitlines()[-8:], sep="\n")


def background(folder, arguments, module="a20train.teach"):
    """Start `run` as a process of its own, at low priority, that outlives this one."""
    command = [sys.executable, "-m", module, "run", *arguments]
    with open(folder / "run.log", "a", encoding="utf8") as f:
        options = {"stdout": f, "stderr": subprocess.STDOUT, "stdin": subprocess.DEVNULL}
        if os.name != "nt":
            return subprocess.Popen(
                ["nice", "-n", "10", *command], start_new_session=True, **options
            )
        flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        flags |= subprocess.BELOW_NORMAL_PRIORITY_CLASS  # what it starts inherits this
        try:
            free = flags | subprocess.CREATE_BREAKAWAY_FROM_JOB
            return subprocess.Popen(command, creationflags=free, **options)
        except OSError:
            print("WARNING: this may end together with the program that started it")
            return subprocess.Popen(command, creationflags=flags, **options)


def parser():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("command", choices=("start", "run", "status", "stop"))
    p.add_argument("folder")
    p.add_argument("--character", choices=("defect",), default="defect")  # BASELINE is its
    p.add_argument("--seed", type=int, default=880033, help="for these games only")
    p.add_argument("--runs", type=int, default=6144)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--player", type=Path, default=None, help="the Python of Stsbot's environment")
    p.add_argument("--arch", default="t256")
    p.add_argument("--init", default="silent_sbc3")
    p.add_argument("--decisions", type=int, default=6_000_000)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--grade-runs", type=int, default=1024)
    p.add_argument("--early-files", type=int, default=256, help="four runs each")
    p.add_argument("--early-decisions", type=int, default=1_300_000)
    p.add_argument("--early-runs", type=int, default=512)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return p


def main():
    a = parser().parse_args()
    if a.seed in (88000, 88001, 88002):
        raise SystemExit("These seeds are for grading")
    a.player = a.player or Path(".venv") / (
        "Scripts/python.exe" if os.name == "nt" else "bin/python"
    )
    a.player = a.player.absolute()  # not resolve(): the link is what makes it an environment
    course = Course(a)
    if a.command == "status":
        course.status()
    elif a.command == "stop":
        (course.games / "STOP").touch()
        print("Stopping: the games end within about five minutes")
    elif a.command == "run":
        course.run()
    else:
        for need in (a.player, Path("scripts/deep_battles.py"), BASELINE):
            if not need.exists():
                raise SystemExit(f"{need} is missing: start this from the Stsbot checkout")
        held = lock(course.dir)
        if held is None:
            raise SystemExit("Already running here")
        held.close()
        process = background(course.dir, sys.argv[2:])
        time.sleep(10)
        print(
            "Failed at once: see run.log" if process.poll() else f"Started, process {process.pid}"
        )
        course.status()


if __name__ == "__main__":
    main()
