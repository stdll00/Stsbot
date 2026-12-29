"""Preview a pending Silent A20H reward or inspect future offers from a complete game."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from scripts import silent_copilot
from scripts.play_browser import parse_seed
from scripts.silent_double import seed_text
from scripts.silent_forecast import Pilot, Run, Runner, play
from scripts.silent_horizon_fit import read
from scripts.verify_silent_forecast import check_reward, replay
from stsbot.a20.silent_credit import RewardView
from stsbot.a20.silent_forecast import MAX_CHOICES
from stsbot.a20.silent_rewards import HORIZON, MODES, RewardPanel, decision


@torch.inference_mode()
def preview(log, mode, trials):
    """Run only the branches. Never apply an action to the reviewer's session."""
    if log["ascension"] != 20 or not log["pending"]:
        raise ValueError("Expected a pending Silent A20H card reward")
    game = silent_copilot.restore(log)
    prior = log["pending"]["proposal"]
    d = decision(game.observe(), 0, RewardView(game.schema), prior, mode=mode)
    if d is None:
        raise ValueError("This checkpoint is not a skippable card reward on floors 1–49")
    run = Run(log["index"], int(log["game_seed"]), actions=log["actions"].copy())
    runner = Runner(Pilot(MAX_CHOICES * trials, mode), trials)
    panel = RewardPanel(run, d, trials, resume=False)
    runner.ready.extend(panel.tasks())
    if list(runner.play(())) or run.actions != log["actions"]:
        raise RuntimeError("Preview advanced the main game")
    (entry,) = run.rewards
    check_reward(d, entry, trials)
    return {
        "variant": mode,
        "game_seed": log["game_seed"],
        "at": silent_copilot.token(log),
        "suggestion": d.actions[entry["pick"]],
        "rewards": run.rewards,
    }


def archived(paths, index):
    """Accept one or more modes for a single start, including a saved example bundle."""
    rows = []
    for path in paths:
        before = len(rows)
        for row in read(path):
            if index is None:
                index = row["index"]
            if row["index"] == index:
                if row["variant"] not in MODES:
                    raise ValueError("Expected a card lookahead recording")
                replay([row], Counter())
                rows.append(row)
        if len(rows) == before:
            raise ValueError(f"No matching game in {path}")
    if len({r["game_seed"] for r in rows}) != 1 or len({r["variant"] for r in rows}) != len(rows):
        raise ValueError("Use distinct modes on the same game")
    return rows


def first_disagreement(rows):
    """Show the first diverging choice while the games still share an identical history."""
    if len(rows) < 2:
        return None
    for i, entries in enumerate(zip(*(row.get("rewards", ()) for row in rows))):
        step = entries[0]["step"]
        if any(e["step"] != step or e["cards"] != entries[0]["cards"] for e in entries):
            break
        if any(r["actions"][:step] != rows[0]["actions"][:step] for r in rows[1:]):
            break
        if len({e["pick"] for e in entries}) > 1:
            return i
    return None


def report(rows):
    return {
        "seed": seed_text(rows[0]["game_seed"]),
        "horizon": HORIZON,
        "focus": first_disagreement(rows),
        "runs": [
            {
                **{
                    k: row[k]
                    for k in ("variant", "at", "suggestion", "floor", "heart_killed")
                    if k in row
                },
                "rewards": row.get("rewards", []),
            }
            for row in rows
        ],
    }


def html(data):
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return template.replace("__REPORT__", payload)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--game", type=parse_seed, help="Play a full browser-format seed")
    source.add_argument("--session", type=Path, help="Read-only preview of a copilot checkpoint")
    source.add_argument("--input", type=Path, nargs="+", help="Inspect forecast .jsonl.gz files")
    p.add_argument("--index", type=int, help="Index in --input (default first)")
    p.add_argument(
        "--mode", choices=MODES, help="Default rewards. Other modes use hidden information"
    )
    p.add_argument("--trials", type=int, choices=range(2, 17))
    p.add_argument("--html", type=Path, help="Write a standalone viewer instead of full JSON")
    args = p.parse_args()
    if args.input and (args.mode or args.trials):
        p.error("Recordings already specify their mode and trials")
    if args.index is not None and not args.input:
        p.error("--index requires --input")
    if args.html and (
        args.html.suffix.lower() != ".html"
        or any(
            src and args.html.resolve() == src.resolve()
            for src in [args.session, *(args.input or [])]
        )
    ):
        p.error("Use a separate .html destination")
    torch.set_num_threads(1)
    mode, trials = args.mode or "rewards", args.trials or 4
    try:
        if args.input:
            rows = archived(args.input, args.index)
        elif args.session:
            rows = [preview(json.loads(args.session.read_bytes()), mode, trials)]
        else:
            (row,) = play([(0, args.game)], mode, trials)
            rows = [dict(row, variant=mode)]
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    data = report(rows)
    if args.html:
        args.html.parent.mkdir(parents=True, exist_ok=True)
        args.html.write_text(html(data), encoding="utf8")
        for run in data["runs"]:
            run["rewards"] = len(run["rewards"])
        data["html"] = str(args.html)
    print(json.dumps(data, ensure_ascii=False))


if __name__ == "__main__":
    main()
