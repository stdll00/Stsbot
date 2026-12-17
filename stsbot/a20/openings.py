"""Find promising Pandora openings. Keep this selected sample out of win-rate estimates."""

import argparse
import csv
import heapq
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sts_env import eval_seeds

from ..cli import positive, seed_value
from .characters import SEARCH_CHARACTERS
from .environment import Runs
from .evaluate import play_indices, summarize
from .silent import POISON
from .student import Student
from .tactics import BOSS_SWAP, CARDS, RELICS, SOURCE, VERB


def opening_score(character, cards):
    """Rank only the visible transformed deck, with no route, RNG or outcome data."""
    count = Counter(cards)
    if character == "silent":
        poison = sum(count[c] for c in POISON)
        return (
            16 * count["Wraith Form v2"]
            + 10 * (count["Noxious Fumes"] + count["Corpse Explosion"])
            + 8 * (count["Adrenaline"] + count["After Image"])
            + 5 * (count["Leg Sweep"] + count["Backflip"] + count["Malaise"])
            + 4 * min(3, poison)
            + 10 * min(2, count["Catalyst"]) * (poison >= 2)
            + 8 * ("Burst" in count and "Catalyst" in count)
            - 25 * (poison == 0)
        )
    if character == "watcher":
        wrath = count["Tantrum"] > 0
        calm = "InnerPeace" in count or "FearNoEvil" in count
        draw = "Adaptation" in count
        return (
            20 * wrath
            + 12 * calm
            + 18 * draw
            + 15 * (wrath and draw)
            + 12 * (draw and calm)
            + 16 * count["MentalFortress"]
            + 13 * count["TalkToTheHand"]
            + 12 * (count["Scrawl"] + count["Vault"] + count["Wallop"])
            + 8 * (count["CutThroughFate"] + count["FlurryOfBlows"] + count["EmptyMind"])
        )
    if character == "defect":
        frost = sum(count[c] for c in ("Glacier", "Cold Snap", "Chill", "Coolheaded", "Rainbow"))
        focus = count["Defragment"] + min(count["Core Surge"], count["Biased Cognition"])
        return (
            10 * min(2, frost) * min(2, focus)
            + 8 * count["Defragment"]
            + 10 * count["Echo Form"]
            + 7 * (count["Glacier"] + count["Electrodynamics"] + count["Self Repair"])
            + 5 * (count["Loop"] + count["Seek"] + count["Buffer"] + count["Static Discharge"])
            + 4 * min(3, frost)
            + 3 * (count["Ball Lightning"] + count["Rainbow"])
        )
    raise ValueError(f"Unsupported character: {character}")


def evaluate_openings(character, seed, openings, top, path):
    selected = heapq.nlargest(top, openings, key=lambda item: opening_score(character, item[1]))
    if len(selected) < top:
        raise ValueError(
            f"Only {len(selected)} Pandora swaps found. Increase --scan or reduce --top."
        )
    model = Student.load(Path("models/a20") / character / "specialist.npz", character)
    rows = []
    for j in range(0, top, 100):
        indices = [i for i, _ in selected[j : j + 100]]
        rows.extend(play_indices(model, seed, indices, True, "ascent"))
    by_index = {r["index"]: r for r in rows}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["opening_score", "initial_deck", *rows[0]], lineterminator="\n"
        )
        writer.writeheader()
        for i, deck in selected:
            writer.writerow(
                dict(
                    opening_score=opening_score(character, deck),
                    initial_deck="|".join(deck),
                    **by_index[i],
                )
            )
    print(character, "selected openings only |", summarize(rows))
    print("Winning indices", [r["index"] for r in rows if r["heart_killed"]])


def pandora_decks(character, seed, start, scan):
    """Play just the Neow offer and confirmation for each index in a bounded batch."""
    game = None
    pandora = RELICS.index("Pandora's Box")
    options = np.flatnonzero(VERB == "CHOOSE_OPTION")
    for offset in range(0, scan, 128):
        n = min(128, scan - offset)
        indices = start + offset
        seeds = eval_seeds(seed, n, start=indices)
        if game is None or n != len(game.observe()["mask"]):
            game = Runs(n, seed, seeds, character)
        else:
            for slot, game_seed in enumerate(seeds):
                game.env.set_seed_queue(slot, [game_seed])
            game.env.reset(out_slot=game.slot)
            if not np.array_equal(seeds, game.env.episode_seeds()):
                raise RuntimeError("Engine did not start requested opening seeds")
        initial = game.observe()["mask"]
        if not (initial.sum(1) == 1).all():
            raise RuntimeError("Expected Neow's opening dialogue")
        offer = game.step(initial.argmax(1))
        swap = (offer["options"][:, SOURCE[options], 1] == BOSS_SWAP) & (
            offer["mask"][:, options] != 0
        )
        if not (swap.sum(1) == 1).all():
            raise RuntimeError("Neow boss swap unavailable")
        swapped = game.step(options[swap.argmax(1)])
        boxes = np.flatnonzero((swapped["relics"][:, :, 0] == pandora).any(1))
        if not len(boxes):
            continue
        if not (swapped["mask"][boxes].sum(1) == 1).all():
            raise RuntimeError("Expected Pandora's Box confirmation")
        after = game.step(swapped["mask"].argmax(1))
        deck = game.schema.code("loc", "DECK")
        for i in boxes:
            cards = after["cards"][i]
            yield (
                indices + int(i),
                [CARDS[c[0]] for c in cards[cards[:, 1] == deck] for _ in range(c[3])],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--character", choices=SEARCH_CHARACTERS, required=True)
    parser.add_argument("--seed", type=seed_value, default=2027)
    parser.add_argument("--start", type=seed_value, default=0)
    parser.add_argument("--scan", type=positive, default=10000)
    parser.add_argument("--top", type=positive, default=20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    openings = pandora_decks(args.character, args.seed, args.start, args.scan)
    output = args.output or Path("runs/a20") / args.character / "openings.csv"
    evaluate_openings(args.character, args.seed, openings, args.top, output)
