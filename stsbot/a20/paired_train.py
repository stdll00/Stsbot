"""Fine-tune the three small policies on the stronger of two plays per training seed."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from sts_env import EVAL_BIT, layout, train_seed
from torch.nn import functional as F

from ..cli import positive, seed_value
from .apprentice import collect_from, examples
from .characters import PROFILES, SEARCH_CHARACTERS
from .imitate import agreement, batches
from .student import OFFSETS, Student
from .tactics import CARDS

# General card interactions observed in the three Heart kills. No recorded
# evaluation action, deck, RNG state or index is fed to the learner.
SYNERGY = {
    "defect": (
        "Defragment",
        "Glacier",
        "Coolheaded",
        "Echo Form",
        "Core Surge",
        "Biased Cognition",
    ),
    "watcher": ("Adaptation", "MentalFortress", "TalkToTheHand", "Tantrum", "Vigilance", "Vault"),
    "silent": (
        "Wraith Form v2",
        "After Image",
        "Noxious Fumes",
        "Deadly Poison",
        "Catalyst",
        "Burst",
    ),
}


def choose_games(base, candidate, character, seed, episodes):
    """Choose once per whole game. A tie preserves the existing teacher."""
    if len(base) != episodes or len(candidate) != episodes:
        raise ValueError("Incomplete paired demonstrations")
    chosen = []
    for i, pair in enumerate(zip(base, candidate, strict=True)):
        expected = int(train_seed(seed, 0, i))
        for name, record in zip(("specialist", "ascent"), pair, strict=True):
            PROFILES[character].check(record)
            if record["seed"] & EVAL_BIT or record["seed"] != expected or record["teacher"] != name:
                raise ValueError("Unexpected training seed or teacher")
            if (
                record["ascension"] != 20
                or record["illegal_actions"]
                or record["start_floor"] != 0
                or record["decisions"] != len(record["actions"])
                or bool(record["heart_killed"])
                != (record["act"] == 4 and record["outcome"] == "VICTORY")
            ):
                raise ValueError("Invalid A20H demonstration")
        chosen.append(max(pair, key=lambda r: (r["heart_killed"], r["act"], r["floor"])))
    return chosen


def weights(data, character):
    """Upweight decisions about build-defining cards, including when to pass."""
    wanted = torch.tensor([CARDS.index(c) + OFFSETS[1] for c in SYNERGY[character]])
    legal = data.x.actions >= 0
    related = (torch.isin(data.x.ids[:, :, 1], wanted) & legal).any(1)
    picked = data.x.engine_actions(data.chosen)
    potion = torch.from_numpy(
        (picked >= layout.USE_POTION_BASE) & (picked < layout.DISCARD_POTION_BASE)
    )
    later = data.x.state[:, 0] >= 0.5
    scale = (1.0 + related + 0.5 * later + 2.0 * potion) * (legal.sum(1) > 1)
    if not scale.any():
        raise ValueError("No multi-choice decisions")
    return scale / scale.mean()


def finetune(model, train, validation, path, epochs):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0008)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.0001)
    scale = weights(train, model.character)
    history = []
    for epoch in range(epochs + 1):
        if epoch:
            model.train()
            for idx in batches(train.x):
                logits, _ = model(train.x.take(idx))
                loss = F.cross_entropy(logits, train.chosen[idx], reduction="none")
                optimizer.zero_grad()
                (loss * scale[idx]).mean().backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            schedule.step()
        acc, multi = agreement(model.eval(), validation)
        history.append({"epoch": epoch, "agreement": acc, "multi": multi})
        if epoch in {2, epochs}:
            model.save(path / f"epoch-{epoch}.npz")
    return history


def train(folder, character, seed=8047, episodes=320, holdout=20, epochs=8, reuse=False):
    if not 0 < holdout < episodes or epochs < 1:
        raise ValueError("Need training and validation games and at least one epoch")
    folder.mkdir(parents=True, exist_ok=True)
    models = Path("models/a20") / character
    pairs = []
    for teacher, weight in (("specialist", "tactical.npz"), ("ascent", "specialist.npz")):
        file = folder / f"{teacher}.jsonl"
        if not reuse:
            collect_from(file, Student.load(models / weight, character), teacher, episodes, seed)
        pairs.append([json.loads(s) for s in file.read_text().splitlines()])
    chosen = choose_games(*pairs, character, seed, episodes)
    return _fit_records(folder, models / "specialist.npz", chosen, character, seed, holdout, epochs)


def refine(folder, character, seed, episodes, holdout, epochs, reuse=False):
    """Distil the first-stage model playing with adaptive routing on a fresh split."""
    parent = json.loads((folder / "training.json").read_text())
    if seed == parent["seed"] or character != parent["character"]:
        raise ValueError("Use a fresh seed and the same character for refinement")
    if not 0 < holdout < episodes or epochs < 1:
        raise ValueError("Need training and validation games and at least one epoch")
    model_path = folder / f"epoch-{parent['history'][-1]['epoch']}.npz"
    folder = folder / "refine"
    path = folder / "adaptive.jsonl"
    if not reuse:
        collect_from(path, Student.load(model_path, character), "adaptive", episodes, seed)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if len(records) != episodes or any(
        r["teacher"] != "adaptive" or r["seed"] != int(train_seed(seed, 0, i))
        for i, r in enumerate(records)
    ):
        raise ValueError("Incomplete or incompatible adaptive data")
    return _fit_records(folder, model_path, records, character, seed, holdout, epochs)


def _fit_records(folder, model_path, chosen, character, seed, holdout, epochs):
    torch.manual_seed(880)
    seen = set()
    data = examples(chosen[:-holdout], character, seen)
    validation = examples(chosen[-holdout:], character, seen)
    model = Student.load(model_path, character)
    history = finetune(model, data, validation, folder, epochs)
    result = {
        "character": character,
        "seed": seed,
        "episodes": len(chosen),
        "holdout": holdout,
        "training_ascent": sum(g["teacher"] == "ascent" for g in chosen[:-holdout]),
        "training_steps": len(data.chosen),
        "validation_steps": len(validation.chosen),
        "train_act2": sum(g["act"] >= 2 for g in chosen[:-holdout]),
        "train_act3": sum(g["act"] >= 3 for g in chosen[:-holdout]),
        "base_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "history": history,
    }
    (folder / "training.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--character", required=True, choices=SEARCH_CHARACTERS)
    parser.add_argument("--seed", type=seed_value, default=8047)
    parser.add_argument("--episodes", type=positive, default=320)
    parser.add_argument("--holdout", type=positive, default=20)
    parser.add_argument("--epochs", type=positive, default=8)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--refine-seed", type=seed_value, help="also distil adaptive play on fresh seeds"
    )
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.refine_seed == args.seed:
        parser.error("--refine-seed must differ from --seed")
    folder = args.output or Path("runs/a20") / args.character / "paired"
    print(
        train(
            folder, args.character, args.seed, args.episodes, args.holdout, args.epochs, args.reuse
        )
    )
    if args.refine_seed is not None:
        print(
            refine(
                folder,
                args.character,
                args.refine_seed,
                args.episodes,
                args.holdout,
                args.epochs,
                args.reuse,
            )
        )
