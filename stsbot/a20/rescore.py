"""Compare a frozen DAgger policy to the two previously verified 10k runs."""

import csv
from pathlib import Path

from sts_env import eval_seed

from .compare import mcnemar
from .heart import read_records

REFERENCE = Path("experiments/ironclad/comparison/paired.csv")
MODEL = Path("models/a20/dagger.npz")
START = 10000
COUNT = 10000
SEED = 2026


def compare(folder):
    records = read_records(folder.glob("part-*.jsonl"), MODEL, SEED, START, COUNT, "ironclad")
    if records[0].get("strategy", "none") != "none":
        raise ValueError("Expected unassisted records")
    with REFERENCE.open() as f:
        rows = list(csv.DictReader(f))
    for row, record in zip(rows, records, strict=True):
        if (
            int(row["index"]) != record["index"]
            or int(row["game_seed"]) != int(eval_seed(SEED, record["index"]))
            or row["student"] not in ("0", "1")
            or row["teacher"] not in ("0", "1")
        ):
            raise ValueError("Reference mismatch")
        row["dagger"] = record["heart_killed"]
        row["dagger_floor"] = record["floor"]
        row["dagger_last"] = record["last_encounter"]
    with (folder / "paired.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    wins = sum(row["dagger"] for row in rows)
    print(f"## A20H・DAgger 追加学習後の心臓撃破 {wins:,} / {COUNT:,}（{wins / COUNT:.2%}）")
    print()
    print("同一シードで比較。旧モデルと教師の結果は検証済みの記録を使用。")
    print()
    print(
        "| 比較相手 | 相手の撃破率 | 差（ポイント） | 新モデルのみ撃破 | 相手のみ撃破 | 両側 McNemar p |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for k, label in (("student", "旧モデル"), ("teacher", "Apotheosis pi3c10")):
        total = sum(int(row[k]) for row in rows)
        gain = sum(row["dagger"] and row[k] == "0" for row in rows)
        loss = sum(not row["dagger"] and row[k] == "1" for row in rows)
        print(
            f"| {label} | {total / COUNT:.2%} | {100 * (wins - total) / COUNT:+.2f} | {gain} | {loss} | {mcnemar(gain, loss):.5g} |"
        )


if __name__ == "__main__":
    compare(Path("runs/rescore"))
