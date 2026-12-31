"""Draw the README badges from recorded A20H runs. Pages rebuilds them on every push to master."""

import csv
import gzip
import json
from pathlib import Path

SITE = "https://stdll00.github.io/Stsbot/badges"
HEROES = {
    "ironclad": ("アイアンクラッド", "#b53240"),
    "silent": ("サイレント", "#137449"),
    "defect": ("ディフェクト", "#066b99"),
    "watcher": ("ウォッチャー", "#7745a5"),
}
# The evaluation shown for each character: every start from Neow, and the column that marks a kill.
SOURCES = {
    "ironclad": ("experiments/browser-v1.7/ironclad.csv.gz", "protected_win"),
    "silent": ("experiments/silent-transfer/runs.jsonl.gz", "heart_killed"),
    "defect": ("experiments/deep-battles/defect-deep.jsonl.gz", "heart_killed"),
    "watcher": ("experiments/deep-battles/watcher-deep.jsonl.gz", "heart_killed"),
}


def count(path, column):
    with gzip.open(path, "rt", encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f)) if ".csv" in Path(path).name else [json.loads(r) for r in f]
    if not rows or len({int(row["index"]) for row in rows}) != len(rows):
        raise ValueError(f"Empty or repeated starts in {path}")
    if any(int(row.get("ascension", 20)) != 20 or int(row.get("start_floor", 0)) for row in rows):
        raise ValueError(f"Not every run in {path} is A20 from Neow")
    kills = [int(row[column]) for row in rows]
    if not set(kills) <= {0, 1}:
        raise ValueError(f"Unknown Heart result in {path}")
    return sum(kills), len(rows)


def badge(hero, wins, total):
    name, color = HEROES[hero]
    percent = 100 * wins / total
    # Keep rare wins visible instead of rounding them to zero.
    digits = 1 if percent >= 1 else 2 if percent >= 0.01 else 4
    rate = f"{percent:.{digits}f}".rstrip("0").rstrip(".") + "%"
    counts = f"{wins:,} / {total:,}"
    label = f"A20H 心臓撃破率 {name} {rate}（{counts}）"
    left = 30 + 11 * len(name)
    middle = left + 16 + 7 * len(rate)
    width = middle + 6 * len(counts) - 3
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="28" role="img"
     aria-label="{label}">
  <title>{label}</title>
  <g transform="translate(0 2)" font-family="Arial,sans-serif" font-size="11" fill="white">
    <rect width="{width}" height="24" rx="5" fill="#30363d"/>
    <path fill="{color}" d="M5 0H{left}V24H5Q0 24 0 19V5Q0 0 5 0Z"/>
    <path d="M14 18 8 12C4 7 11 3 14 8 17 3 24 7 20 12Z"/>
    <text x="24" y="16">{name}</text>
    <text x="{left + 8}" y="16" font-size="12" font-weight="bold">{rate}</text>
    <text x="{middle}" y="16" fill="#d7dee6">{counts}</text>
  </g>
</svg>
"""


def readme_link(hero):
    report = Path(SOURCES[hero][0]).with_name("README.md").as_posix()
    return f"[![{HEROES[hero][0]}の心臓撃破率]({SITE}/{hero}.svg)]({report})"


def write(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for hero, source in SOURCES.items():
        wins, total = count(*source)
        (folder / f"{hero}.svg").write_text(badge(hero, wins, total), encoding="utf8", newline="\n")
        print(f"{hero}: {wins:,} / {total:,}")


if __name__ == "__main__":
    write(Path("runs/badges"))
