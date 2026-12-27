"""Regenerate the README badges from the four-character A20H comparison."""

import json
from pathlib import Path

VERSION = "v1.7"
START = "<!-- heart-badges -->"
END = "<!-- /heart-badges -->"
HEROES = {
    "ironclad": ("アイアンクラッド", "#b53240"),
    "silent": ("サイレント", "#137449"),
    "defect": ("ディフェクト", "#066b99"),
    "watcher": ("ウォッチャー", "#7745a5"),
}


def badge(chart):
    name, color = HEROES[chart["hero"]]
    index = chart["versions"].index(VERSION)
    # Floor 56 is reaching the Heart. Only 57 counts as a win.
    kills = next(stage for stage in chart["stages"] if stage["floor"] == 57)
    wins, total = kills["rows"][index][0], chart["count"]
    rate = f"{100 * wins / total:.4f}".rstrip("0").rstrip(".") + "%"
    counts = f"{wins:,} / {total:,}"
    alt = f"{name} {rate}（{counts}）"
    left = 30 + 11 * len(name)
    middle = left + 16 + 7 * len(rate)
    width = middle + 6 * len(counts) - 3
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="28" role="img"
     aria-label="A20H {VERSION} {alt}">
  <title>A20H {VERSION} {alt}</title>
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
    return alt, svg


def render(charts):
    report = f"experiments/browser-{VERSION}/README.md"
    lines = [
        START,
        f"**A20H 心臓撃破率**（撃破数 / ネオーからの全ラン数）・ [ブラウザ版 {VERSION} の4キャラ比較]({report})",
        "",
    ]
    by_hero = {chart["hero"]: chart for chart in charts}
    images = {}
    for hero in HEROES:
        path = Path(f"docs/badges/{hero}.svg")
        alt, images[path] = badge(by_hero[hero])
        lines.append(f"[![{alt}]({path.as_posix()})]({report})")
    return "\n".join([*lines, END]), images


if __name__ == "__main__":
    info = json.loads(Path("web/versions.json").read_text(encoding="utf8"))
    block, images = render(info["comparisons"])
    readme = Path("README.md")
    before, rest = readme.read_text(encoding="utf8").split(START)
    old, after = rest.split(END)
    for path, svg in images.items():
        path.parent.mkdir(exist_ok=True)
        path.write_text(svg, encoding="utf8", newline="\n")
    if START + old + END != block:
        readme.write_text(before + block + after, encoding="utf8")
