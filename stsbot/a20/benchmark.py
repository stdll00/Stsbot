"""Compare a small baseline, the same model with rules, and the search-trained student."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import torch
from sts_env import eval_seed

from ..cli import positive, seed_value
from .characters import SEARCH_CHARACTERS
from .compare import mcnemar
from .evaluate import score
from .student import Student


def paired(baseline, candidate, *, act=2):
    if not baseline or len(baseline) != len(candidate):
        raise ValueError("Incomplete comparison")
    a = b = 0
    for before, after in zip(baseline, candidate, strict=True):
        if any(before[k] != after[k] for k in ("character", "seed", "index", "game_seed")):
            raise ValueError("Unpaired runs")
        a += before["act"] < act <= after["act"]
        b += after["act"] < act <= before["act"]
    return a, b, mcnemar(a, b)


def city_summary(runs):
    """Split Act 2 losses at its boss floor, including engine-cap losses."""
    entered = sum(r["act"] >= 2 for r in runs)
    if not entered:
        return "Act 2 への到達は 0 回。"
    cleared = sum(r["act"] >= 3 for r in runs)
    early = sum(r["act"] == 2 and r["floor"] < 33 for r in runs)
    return (
        f"Act 2 到達 {entered} 回のうち、道中で {early} 敗、"
        f"33 階のボス戦で {entered - early - cleared} 敗。"
        f"Act 3 進出は {cleared} 回（{cleared / entered:.1%}）。"
    )


def benchmark(character, folder, episodes, start, seed):
    models = Path("models/a20") / character
    baseline = Student.load(models / "student.npz", character)
    trained = Student.load(models / "tactical.npz", character)
    new = Student.load(models / "specialist.npz", character)
    updated = Student.load(models / "paired.npz", character)
    if not trained.tactical or not new.tactical or not updated.tactical or baseline.tactical:
        raise ValueError("Wrong checkpoint types")
    conditions = {
        "baseline": (baseline, True, "basic"),
        "rules": (baseline, True, "rules"),
        "raw": (trained, False, "basic"),
        "trained": (trained, True, "rules"),
        "search": (trained, True, "search"),
        "expedition": (trained, True, "expedition"),
        "specialist": (trained, True, "specialist"),
        "distilled": (new, False, "none"),
        "distilled+specialist": (new, True, "specialist"),
        "distilled+ascent": (new, True, "ascent"),
        "distilled+adaptive": (new, True, "adaptive"),
        "paired": (updated, False, "none"),
        "paired+adaptive": (updated, True, "adaptive"),
    }
    results = {}
    expected = [int(eval_seed(seed, start + i)) for i in range(episodes)]
    lines = [
        f"## A20H {character}・各 {episodes} ラン",
        "",
        f"評価シード {seed}、インデックス {start}〜{start + episodes - 1}。",
        "",
        "| 条件 | 平均到達階 | 最高階 | Act 2 | Act 3 | Act 4 | 心臓撃破 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, (model, assist, strategy) in conditions.items():
        runs = score(model, seed, episodes, start, assist, strategy)
        if [r["game_seed"] for r in runs] != expected:
            raise ValueError("Missing or incorrect game seeds")
        floors = [r["floor"] for r in runs]
        acts = [sum(r["act"] >= k for r in runs) for k in (2, 3, 4)]
        hearts = sum(r["heart_killed"] for r in runs)
        lines.append(
            f"| {name} | {mean(floors):.2f} | {max(floors)} | {acts[0]} | {acts[1]} | {acts[2]} | {hearts} |"
        )
        results[name] = runs
    gained, lost, p = paired(results["rules"], results["trained"])
    extra, missed, extra_p = paired(results["trained"], results["search"])
    more, fewer, route_p = paired(results["search"], results["expedition"])
    lines.extend(
        [
            "",
            (
                "baseline は旧モデルと撃破補助、rules はさらに報酬・ポーションの補助を適用。"
                "raw は新モデル単体、trained は新モデルに rules と同じ補助を適用。"
                "search はさらに戦闘中にもターン内の先読みを使用。"
                "expedition は search に報酬、経路、店、休憩所の選択ルールを追加。"
            ),
            "",
            (
                f"Act 2 に到達したのは trained だけが {gained} 回、rules だけが {lost} 回。"
                f"両側の正確 McNemar 検定で p = {p:.4g}。"
            ),
            "",
            (
                f"追加比較では search だけが {extra} 回、trained だけが {missed} 回 Act 2 に到達。"
                f"同じ検定で p = {extra_p:.4g}（探索的比較、多重比較未調整）。"
            ),
            "",
        ]
    )
    lines.extend(
        [
            (
                f"Act 2 到達は expedition のみ {more} 回、search のみ {fewer} 回。"
                f"両側の正確 McNemar 検定で p = {route_p:.4g}（探索的比較、多重比較未調整）。"
            ),
            "",
        ]
    )
    lines.append(
        "specialist はキャラ別に戦闘、報酬と経路を評価する。expedition との比較は次の通り。"
    )
    lines.append("")
    for act in (2, 3):
        saved, lost, prob = paired(results["expedition"], results["specialist"], act=act)
        lines.append(
            f"- Act {act} 到達は specialist のみ {saved} 回、expedition のみ {lost} 回。両側の正確 McNemar 検定で p = {prob:.4g}（多重比較未調整）。"
        )
    lines.extend(
        [
            "",
            "distilled はキャラ別の判断を模倣した小型モデル単体。distilled+specialist は同じモデルにキャラ別の補助を追加。",
            "distilled+ascent は同じ重みでボスレリック交換、デッキ選択と終盤の戦闘判断を評価。初期デッキによるシードの選別は行わない。",
            "",
        ]
    )
    lines.append(
        "paired は 2 戦略のプレイを同じ学習シードで比較して追加学習したモデル。"
        "adaptive は序盤の被弾、イベント、経路に加え、Act 2 のポーション使用とボス戦を調整する。"
    )
    lines.append("")
    lines.append("**paired+adaptive**　" + city_summary(results["paired+adaptive"]))
    lines.append("")
    for before, after in (
        ("distilled+specialist", "paired+adaptive"),
        ("distilled+adaptive", "paired+adaptive"),
        ("distilled", "paired"),
    ):
        for act in (2, 3):
            won, lost, prob = paired(results[before], results[after], act=act)
            lines.append(
                f"- Act {act} 到達は {after} のみ {won} 回、{before} のみ {lost} 回。"
                f"両側の正確 McNemar 検定で p = {prob:.4g}（多重比較未調整）。"
            )
    lines.append("")
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "runs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["condition", *results["baseline"][0]], lineterminator="\n"
        )
        writer.writeheader()
        for name, runs in results.items():
            writer.writerows({"condition": name, **r} for r in runs)
    report = "\n".join(lines)
    (folder / "report.md").write_text(report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--character", required=True, choices=SEARCH_CHARACTERS)
    parser.add_argument("--episodes", type=positive, default=100)
    parser.add_argument("--seed", type=seed_value, default=2026)
    parser.add_argument("--start", type=seed_value, default=51000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    target = args.output or Path("runs/characters") / args.character
    benchmark(args.character, target, args.episodes, args.start, args.seed)
