#!/usr/bin/env bash
# Run both published students on the same 100 full runs, without teacher inference.
set -euo pipefail

mkdir -p runs/ci-a20
uv run --locked python -m stsbot.a20 eval models/a20/imitation.npz models/a20/student.npz \
    --seed 2026 --episodes 100 --csv runs/ci-a20/runs.csv | tee runs/ci-a20/results.txt

if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
    {
        echo '## アイアンクラッド A20H・各モデル 100 ラン'
        echo
        echo 'ネオーから開始し、心臓撃破だけを勝利として集計。模倣学習直後と PPO 追加学習後の両方に同じ 2 枚までの先読みを適用。'
        echo
        echo '```text'
        cat runs/ci-a20/results.txt
        echo '```'
    } >> "$GITHUB_STEP_SUMMARY"
fi
