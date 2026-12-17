#!/usr/bin/env bash
# Verify the four CI parts in the engine before publishing any scores.
set -euo pipefail

uv run --locked python -m stsbot.a20 replay runs/transfer/part-*.jsonl \
    --model models/a20/transfer.npz --seed 2026 --episodes 100 \
    --csv runs/transfer/runs.csv | tee runs/transfer/results.txt

if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
    {
        echo '## A20H 転移学習モデル＋鍵の取得補助・100 ラン'
        echo
        echo 'ネオーから始まる全ランを行動記録から再生し、心臓撃破を確認。評価シード 2026、インデックス 0〜99。'
        echo
        echo '```text'
        cat runs/transfer/results.txt
        echo '```'
    } >> "$GITHUB_STEP_SUMMARY"
fi
