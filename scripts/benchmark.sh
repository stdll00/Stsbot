#!/usr/bin/env bash
# Run from the repo root. Use the same checkpoint and 100 fights for both PPO variants.
set -euo pipefail

mkdir -p runs/ci
uv run --locked python -m stsbot train --seed 42 --reward hp --output runs/ci/hp.pt > runs/ci/train.csv
uv run --locked python -m stsbot eval runs/ci/hp.pt --seed 2026 --episodes 100 \
    --csv runs/ci/fights.csv | tee runs/ci/results.txt

if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
    {
        echo '## アイアンクラッド A0・各方式 100 戦'
        echo
        echo '同じ 100 戦で勝率と平均終了 HP を比較。hp.pt は PPO 単体、+hybrid は今のターンで倒せる場合に補正を加えた結果です。'
        echo
        echo '```text'
        cat runs/ci/results.txt
        echo '```'
    } >> "$GITHUB_STEP_SUMMARY"
fi
