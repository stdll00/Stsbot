#!/usr/bin/env bash
# Run from the repository root. Reuse complete, compatible demonstrations.
set -euo pipefail

mkdir -p runs/a20
uv run --locked python -m stsbot.a20 collect | tee runs/a20/teacher.log
uv run --locked python -m stsbot.a20 imitate | tee runs/a20/imitate.csv
uv run --locked python -m stsbot.a20 tune | tee runs/a20/tune.csv
uv run --locked python -m stsbot.a20 eval runs/a20/imitation.npz runs/a20/student.npz
