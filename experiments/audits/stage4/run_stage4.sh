#!/usr/bin/env bash
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-/root/venvs/rvnws_revision/bin/python}"
PROJECT="${PROJECT:-/root/project/dataset/math_agent_0731}"
STAGE2_ROOT="${STAGE2_ROOT:-/root/project/dataset/rvnws_revision/results/global_center_finalization/fresh_stage2}"
OUT_ROOT="${OUT_ROOT:-/root/project/dataset/rvnws_revision/results/global_training_multiseed_stage4}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
[[ -x "$PY" ]] || { echo "Python not executable: $PY" >&2; exit 2; }
exec "$PY" -u "$HERE/run_stage4.py" "${1:-inspect}" \
  --root "$OUT_ROOT" --project "$PROJECT" --stage2-root "$STAGE2_ROOT" --device "${DEVICE:-cuda}"
