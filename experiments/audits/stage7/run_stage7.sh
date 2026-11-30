#!/usr/bin/env bash
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-/root/venvs/rvnws_revision/bin/python}"
MODE="${1:-inspect}"
if [[ $# -gt 0 ]]; then shift; fi
# Keep the venv invocation path: never realpath/readlink it to base Python.
exec "$PY" -u "$HERE/run_stage7.py" "$MODE" "$@"
