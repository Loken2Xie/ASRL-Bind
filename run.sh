#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
py="${PYTHON:-python3}"
if [[ "${1:-}" == check ]]; then exec "$py" -u reproduce.py check; fi
if [[ -z "${PYTHON:-}" && -x .venv/bin/python ]]; then py=.venv/bin/python; fi
if ! "$py" -c 'import torch' >/dev/null 2>&1; then
    channel="${ASRL_TORCH:-auto}"
    if [[ "$channel" == auto ]]; then
        channel=cpu
        if nvidia-smi -L >/dev/null 2>&1; then channel=cu118; fi
    fi
    case "$channel" in cpu|cu118) ;; *) echo 'Use ASRL_TORCH=cpu or cu118'; exit 2;; esac
    if [[ ! -x .venv/bin/python ]]; then "$py" -m venv .venv; fi
    py=.venv/bin/python
    "$py" -m pip install --index-url "https://download.pytorch.org/whl/$channel" -r requirements.txt
fi
exec "$py" -u reproduce.py "$@"
