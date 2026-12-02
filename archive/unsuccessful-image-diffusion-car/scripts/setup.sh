#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
cd "$LEGACY_CAR_ROOT"
if [[ ! -x .venv/bin/python ]]; then
  python3.11 -m venv .venv
fi
.venv/bin/python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
printf '%s\n' 'Environment ready. Run .venv/bin/python scripts/download_models.py to fetch the pinned models.'
