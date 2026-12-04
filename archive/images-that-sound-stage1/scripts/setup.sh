#!/usr/bin/env bash
set -euo pipefail
stage1_environment="${1:-cuda}"
if [[ "$stage1_environment" == --help || "$stage1_environment" == -h ]]; then
  printf '%s\n' 'Usage: bash scripts/setup.sh [cuda|cpu]' 'Use cpu for PNG decoding only; cuda installs the original generation environment.'
  exit 0
fi
if [[ $# -gt 1 || ( "$stage1_environment" != cuda && "$stage1_environment" != cpu ) ]]; then
  printf '%s\n' 'Choose cuda or cpu.' >&2
  exit 2
fi
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
cd "$STAGE1_ARCHIVE_ROOT"
if [[ ! -x .venv/bin/python ]]; then
  python3.11 -m venv .venv
fi
stage1_torch_index="https://download.pytorch.org/whl/cu121"
if [[ "$stage1_environment" == cpu ]]; then
  stage1_torch_index="https://download.pytorch.org/whl/cpu"
fi
.venv/bin/python -m pip install torch==2.4.1 --index-url "$stage1_torch_index"
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
printf '%s\n' 'Environment ready. Model downloads are a separate step; see README.md.'
