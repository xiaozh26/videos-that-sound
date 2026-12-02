#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
cd "$LEGACY_CAR_ROOT"
if [[ $# -lt 2 || $# -gt 3 ]]; then
  printf '%s\n' 'Usage: bash scripts/reproduce.sh [pilot|hardtop] GPU_INDEX_OR_UUID [new-output-directory]' >&2
  exit 2
fi
legacy_variant="$1"
legacy_gpu="$2"
if [[ "$legacy_variant" != pilot && "$legacy_variant" != hardtop ]]; then
  printf '%s\n' 'Choose either pilot or hardtop.' >&2
  exit 2
fi
if [[ ! "$legacy_gpu" =~ ^([0-9]+|GPU-[a-fA-F0-9-]+|MIG-[a-zA-Z0-9/-]+)$ ]]; then
  printf '%s\n' 'Choose one available authorized GPU index or UUID; lists are not accepted.' >&2
  exit 2
fi
legacy_output="${3:-outputs/${legacy_variant}-reproduction}"
export CUDA_VISIBLE_DEVICES="$legacy_gpu"
.venv/bin/python scripts/download_models.py --verify-only
.venv/bin/python scripts/prepare_guides.py
.venv/bin/python -m videosthatsound.joint_video --config "configs/${legacy_variant}.json" --out "$legacy_output"
.venv/bin/python scripts/render_stage2.py --runs "$legacy_output"
