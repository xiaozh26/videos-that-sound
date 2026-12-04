#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  printf '%s\n' 'Usage: bash scripts/reproduce.sh GPU_INDEX_OR_UUID [scene|all] [seed] [new-output-directory]' 'Scenes: bells, garden, train, ocean, fire, rain. Defaults: all, 1234, outputs/stage1-reproduction.'
  exit 0
fi
if [[ $# -lt 1 || $# -gt 4 ]]; then
  printf '%s\n' 'Pass one authorized GPU explicitly. Run with --help for usage.' >&2
  exit 2
fi
stage1_gpu="$1"
stage1_scene="${2:-all}"
stage1_seed="${3:-1234}"
stage1_output="${4:-outputs/stage1-reproduction}"
if [[ ! "$stage1_gpu" =~ ^([0-9]+|GPU-[a-fA-F0-9-]+|MIG-[a-zA-Z0-9/-]+)$ ]]; then
  printf '%s\n' 'Select one authorized GPU index or UUID; lists are not accepted.' >&2
  exit 2
fi
case "$stage1_scene" in bells|garden|train|ocean|fire|rain|all) ;; *) printf '%s\n' 'Unknown scene.' >&2; exit 2 ;; esac
if [[ ! "$stage1_seed" =~ ^[0-9]+$ ]]; then
  printf '%s\n' 'The seed must be a nonnegative integer.' >&2
  exit 2
fi
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
cd "$STAGE1_ARCHIVE_ROOT"
if [[ -e "$stage1_output" ]]; then
  printf '%s\n' 'Choose a new output directory; existing results are never overwritten.' >&2
  exit 2
fi
export CUDA_VISIBLE_DEVICES="$stage1_gpu"
.venv/bin/python scripts/download_models.py --verify-only
stage1_prompt_args=()
if [[ "$stage1_scene" != all ]]; then stage1_prompt_args=(--prompts "$stage1_scene"); fi
.venv/bin/python -m videosthatsound.sample_image \
  --config configs/stage1.json --mode joint --seeds "$stage1_seed" \
  --device cuda:0 --out "$stage1_output" "${stage1_prompt_args[@]}"
printf '%s\n' 'Finished. The new result folders contain the original full-context PNG as well as the cropped display PNG and audio.'
