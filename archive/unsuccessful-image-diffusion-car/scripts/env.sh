#!/usr/bin/env bash
# Keep this historical experiment independent of the current project environment.
LEGACY_CAR_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export LEGACY_CAR_ROOT
export PYTHONPATH="$LEGACY_CAR_ROOT"
export HF_HOME="$LEGACY_CAR_ROOT/.cache/huggingface"
export TORCH_HOME="$LEGACY_CAR_ROOT/.cache/torch"
export XDG_CACHE_HOME="$LEGACY_CAR_ROOT/.cache"
export PIP_CACHE_DIR="$LEGACY_CAR_ROOT/.cache/pip"
export CUDA_CACHE_PATH="$LEGACY_CAR_ROOT/.cache/cuda"
export NUMBA_CACHE_DIR="$LEGACY_CAR_ROOT/.cache/numba"
export MPLCONFIGDIR="$LEGACY_CAR_ROOT/.cache/matplotlib"
export TMPDIR="$LEGACY_CAR_ROOT/.cache/tmp"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
mkdir -p "$TMPDIR"
