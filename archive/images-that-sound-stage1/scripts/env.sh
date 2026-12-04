#!/usr/bin/env bash
# Source this file before using the archived Python package.
STAGE1_ARCHIVE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export STAGE1_ARCHIVE_ROOT
export PYTHONPATH="$STAGE1_ARCHIVE_ROOT"
export HF_HOME="$STAGE1_ARCHIVE_ROOT/.cache/huggingface"
export TORCH_HOME="$STAGE1_ARCHIVE_ROOT/.cache/torch"
export XDG_CACHE_HOME="$STAGE1_ARCHIVE_ROOT/.cache"
export PIP_CACHE_DIR="$STAGE1_ARCHIVE_ROOT/.cache/pip"
export CUDA_CACHE_PATH="$STAGE1_ARCHIVE_ROOT/.cache/cuda"
export NUMBA_CACHE_DIR="$STAGE1_ARCHIVE_ROOT/.cache/numba"
export MPLCONFIGDIR="$STAGE1_ARCHIVE_ROOT/.cache/matplotlib"
export TMPDIR="$STAGE1_ARCHIVE_ROOT/.cache/tmp"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
mkdir -p "$TMPDIR"
