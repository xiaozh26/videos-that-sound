#!/usr/bin/env bash
set -euo pipefail
VTS_REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$VTS_REPO"
VTS_MODE="${1:---gpu}"
if [[ "$VTS_MODE" != "--cpu" && "$VTS_MODE" != "--gpu" ]]; then
  echo 'Usage: bash scripts/setup.sh [--cpu|--gpu]'
  exit 2
fi
VTS_PYTHON="${VTS_PYTHON:-python3.11}"
if ! command -v "$VTS_PYTHON" >/dev/null; then
  echo 'Python 3.11 is required. Install it, or set VTS_PYTHON to its executable.'
  exit 1
fi
"$VTS_PYTHON" -c 'import sys; assert sys.version_info[:2] == (3,11), "Use Python 3.11 for the pinned environment"'
for VTS_TOOL in git ffmpeg ffprobe; do
  if ! command -v "$VTS_TOOL" >/dev/null; then
    echo "Missing $VTS_TOOL. Install Git and FFmpeg, then run this script again."
    exit 1
  fi
done
mkdir -p .cache/pip .cache/tmp
export PIP_CACHE_DIR="$VTS_REPO/.cache/pip"
export TMPDIR="$VTS_REPO/.cache/tmp"
"$VTS_PYTHON" -m venv .venv
.venv/bin/python -m pip install 'pip==24.3.1' 'setuptools==75.6.0' 'wheel==0.45.1'
if [[ "$VTS_MODE" == "--cpu" ]]; then
  .venv/bin/python -m pip install torch==2.4.1+cpu torchvision==0.19.1+cpu --index-url https://download.pytorch.org/whl/cpu
else
  .venv/bin/python -m pip install torch==2.4.1+cu121 torchvision==0.19.1+cu121 --index-url https://download.pytorch.org/whl/cu121
fi
.venv/bin/python -m pip install -r requirements.txt
if [[ "$VTS_MODE" == "--gpu" ]]; then
  .venv/bin/python -c 'import platform, torch; assert platform.system()=="Linux" and platform.machine()=="x86_64", "Pinned GPU setup supports Linux x86_64"; assert torch.cuda.is_available(), "An NVIDIA GPU and compatible driver are required"'
  # The demos used this exact FlashAttention build; it avoids a local CUDA build.
  .venv/bin/python -m pip install --no-deps 'https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1%2Bcu12torch2.4cxx11abiFALSE-cp311-cp311-linux_x86_64.whl#sha256=92cf49e6f66795b6934cec0cba526ed6e45d3313de3f905d45df8773f19092a9'
fi
.venv/bin/python -m pip check
if [[ "$VTS_MODE" == "--cpu" ]]; then
  .venv/bin/python vts.py doctor --cpu
else
  .venv/bin/python vts.py doctor
fi
echo 'Setup complete. See README.md for decoding and generation commands.'
