"""Stage 1: reproducible visual spectrogram generation."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Set before any torch/Hugging Face imports, including when env.sh was not sourced.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1,2")
for key, folder in {
    "HF_HOME": "huggingface", "TORCH_HOME": "torch", "XDG_CACHE_HOME": "",
    "NUMBA_CACHE_DIR": "numba", "TMPDIR": "tmp", "MPLCONFIGDIR": "matplotlib",
}.items():
    path = ROOT / ".cache" / folder
    path.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault(key, str(path))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
