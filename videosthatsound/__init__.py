"""Language-guided moving grayscale images with frame-derived sound."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Respect the caller's GPU selection and keep caches inside the checkout.
for key, folder in {
    "HF_HOME": "huggingface", "TORCH_HOME": "torch", "XDG_CACHE_HOME": "",
    "NUMBA_CACHE_DIR": "numba", "TMPDIR": "tmp", "MPLCONFIGDIR": "matplotlib",
}.items():
    path = ROOT / ".cache" / folder
    path.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault(key, str(path))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
