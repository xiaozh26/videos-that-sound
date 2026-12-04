"""The preserved static Stage 1 experiment, isolated from the video model."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Generation requires one explicitly selected GPU. Importing never selects one.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
for key, folder in {
    "HF_HOME": "huggingface", "TORCH_HOME": "torch", "XDG_CACHE_HOME": "",
    "NUMBA_CACHE_DIR": "numba", "TMPDIR": "tmp", "MPLCONFIGDIR": "matplotlib",
}.items():
    path = ROOT / ".cache" / folder
    path.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault(key, str(path))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
