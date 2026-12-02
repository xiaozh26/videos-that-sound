"""Regenerate the small authored scene and check its original conditioning hashes."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    folder = ROOT / "outputs/action-guides/racing_car"
    if not folder.exists():
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONPATH=str(ROOT))
        subprocess.run([sys.executable, "-m", "scripts.render_action_guides", "--scene", "racing_car",
                        "--frames", "64", "--duration-seconds", "10.24", "--out", str(folder)],
                       cwd=ROOT, env=env, check=True)
    expected = json.loads((ROOT / "metadata/archive-provenance.json").read_text())["guide_expected_sha256"]
    for filename, digest in expected.items():
        if sha256(folder / filename) != digest:
            raise ValueError("Regenerated guide differs from the historical input: " + filename)
    print("Depth and foreground guides match both original SHA256 records.")


if __name__ == "__main__":
    main()
