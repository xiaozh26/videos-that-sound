"""Download only the pinned files used by the archived car configuration."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    specs = json.loads((ROOT / "configs/models.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=sorted(specs), default=list(specs))
    parser.add_argument("--verify-only", action="store_true", help="Check local files without network access.")
    args = parser.parse_args()
    if not args.verify_only:
        from huggingface_hub import hf_hub_download
    for name in args.models:
        spec = specs[name]
        folder = ROOT / "models" / name
        for filename, expected in spec["files"].items():
            path = folder / filename
            valid = (path.is_file() and path.stat().st_size == expected["bytes"]
                     and sha256(path) == expected["sha256"])
            if not valid and not args.verify_only:
                hf_hub_download(repo_id=spec["repo"], revision=spec["revision"], filename=filename,
                                local_dir=folder, cache_dir=ROOT / ".cache/huggingface/hub",
                                local_dir_use_symlinks=False, force_download=path.exists())
            if (not path.is_file() or path.stat().st_size != expected["bytes"]
                    or sha256(path) != expected["sha256"]):
                raise ValueError("Missing or mismatched pinned file: " + str(path))
        # The preserved loader expects this small checkpoint record.
        manifest = folder / "manifest.json"
        if args.verify_only:
            if not manifest.is_file() or json.loads(manifest.read_text()) != spec:
                raise ValueError("Missing or mismatched model manifest: " + str(manifest))
        else:
            folder.mkdir(parents=True, exist_ok=True)
            manifest.write_text(json.dumps(spec, indent=2) + "\n")
        print("Verified", name, spec["revision"], flush=True)


if __name__ == "__main__":
    main()
