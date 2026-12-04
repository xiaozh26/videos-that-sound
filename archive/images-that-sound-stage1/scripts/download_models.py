"""Fetch pinned Stage 1 files, or just the small CPU decoder checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    specs = json.loads((ROOT / "configs/models.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--models", nargs="+", choices=sorted(specs))
    selection.add_argument("--vocoder-only", action="store_true",
                           help="Download the roughly 55 MB decoder, without the diffusion models.")
    parser.add_argument("--verify-only", action="store_true", help="Check local files without network access.")
    args = parser.parse_args()
    if not args.verify_only:
        from huggingface_hub import hf_hub_download
    for name in (["auffusion"] if args.vocoder_only else args.models or list(specs)):
        spec = specs[name]
        files = {k: v for k, v in spec["files"].items()
                 if not args.vocoder_only or k == "README.md" or k.startswith("vocoder/")}
        folder = ROOT / "models" / name
        for filename, expected in files.items():
            path = folder / filename
            valid = path.is_file() and path.stat().st_size == expected["bytes"] and sha256(path) == expected["sha256"]
            if not valid and not args.verify_only:
                hf_hub_download(repo_id=spec["repo"], revision=spec["revision"], filename=filename,
                                local_dir=folder, cache_dir=ROOT / ".cache/huggingface/hub",
                                local_dir_use_symlinks=False, force_download=path.exists())
            if not path.is_file() or path.stat().st_size != expected["bytes"] or sha256(path) != expected["sha256"]:
                raise ValueError("Missing or mismatched pinned file: " + str(path))
        if args.vocoder_only:
            # Do not mark a partial download as a complete generation checkpoint.
            record = {"repo": spec["repo"], "revision": spec["revision"],
                      "scope": "decoder only; diffusion generation files are not implied", "files": files}
            manifest = folder / "decoder-manifest.json"
        else:
            record, manifest = spec, folder / "manifest.json"
        if args.verify_only:
            if not manifest.is_file() or json.loads(manifest.read_text()) != record:
                raise ValueError("Missing or mismatched download manifest: " + str(manifest))
        else:
            folder.mkdir(parents=True, exist_ok=True)
            manifest.write_text(json.dumps(record, indent=2) + "\n")
        print("Verified", name, spec["revision"], "decoder only" if args.vocoder_only else "full", flush=True)


if __name__ == "__main__":
    main()
