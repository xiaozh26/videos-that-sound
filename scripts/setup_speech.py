"""Install pinned Grad-TTS assets without changing the baseline environment.

Run with .venv/bin/python after scripts/setup.sh. Existing complete directories
or aliases are verified read-only; incomplete or changed assets are never
overwritten. --check performs only verification, with no network or imports of
the speech model. Downloads and pip's isolated target are staged inside ROOT.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import http.cookiejar
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REVISION = "7782c7a223dd25df47b4538698ee9756774e2924"
SOURCE_DIR = Path("third_party") / ("gradtts-" + REVISION)
MODEL_DIR = Path("models/audio-quality/gradtts-7782c7a223dd")
DEPS_DIR = Path("third_party/gradtts-python-deps")
ORIGINAL_TTS_SHA = "bc629badffebf6c738003f7b7d3373de429fba68fce6340e29fc0ff949c83a0d"
PATCHED_TTS_SHA = "5f001bc0ed8abbf9a7652cea6ad758b67037dca1ce0eeaa7213c4de86096fe23"
SOURCE_TREE = {"files": 45, "bytes": 26321165,
               "sha256": "c5ce858dd8df51d772668957275a20a7b1014b19a44fb2a931d34dd1e76787a3"}
SOURCE_ARCHIVE = {
    "url": f"https://codeload.github.com/huawei-noah/Speech-Backbones/tar.gz/{REVISION}",
    "bytes": 36044506,
    "sha256": "81ea61e8001a088b68632c30ba02623271085830823e4b95bdeb066af4bac80c",
}
FILES = {
    "grad-tts-libri-tts.pt": {
        "url": "https://drive.google.com/uc?export=download&id=14JxcJJ4_t3p38YI2LPDXcinauk76Lj4g",
        "bytes": 59672849,
        "sha256": "148ec9e2735592332e8d2308e5f91d50d1aa9bf72873c780bea72c10e883ef2b",
    },
    "hifigan.pt": {
        "url": "https://drive.google.com/uc?export=download&id=15AeZO2Zo4NBl7PG8oGgfQk0J1PpjaOgI",
        "bytes": 55788858,
        "sha256": "64aa99598e561596c69cb86f738890a8400fac97d367159ba6ee1bbb9e348cde",
    },
    "hifigan-config.json": {
        "url": f"https://raw.githubusercontent.com/huawei-noah/Speech-Backbones/{REVISION}/Grad-TTS/checkpts/hifigan-config.json",
        "bytes": 795,
        "sha256": "cd6e191e81b217328429e4802ed738a7f623f3d7d84919a9289c54522b6215a3",
    },
}
DEPENDENCIES = {
    "Unidecode": {
        "version": "1.1.2", "payload": "unidecode",
        "payload_sha256": "8f1c3fcfd2ddae7ce865cbfbaa376e152c7b4e88a7fc7d71e108ce4bd1534749",
        "filename": "Unidecode-1.1.2-py2.py3-none-any.whl",
        "url": "https://files.pythonhosted.org/packages/74/65/91eab655041e9e92f948cb7302e54962035762ce7b518272ed9d6b269e93/Unidecode-1.1.2-py2.py3-none-any.whl",
        "sha256": "4c9d15d2f73eb0d2649a151c566901f80a030da1ccb0a2043352e1dbf647586b", "bytes": 239747,
    },
    "inflect": {
        "version": "5.0.2", "payload": "inflect.py",
        "payload_sha256": "ce1d4b0e3cd7ded1ee195279a26f94c6b710ebb5e3eee2378620e5c5f9c443f2",
        "filename": "inflect-5.0.2-py3-none-any.whl",
        "url": "https://files.pythonhosted.org/packages/a8/d7/9ee314763935ce36e3023103ea2c689e6026147230037503a7772cdad6c1/inflect-5.0.2-py3-none-any.whl",
        "sha256": "f125f678288f4830f0ee4a4f51e088ff869ac44451a5717627a4ed38d734144c", "bytes": 31435,
    },
}
MODEL_CONFIG = {
    "speakers": 247, "mel_bins": 80, "sample_rate": 22050, "hop_samples": 256,
    "fft_samples": 1024, "mel_fmin": 0, "mel_fmax": 8000, "n_vocab": 149,
    "n_spks": 247, "spk_emb_dim": 64, "n_enc_channels": 192,
    "filter_channels": 768, "filter_channels_dp": 256, "n_heads": 2,
    "n_enc_layers": 6, "enc_kernel": 3, "enc_dropout": .1, "window_size": 4,
    "n_feats": 80, "dec_dim": 64, "beta_min": .05, "beta_max": 20., "pe_scale": 1000,
}


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_file(path, spec):
    path = Path(path)
    if not path.is_file() or path.stat().st_size != spec["bytes"] or sha_file(path) != spec["sha256"]:
        raise ValueError(f"Pinned bytes/SHA-256 mismatch: {path}. Existing assets were not replaced.")


def tree_fingerprint(base, selection=None):
    """Hash path, byte count and file hash; ignore only runtime bytecode."""
    base = Path(base)
    selection = Path(selection) if selection is not None else base
    if not selection.exists():
        raise FileNotFoundError(selection)
    paths = sorted(selection.rglob("*")) if selection.is_dir() else [selection]
    digest, count, size = hashlib.sha256(), 0, 0
    for path in paths:
        relative = path.relative_to(base)
        if "__pycache__" in relative.parts or path.suffix == ".pyc":
            continue
        if path.is_symlink():
            raise ValueError("Unexpected nested source/dependency alias: " + str(path))
        if not path.is_file():
            continue
        length = path.stat().st_size
        digest.update(f"{relative.as_posix()}\0{length}\0{sha_file(path)}\n".encode())
        count += 1
        size += length
    return {"files": count, "bytes": size, "sha256": digest.hexdigest()}


class DriveForm(HTMLParser):
    def __init__(self):
        super().__init__()
        self.active = False
        self.action = None
        self.parameters = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "form" and attrs.get("id") == "download-form":
            self.active = True
            self.action = attrs.get("action")
        elif tag == "input" and self.active and attrs.get("type") == "hidden":
            self.parameters[attrs["name"]] = attrs.get("value", "")

    def handle_endtag(self, tag):
        if tag == "form":
            self.active = False


def copy_verified_stream(stream, destination, spec):
    """Publish a download only after its bounded bytes and hash both match."""
    destination = Path(destination)
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    temporary = destination.with_name(destination.name + ".partial")
    count, digest, owned = 0, hashlib.sha256(), False
    try:
        with temporary.open("xb") as output:
            owned = True
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                count += len(block)
                if count > spec["bytes"]:
                    raise ValueError("Download exceeded its pinned byte count")
                output.write(block)
                digest.update(block)
        if count != spec["bytes"] or digest.hexdigest() != spec["sha256"]:
            raise ValueError("Downloaded bytes/SHA-256 do not match the pinned asset")
        # Linking publishes without replacing a file that appeared meanwhile.
        os.link(temporary, destination)
    finally:
        if owned:
            temporary.unlink(missing_ok=True)


def download(spec, destination):
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    request = urllib.request.Request(spec["url"], headers={"User-Agent": "videos-that-sound-speech-setup/1"})
    response = opener.open(request, timeout=60)
    try:
        if "text/html" in response.headers.get("Content-Type", ""):
            if urllib.parse.urlsplit(spec["url"]).hostname != "drive.google.com":
                raise ValueError("Expected an asset, received HTML")
            body = response.read(1024 * 1024 + 1)
            if len(body) > 1024 * 1024:
                raise ValueError("Unexpectedly large Drive confirmation page")
            form = DriveForm()
            form.feed(body.decode("utf-8"))
            expected_id = urllib.parse.parse_qs(urllib.parse.urlsplit(spec["url"]).query)["id"][0]
            if form.action != "https://drive.usercontent.google.com/download" or form.parameters.get("id") != expected_id:
                raise ValueError("Unexpected Drive download form or file ID")
            response.close()
            response = opener.open(form.action + "?" + urllib.parse.urlencode(form.parameters), timeout=60)
        if "text/html" in response.headers.get("Content-Type", ""):
            raise ValueError("Server returned HTML instead of a checkpoint")
        copy_verified_stream(response, destination, spec)
    finally:
        response.close()


def extract_source(archive, destination):
    destination.mkdir()
    total, seen = 0, set()
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Unsafe source archive path")
            if len(path.parts) < 2 or path.parts[1] != "Grad-TTS":
                continue
            if path.parts[0] != "Speech-Backbones-" + REVISION:
                raise ValueError("Unexpected source archive root")
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError("Unexpected non-file source archive member")
            relative = Path(*path.parts[1:])
            if relative in seen:
                raise ValueError("Duplicate source archive member")
            seen.add(relative)
            total += member.size
            if total > 40_000_000 or len(seen) > 200:
                raise ValueError("Unexpected expanded source size")
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)


def patch_training_import(source_root):
    path = source_root / "model/tts.py"
    original = path.read_bytes()
    if hashlib.sha256(original).hexdigest() != ORIGINAL_TTS_SHA:
        raise ValueError("Refuse to patch unexpected Grad-TTS source")
    text = original.decode("utf-8")
    global_import = "from model import monotonic_align\n"
    anchor = "        x, x_lengths, y, y_lengths = self.relocate_input([x, x_lengths, y, y_lengths])"
    lazy = "        from model import monotonic_align  # Training-only dependency; lazy import for inference.\n"
    if text.count(global_import) != 1 or text.count(anchor) != 1:
        raise ValueError("Pinned training-import patch no longer has unique anchors")
    patched = text.replace(global_import, "").replace(anchor, lazy + anchor).encode("utf-8")
    if hashlib.sha256(patched).hexdigest() != PATCHED_TTS_SHA:
        raise ValueError("Inference-only patch does not match its pinned result")
    path.write_bytes(patched)


def verify_source(directory):
    source = directory / "Grad-TTS"
    if sha_file(source / "model/tts.py") != PATCHED_TTS_SHA or tree_fingerprint(source) != SOURCE_TREE:
        raise ValueError("Pinned Grad-TTS source tree differs; it was not modified by setup")


def verify_dependencies(directory):
    versions = {d.metadata["Name"].lower(): d.version for d in importlib.metadata.distributions(path=[str(directory)])}
    for name, spec in DEPENDENCIES.items():
        if versions.get(name.lower()) != spec["version"]:
            raise ValueError("Missing or changed isolated dependency: " + name)
        if tree_fingerprint(directory, directory / spec["payload"])["sha256"] != spec["payload_sha256"]:
            raise ValueError("Isolated dependency payload changed: " + name)


def model_manifest():
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_repository": "https://github.com/huawei-noah/Speech-Backbones",
        "source_revision": REVISION, "source_root": (SOURCE_DIR / "Grad-TTS").as_posix(),
        "source_archive": SOURCE_ARCHIVE, "source_tree": SOURCE_TREE,
        "source_patch_notes": [{"file": "model/tts.py", "original_sha256": ORIGINAL_TTS_SHA,
            "patched_sha256": PATCHED_TTS_SHA,
            "change": "Move the training-only monotonic_align import into compute_loss. Inference forward and neural operations are unchanged."}],
        "files": {name: {"path": (MODEL_DIR / name).as_posix(), **spec} for name, spec in FILES.items()},
        "model_config": MODEL_CONFIG,
        "python_dependencies": {"path": DEPS_DIR.as_posix(),
            "packages": {name: spec["version"] for name, spec in DEPENDENCIES.items()},
            "wheels": DEPENDENCIES, "installation": "Verified wheels; isolated pip --target --no-deps --no-index. Baseline environment unchanged."},
        "license_note": "Official source is MIT. Separate checkpoint terms are not explicitly clarified by the official model card; weights are not claimed MIT and are not redistributed.",
        "bootstrap_script_sha256": sha_file(Path(__file__)),
    }


def verify_models(directory):
    for name, spec in FILES.items():
        verify_file(directory / name, spec)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("source_revision") != REVISION or manifest.get("source_root") != (SOURCE_DIR / "Grad-TTS").as_posix():
        raise ValueError("Existing speech manifest has a different source contract")
    if manifest.get("model_config") != MODEL_CONFIG:
        raise ValueError("Existing speech manifest has a different model configuration")
    for name, spec in FILES.items():
        if manifest["files"][name] != {"path": (MODEL_DIR / name).as_posix(), **spec}:
            raise ValueError("Existing manifest file pins differ: " + name)
    dependencies = manifest.get("python_dependencies", {})
    if dependencies.get("path") != DEPS_DIR.as_posix() or dependencies.get("packages") != {name: spec["version"] for name, spec in DEPENDENCIES.items()}:
        raise ValueError("Existing manifest has a different isolated dependency contract")


def writable_destination(root, destination):
    """New assets cannot be installed through an existing directory alias."""
    relative = destination.relative_to(root)
    cursor = root
    for component in relative.parts:
        cursor /= component
        if cursor.is_symlink():
            raise ValueError("Refuse to write through an existing alias: " + str(cursor))
        if cursor.exists() and not cursor.is_dir():
            raise ValueError("Asset parent is not a directory: " + str(cursor))


def install_dependencies(wheels, destination, temporary_directory):
    environment = dict(os.environ, TMPDIR=str(temporary_directory), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    temporary_directory.mkdir()
    subprocess.run([sys.executable, "-m", "pip", "--isolated", "--disable-pip-version-check", "install",
        "--no-index", "--no-deps", "--no-compile", "--no-cache-dir", "--target", str(destination),
        *map(str, wheels)], check=True, env=environment)
    verify_dependencies(destination)


def setup(root, *, check_only=False, downloader=download, dependency_installer=install_dependencies):
    root = Path(root).resolve()
    components = [(SOURCE_DIR, verify_source), (DEPS_DIR, verify_dependencies), (MODEL_DIR, verify_models)]
    missing = []
    for relative, verify in components:
        target = root / relative
        if os.path.lexists(target):
            verify(target)  # Complete aliases are accepted without touching their contents.
        else:
            missing.append(relative)
    if missing and check_only:
        raise FileNotFoundError("Missing speech assets: " + ", ".join(map(str, missing)))
    if not missing:
        return {"ready": True, "already_present": True, "files_changed": False, "manifest": (MODEL_DIR / "manifest.json").as_posix()}
    for relative in missing:
        writable_destination(root, root / relative)
    with tempfile.TemporaryDirectory(prefix=".speech-setup-", dir=root) as temporary:
        stage = Path(temporary)
        tasks = []
        if SOURCE_DIR in missing:
            tasks.append((SOURCE_ARCHIVE, stage / "source.tar.gz"))
        if MODEL_DIR in missing:
            tasks.extend((FILES[name], stage / name) for name in ("grad-tts-libri-tts.pt", "hifigan.pt"))
        if DEPS_DIR in missing:
            tasks.extend((spec, stage / spec["filename"]) for spec in DEPENDENCIES.values())
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda pair: downloader(*pair), tasks))
        prepared = {}
        if SOURCE_DIR in missing:
            prepared[SOURCE_DIR] = stage / "source"
            extract_source(stage / "source.tar.gz", prepared[SOURCE_DIR])
            patch_training_import(prepared[SOURCE_DIR] / "Grad-TTS")
            verify_source(prepared[SOURCE_DIR])
        if DEPS_DIR in missing:
            prepared[DEPS_DIR] = stage / "dependencies"
            dependency_installer([stage / spec["filename"] for spec in DEPENDENCIES.values()], prepared[DEPS_DIR], stage / "pip-tmp")
            verify_dependencies(prepared[DEPS_DIR])
        if MODEL_DIR in missing:
            prepared[MODEL_DIR] = stage / "models"
            prepared[MODEL_DIR].mkdir()
            for name in ("grad-tts-libri-tts.pt", "hifigan.pt"):
                shutil.move(stage / name, prepared[MODEL_DIR] / name)
            source = prepared.get(SOURCE_DIR, root / SOURCE_DIR) / "Grad-TTS"
            shutil.copyfile(source / "checkpts/hifigan-config.json", prepared[MODEL_DIR] / "hifigan-config.json")
            (prepared[MODEL_DIR] / "manifest.json").write_text(json.dumps(model_manifest(), indent=2) + "\n")
            (prepared[MODEL_DIR] / "source-archive.json").write_text(json.dumps(SOURCE_ARCHIVE, indent=2) + "\n")
            verify_models(prepared[MODEL_DIR])
        # The model manifest appears last, after its source and dependencies exist.
        for relative, _ in components:
            if relative not in prepared:
                continue
            destination = root / relative
            writable_destination(root, destination)
            if os.path.lexists(destination):
                raise FileExistsError("Asset appeared during setup; refusing to replace it: " + str(destination))
            destination.parent.mkdir(parents=True, exist_ok=True)
            prepared[relative].rename(destination)
    for relative, verify in components:
        verify(root / relative)
    return {"ready": True, "already_present": False, "manifest": (MODEL_DIR / "manifest.json").as_posix(),
            "installed": [str(path) for path in missing], "baseline_environment_modified": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify existing assets only; no download, pip, or model loading")
    args = parser.parse_args()
    try:
        result = setup(ROOT, check_only=args.check)
    except (OSError, ValueError, subprocess.CalledProcessError, tarfile.TarError) as error:
        parser.exit(1, "Speech setup failed: " + str(error) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
