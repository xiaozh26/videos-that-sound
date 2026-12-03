"""Bootstrap tests use tiny fixtures only: no network, models, pip or GPU."""
import ast
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/setup_speech.py"
SPEC = importlib.util.spec_from_file_location("speech_setup_under_test", SCRIPT)
setup = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(setup)


def pin(data, url="https://fixture.invalid/asset"):
    return {"url": url, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def tar_bytes(entries):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as tar:
        for name, data, kind in entries:
            info = tarfile.TarInfo(name)
            info.type = kind
            info.size = len(data) if kind == tarfile.REGTYPE else 0
            if kind == tarfile.SYMTYPE:
                info.linkname = "../../outside"
            tar.addfile(info, io.BytesIO(data) if kind == tarfile.REGTYPE else None)
    return stream.getvalue()


@pytest.fixture
def assets(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    root.mkdir()
    original = ("from model import monotonic_align\n"
                "class Model:\n"
                "    def forward(self, x):\n"
                "        return x + 1\n"
                "    def compute_loss(self, x, x_lengths, y, y_lengths):\n"
                "        x, x_lengths, y, y_lengths = self.relocate_input([x, x_lengths, y, y_lengths])\n")
    patched = original.replace("from model import monotonic_align\n", "").replace(
        "        x, x_lengths, y, y_lengths =",
        "        from model import monotonic_align  # Training-only dependency; lazy import for inference.\n"
        "        x, x_lengths, y, y_lengths =")
    monkeypatch.setattr(setup, "ORIGINAL_TTS_SHA", pin(original.encode())["sha256"])
    monkeypatch.setattr(setup, "PATCHED_TTS_SHA", pin(patched.encode())["sha256"])
    config = b'{"num_mels": 80}\n'
    source_files = {"model/tts.py": original.encode(), "checkpts/hifigan-config.json": config}
    expected_source = tmp_path / "expected-source"
    for name, data in source_files.items():
        put(expected_source / name, patched.encode() if name == "model/tts.py" else data)
    monkeypatch.setattr(setup, "SOURCE_TREE", setup.tree_fingerprint(expected_source))
    archive = tar_bytes([
        (f"Speech-Backbones-{setup.REVISION}/Grad-TTS/{name}", data, tarfile.REGTYPE)
        for name, data in source_files.items()
    ] + [(f"Speech-Backbones-{setup.REVISION}/other-project/ignored", b"ignore", tarfile.REGTYPE)])
    source_spec = pin(archive, "https://fixture.invalid/source")
    monkeypatch.setattr(setup, "SOURCE_ARCHIVE", source_spec)
    weights = {"grad-tts-libri-tts.pt": b"tiny diffusion weights", "hifigan.pt": b"tiny vocoder", "hifigan-config.json": config}
    files = {name: pin(data, "https://fixture.invalid/" + name) for name, data in weights.items()}
    monkeypatch.setattr(setup, "FILES", files)
    deps = {}
    dependency_files = {}
    reference_deps = tmp_path / "reference-deps"
    for name, version, payload in [("Unidecode", "1.1.2", "unidecode/__init__.py"), ("inflect", "5.0.2", "inflect.py")]:
        data = ("# Fixture " + name + "\n").encode()
        dependency_files[payload] = data
        metadata_path = f"{name}-{version}.dist-info/METADATA"
        dependency_files[metadata_path] = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n".encode()
        put(reference_deps / payload, data)
        selected = "unidecode" if name == "Unidecode" else payload
        deps[name] = {"version": version, "filename": name + ".whl", "payload": selected,
                      "payload_sha256": setup.tree_fingerprint(reference_deps, reference_deps / selected)["sha256"],
                      **pin((name + " fixture wheel").encode(), "https://fixture.invalid/" + name)}
    monkeypatch.setattr(setup, "DEPENDENCIES", deps)
    blobs = {source_spec["url"]: archive, **{files[name]["url"]: data for name, data in weights.items()},
             **{spec["url"]: (name + " fixture wheel").encode() for name, spec in deps.items()}}
    downloads, installations = [], []

    def downloader(spec, destination):
        downloads.append(spec["url"])
        setup.copy_verified_stream(io.BytesIO(blobs[spec["url"]]), destination, spec)

    def installer(wheels, destination, temporary_directory):
        installations.append(str(destination))
        assert all(path.is_relative_to(root) for path in wheels)
        for spec, wheel in zip(deps.values(), wheels):
            setup.verify_file(wheel, spec)
        for name, data in dependency_files.items():
            put(destination / name, data)

    return {"root": root, "downloader": downloader, "installer": installer,
            "downloads": downloads, "installations": installations,
            "original": original, "patched": patched}


def install(fixture):
    return setup.setup(fixture["root"], downloader=fixture["downloader"], dependency_installer=fixture["installer"])


def forbidden(*args, **kwargs):
    pytest.fail("An existing/check-only setup must not download or install")


def test_fresh_install_is_project_local_and_matches_loader_contract(assets, monkeypatch):
    result = install(assets)
    root = assets["root"]
    assert result["ready"] and not result["baseline_environment_modified"]
    assert len(assets["downloads"]) == 5 and len(assets["installations"]) == 1
    assert not list(root.glob(".speech-setup-*"))
    assert not list((root / setup.SOURCE_DIR).rglob("ignored"))
    assert (root / setup.SOURCE_DIR / "Grad-TTS/model/tts.py").read_text() == assets["patched"]
    manifest = json.loads((root / setup.MODEL_DIR / "manifest.json").read_text())
    assert manifest["source_revision"] == setup.REVISION
    assert manifest["python_dependencies"]["packages"] == {"Unidecode": "1.1.2", "inflect": "5.0.2"}
    # This existing API hashes only; it must not load any weights or text model.
    from videosthatsound import gradtts_expert
    monkeypatch.setattr(gradtts_expert, "ROOT", root)
    info = gradtts_expert.checkpointinfo()
    assert info["text_or_gradtts_weights_loaded"] is False
    assert info["vocoder_sha256"] == setup.FILES["hifigan.pt"]["sha256"]


def test_complete_existing_aliases_are_read_only_and_need_no_network(assets):
    install(assets)
    root = assets["root"]
    storage = root.parent / "active-assets"
    storage.mkdir()
    aliases = []
    for relative in (setup.SOURCE_DIR, setup.DEPS_DIR, setup.MODEL_DIR):
        path = root / relative
        destination = storage / relative.name
        path.rename(destination)
        path.symlink_to(destination, target_is_directory=True)
        aliases.append(path)
    before = {str(path): (path.read_bytes(), path.stat().st_mtime_ns) for path in storage.rglob("*") if path.is_file()}
    for check in (False, True):
        result = setup.setup(root, check_only=check, downloader=forbidden, dependency_installer=forbidden)
        assert result["already_present"] and result["files_changed"] is False
    after = {str(path): (path.read_bytes(), path.stat().st_mtime_ns) for path in storage.rglob("*") if path.is_file()}
    assert before == after and all(path.is_symlink() for path in aliases)


def test_changed_existing_weights_are_not_repaired_or_overwritten(assets):
    install(assets)
    damaged = assets["root"] / setup.MODEL_DIR / "hifigan.pt"
    damaged.write_bytes(b"changed active weights")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        setup.setup(assets["root"], downloader=forbidden, dependency_installer=forbidden)
    assert damaged.read_bytes() == b"changed active weights"
    assert not list(assets["root"].glob(".speech-setup-*"))


def test_missing_check_only_is_read_only(assets):
    with pytest.raises(FileNotFoundError, match="Missing speech assets"):
        setup.setup(assets["root"], check_only=True, downloader=forbidden, dependency_installer=forbidden)
    assert list(assets["root"].iterdir()) == []


def test_missing_components_cannot_write_through_parent_alias(assets):
    outside = assets["root"].parent / "shared-third-party"
    outside.mkdir()
    (assets["root"] / "third_party").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="existing alias"):
        setup.setup(assets["root"], downloader=forbidden, dependency_installer=forbidden)
    assert list(outside.iterdir()) == []


@pytest.mark.parametrize("data", [b"short", b"evil bytes!", b"far too many downloaded bytes"])
def test_download_mismatch_never_publishes_or_leaves_partial(tmp_path, data):
    destination = tmp_path / "asset"
    with pytest.raises(ValueError):
        setup.copy_verified_stream(io.BytesIO(data), destination, pin(b"good bytes!"))
    assert not destination.exists() and not destination.with_suffix(".partial").exists()


def test_download_does_not_delete_another_partial_or_replace_destination(tmp_path):
    destination = tmp_path / "asset"
    partial = tmp_path / "asset.partial"
    partial.write_bytes(b"another download")
    with pytest.raises(FileExistsError):
        setup.copy_verified_stream(io.BytesIO(b"good"), destination, pin(b"good"))
    assert partial.read_bytes() == b"another download"
    destination.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        setup.copy_verified_stream(io.BytesIO(b"good"), destination, pin(b"good"))
    assert destination.read_bytes() == b"existing"


def test_download_publication_does_not_overwrite_a_concurrent_file(tmp_path, monkeypatch):
    destination = tmp_path / "asset"
    original_link = setup.os.link

    def competing_link(source, target):
        target.write_bytes(b"another process")
        original_link(source, target)

    monkeypatch.setattr(setup.os, "link", competing_link)
    with pytest.raises(FileExistsError):
        setup.copy_verified_stream(io.BytesIO(b"good"), destination, pin(b"good"))
    assert destination.read_bytes() == b"another process"
    assert not (tmp_path / "asset.partial").exists()


def test_failed_staged_install_does_not_publish_partial_components(assets):
    def failed_installer(wheels, destination, temporary_directory):
        put(destination / "partial", b"unfinished")
        raise ValueError("fixture install failure")

    with pytest.raises(ValueError, match="fixture install failure"):
        setup.setup(assets["root"], downloader=assets["downloader"], dependency_installer=failed_installer)
    assert list(assets["root"].iterdir()) == []


@pytest.mark.parametrize("entry", [
    ("../outside", b"bad", tarfile.REGTYPE),
    ("/absolute", b"bad", tarfile.REGTYPE),
    (f"Speech-Backbones-{setup.REVISION}/Grad-TTS/link", b"", tarfile.SYMTYPE),
    ("other-revision/Grad-TTS/file", b"bad", tarfile.REGTYPE),
])
def test_archive_rejects_unsafe_or_unexpected_members(tmp_path, entry):
    archive = tmp_path / "source.tar.gz"
    archive.write_bytes(tar_bytes([entry]))
    with pytest.raises(ValueError):
        setup.extract_source(archive, tmp_path / "source")
    assert not (tmp_path / "outside").exists()


def test_archive_rejects_duplicate_files(tmp_path):
    entry = (f"Speech-Backbones-{setup.REVISION}/Grad-TTS/file", b"ok", tarfile.REGTYPE)
    archive = tmp_path / "source.tar.gz"
    archive.write_bytes(tar_bytes([entry, entry]))
    with pytest.raises(ValueError, match="Duplicate"):
        setup.extract_source(archive, tmp_path / "source")


def test_lazy_training_patch_preserves_inference_function_and_refuses_unknown_bytes(assets):
    path = assets["root"] / "tiny-source/model/tts.py"
    put(path, assets["original"].encode())
    before = ast.parse(path.read_text()).body[1].body[0]
    setup.patch_training_import(path.parents[1])
    after = ast.parse(path.read_text()).body[0].body[0]
    assert ast.dump(before) == ast.dump(after)
    path.write_text(assets["original"] + "# unexpected\n")
    modified = path.read_bytes()
    with pytest.raises(ValueError, match="unexpected Grad-TTS"):
        setup.patch_training_import(path.parents[1])
    assert path.read_bytes() == modified


def test_dependency_installer_targets_staging_without_baseline_or_cache_writes(tmp_path, monkeypatch):
    commands = []
    monkeypatch.setattr(setup.subprocess, "run", lambda command, **kwargs: commands.append((command, kwargs)))
    monkeypatch.setattr(setup, "verify_dependencies", lambda directory: None)
    destination = tmp_path / "deps"
    setup.install_dependencies([tmp_path / "a.whl"], destination, tmp_path / "pip-tmp")
    command, kwargs = commands[0]
    for option in ("--isolated", "--no-index", "--no-deps", "--no-compile", "--no-cache-dir"):
        assert option in command
    assert command[command.index("--target") + 1] == str(destination)
    assert kwargs["env"]["TMPDIR"] == str(tmp_path / "pip-tmp")
    assert kwargs["env"]["PYTHONDONTWRITEBYTECODE"] == "1"
    assert kwargs["check"] is True


def test_drive_confirmation_reads_only_named_download_form():
    parser = setup.DriveForm()
    parser.feed('<input type="hidden" name="ignore" value="bad"><form id="download-form" '
                'action="https://drive.usercontent.google.com/download"><input type="hidden" '
                'name="id" value="checkpoint"><input type="hidden" name="confirm" value="t"></form>')
    assert parser.action == "https://drive.usercontent.google.com/download"
    assert parser.parameters == {"id": "checkpoint", "confirm": "t"}
