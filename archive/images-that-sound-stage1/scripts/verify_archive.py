"""Check archived assets and reconstruct all six static examples on CPU."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import soundfile as sf
from PIL import Image
import torch

SCENES = ("bells", "train", "rain", "fire", "garden", "ocean")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocoder-dir", type=Path, default=ROOT / "models/auffusion/vocoder")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/archive-verification.json")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT) or output.exists():
        parser.error("Choose a new output inside this archive")
    checks = {}

    def check(name, condition):
        checks[name] = bool(condition)
        if not condition:
            raise AssertionError(name)

    provenance = json.loads((ROOT / "metadata/archive-provenance.json").read_text())
    check("all_30_historical_result_files_match_preserved_hashes", all(
        sha(ROOT / item["archived_path"]) == item["sha256"] for item in provenance["results"]))
    check("preserved_and_adapted_source_hashes_match", all(
        sha(ROOT / item["archived_path"]) == item["archived_sha256"] for item in provenance["sources"]))
    check("new_packaging_script_hashes_match", all(
        sha(ROOT / path) == digest for path, digest in provenance["new_packaging_files"].items()))
    for path in [*(ROOT / "videosthatsound").glob("*.py"), *(ROOT / "scripts").glob("*.py")]:
        ast.parse(path.read_text(), filename=str(path))
    check("all_python_sources_parse", True)
    for path in (ROOT / "scripts").glob("*.sh"):
        subprocess.run(["bash", "-n", str(path)], check=True, capture_output=True)
    check("shell_syntax", True)
    names = ("videosthatsound", "videosthatsound.sample_image", "videosthatsound.models",
             "videosthatsound.representation", "videosthatsound.vendor_hifigan")
    imported = [importlib.import_module(name) for name in names]
    check("imports_resolve_inside_this_archive", all(Path(m.__file__).resolve().is_relative_to(ROOT) for m in imported))
    check("archive_root_is_isolated", imported[0].ROOT == ROOT)
    cfg = json.loads((ROOT / "configs/stage1.json").read_text())
    try:
        imported[1].validate_config({**cfg, "audio_lora": "not-supported"})
    except ValueError as error:
        check("unsupported_adapters_rejected_before_model_loading", "does not support" in str(error))
    else:
        check("unsupported_adapters_rejected_before_model_loading", False)
    environment = {**os.environ, "PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": "",
                   "PYTHONDONTWRITEBYTECODE": "1"}
    commands = [
        [sys.executable, "-m", "videosthatsound.sample_image", "--help"],
        [sys.executable, "scripts/decode_png.py", "--help"],
        [sys.executable, "scripts/download_models.py", "--help"],
        ["bash", "scripts/setup.sh", "--help"],
        ["bash", "scripts/reproduce.sh", "--help"],
    ]
    for command in commands:
        subprocess.run(command, cwd=ROOT, env=environment, capture_output=True, check=True, text=True)
    check("generation_decoder_download_and_setup_help", True)
    invalid = subprocess.run(["bash", "scripts/reproduce.sh", "0,1"], cwd=ROOT,
                             env=environment, capture_output=True)
    check("multiple_gpu_selection_rejected_without_execution", invalid.returncode == 2)
    specs = json.loads((ROOT / "configs/models.json").read_text())
    check("only_two_original_model_repositories_packaged", set(specs) == {"sd15", "auffusion"})
    summaries = []
    temporary_root = ROOT / ".validation-tmp"
    temporary_root.mkdir(exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix="cpu-", dir=temporary_root))
    try:
        for scene in SCENES:
            directory = ROOT / "results" / scene
            manifest = json.loads((directory / "manifest.json").read_text())
            check(f"{scene}_config_matches_original", manifest["config"] == cfg)
            check(f"{scene}_original_model_revisions_match", all(
                manifest["models"][name] == {k: specs[name][k] for k in ("repo", "revision")}
                for name in specs))
            check(f"{scene}_original_seed_and_joint_mode", manifest["seed"] == 1234 and manifest["mode"] == "joint")
            with Image.open(directory / "spectrogram.png") as image:
                check(f"{scene}_canonical_geometry", image.size == (992, 256))
            information = sf.info(directory / "audio.wav")
            check(f"{scene}_historical_pcm_geometry", information.samplerate == 16000
                  and information.frames == 158720 and information.channels == 1 and information.subtype == "PCM_16")
            probe = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format",
                                    "-of", "json", str(directory / "preview.mp4")],
                                   capture_output=True, text=True, check=True)
            media = json.loads(probe.stdout)
            video = [s for s in media["streams"] if s["codec_type"] == "video"]
            audio = [s for s in media["streams"] if s["codec_type"] == "audio"]
            check(f"{scene}_preview_streams_and_duration", len(video) == len(audio) == 1
                  and (video[0]["width"], video[0]["height"]) == (992, 256)
                  and abs(float(media["format"]["duration"]) - 9.92) < 0.01)
            recovered = temporary / f"{scene}.wav"
            command = [sys.executable, "scripts/decode_png.py", "--input",
                       f"results/{scene}/spectrogram.png", "--output", str(recovered.relative_to(ROOT)),
                       "--reference", f"results/{scene}/audio.wav", "--vocoder-dir", str(args.vocoder_dir.resolve())]
            subprocess.run(command, cwd=ROOT, env=environment, capture_output=True, text=True, check=True)
            record = json.loads(recovered.with_suffix(".json").read_text())
            waveform, rate = sf.read(recovered, dtype="float32")
            check(f"{scene}_fresh_cpu_png_decode_valid", rate == 16000 and waveform.shape == (158720,)
                  and np.isfinite(waveform).all() and record["device"] == "cpu"
                  and record["prompts_latents_or_reference_audio_used_for_synthesis"] is False)
            record["scene"] = scene
            summaries.append(record)
        # The reference option is measurement-only, checked with a second decode.
        independent = temporary / "train-without-reference.wav"
        subprocess.run([sys.executable, "scripts/decode_png.py", "--input", "results/train/spectrogram.png",
                        "--output", str(independent.relative_to(ROOT)), "--vocoder-dir", str(args.vocoder_dir.resolve())],
                       cwd=ROOT, env=environment, capture_output=True, text=True, check=True)
        check("reference_wav_does_not_change_synthesis", np.array_equal(
            sf.read(independent, dtype="float32")[0], sf.read(temporary / "train.wav", dtype="float32")[0]))
    finally:
        shutil.rmtree(temporary)
    report = {"created_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "CPU packaging and PNG decoding checks; no downloads, fresh environment installation or GPU generation.",
              "passed": all(checks.values()), "checks": checks, "decodes": summaries,
              "gpu_used": False, "models_downloaded": False, "new_training_performed": False,
              "historical_generation_reproduced": False, "historical_waveform_bit_exact_recovery_claimed": False,
              "right_context_missing_columns": 32, "temporary_audio_removed": True,
              "environment": {"python": sys.version.split()[0], "torch": torch.__version__,
                              "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
                              "description": "Existing pinned legacy environment; archive imports isolated explicitly."}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": report["passed"], "checks": len(checks), "output": str(output)}))


if __name__ == "__main__":
    main()
