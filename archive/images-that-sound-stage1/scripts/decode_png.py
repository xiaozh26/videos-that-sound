"""Reconstruct audio on CPU using only canonical gray16 pixels and the pinned vocoder."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image
import soundfile as sf
import torch

from videosthatsound.representation import HOP, SAMPLE_RATE, audio_stats, image_to_logmel
from videosthatsound.vendor_hifigan import Generator, get_config


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_gray16(path):
    with Path(path).open("rb") as stream:
        header = stream.read(26)
    if header[:8] != b"\x89PNG\r\n\x1a\n" or header[24:26] != bytes([16, 0]):
        raise ValueError("Use the canonical 16-bit grayscale spectrogram PNG, not image.png or a preview")
    with Image.open(path) as image:
        values = np.asarray(image)
    if values.ndim != 2 or values.shape[0] != 256:
        raise ValueError("Expected a 256-row grayscale spectrogram")
    return torch.from_numpy(values.astype(np.float32) / 65535.0)


def load_cpu_vocoder(directory):
    directory = Path(directory)
    spec = json.loads((ROOT / "configs/models.json").read_text())["auffusion"]
    for name in ("config.json", "vocoder.pt"):
        path = directory / name
        expected = spec["files"]["vocoder/" + name]
        if not path.is_file() or path.stat().st_size != expected["bytes"] or sha256(path) != expected["sha256"]:
            raise ValueError("Missing or mismatched pinned decoder file: " + str(path))
    cfg = get_config(directory / "config.json")
    if (cfg.num_mels, cfg.hop_size, cfg.sampling_rate) != (256, HOP, SAMPLE_RATE):
        raise ValueError("Vocoder and grayscale representation do not match")
    model = Generator(cfg)
    model.load_state_dict(torch.load(directory / "vocoder.pt", map_location="cpu", weights_only=True)["generator"], strict=True)
    model.eval().remove_weight_norm()
    return model.float().requires_grad_(False)


def compare(waveform, reference):
    difference = waveform.astype(np.float64) - reference.astype(np.float64)
    mse = float(np.mean(difference ** 2))
    return {"waveform_rmse": float(np.sqrt(mse)),
            "waveform_max_abs_error": float(np.max(np.abs(difference))),
            "waveform_snr_db": float(10 * np.log10(max(float(np.mean(reference.astype(np.float64) ** 2)), 1e-30) / max(mse, 1e-30)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--crop-right", type=int, default=0,
                        help="For a new full-context PNG, decode all columns first, then trim this many columns.")
    parser.add_argument("--reference", type=Path,
                        help="Optional historical WAV comparison, read only AFTER synthesis.")
    parser.add_argument("--vocoder-dir", type=Path, default=ROOT / "models/auffusion/vocoder",
                        help="Optional existing checkpoint directory; both files are still hash-verified.")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT):
        parser.error("Keep new output inside this archive directory")
    if output.exists() or output.with_suffix(".json").exists():
        parser.error("Choose a new output path; existing files are never overwritten")
    gray = load_gray16(args.input)
    mel = image_to_logmel(gray)
    if not 0 <= args.crop_right < mel.shape[1] - 32:
        parser.error("Invalid crop-right")
    torch.set_num_threads(4)
    vocoder = load_cpu_vocoder(args.vocoder_dir)
    with torch.inference_mode():
        waveform = vocoder(mel[None]).flatten().float().numpy()
    waveform = waveform[:(mel.shape[1] - args.crop_right) * HOP]
    report = {"source": str(args.input), "source_png_sha256": sha256(args.input),
              "device": "cpu", "synthesis_inputs": ["canonical gray16 PNG", "fixed pixel-to-log-mel mapping", "pinned HiFi-GAN vocoder"],
              "input_columns": int(mel.shape[1]), "crop_right": args.crop_right,
              "prompts_latents_or_reference_audio_used_for_synthesis": False,
              "warning": "The retained historical PNG omits 32 right-context columns. Its reconstruction need not equal the original WAV, especially near the end.",
              **audio_stats(waveform)}
    if args.reference:
        reference, rate = sf.read(args.reference, dtype="float32")
        if rate != SAMPLE_RATE or reference.shape != waveform.shape:
            raise ValueError("Reference sample rate or length differs")
        report["historical_comparison"] = {"reference_used_only_after_synthesis": True,
            "reference_sha256": sha256(args.reference), "whole_clip": compare(waveform, reference),
            "excluding_final_250ms": compare(waveform[:-4000], reference[:-4000]),
            "final_250ms": compare(waveform[-4000:], reference[-4000:])}
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output, waveform, SAMPLE_RATE, subtype="FLOAT")
    report["output_wav_sha256"] = sha256(output)
    output.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
