"""Recover sound from a canonical 16-bit spectrogram PNG, without prompts/latents."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import soundfile as sf
import torch

from . import ROOT
from .models import load_vocoder
from .representation import HOP, SAMPLE_RATE, audio_stats, image_to_logmel, waveform_to_logmel


def load_spectrogram_png(path):
    from .color_frames import canonical_mean
    return image_to_logmel(torch.from_numpy(canonical_mean(path)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--crop-right", type=int, default=0,
                        help="Decode full context then crop this many spectrogram columns")
    parser.add_argument("--reference", type=Path, help="Optional comparison AFTER recovery; never a synthesis input")
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(ROOT):
        parser.error("Output must be inside project")
    if args.output.exists():
        parser.error("Output already exists; choose a new path")
    mel = load_spectrogram_png(args.input)
    if not 0 <= args.crop_right < mel.shape[1] - 32:
        parser.error("Invalid crop-right")
    torch.set_num_threads(4)
    vocoder = load_vocoder(args.device)
    with torch.inference_mode():
        waveform = vocoder(mel[None].to(args.device)).flatten().float().cpu().numpy()
    stop = (mel.shape[1] - args.crop_right) * HOP
    waveform = waveform[:stop]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.output, waveform, SAMPLE_RATE, subtype="FLOAT")
    metrics = {"source": str(args.input.resolve()), "output": str(args.output.resolve()),
               "synthesis_inputs": ["16-bit PNG pixels", "fixed representation constants", "pretrained vocoder"],
               "crop_right": args.crop_right, **audio_stats(waveform)}
    if args.reference:
        reference, sr = sf.read(args.reference, dtype="float32")
        if sr != SAMPLE_RATE or reference.shape != waveform.shape:
            raise ValueError("Reference sample rate/length does not match recovered audio")
        difference = waveform.astype(np.float64) - reference
        mse = np.mean(difference ** 2)
        metrics["comparison"] = {
            "reference_used_only_for_measurement": str(args.reference),
            "waveform_rmse": float(np.sqrt(mse)),
            "waveform_max_abs_error": float(np.abs(difference).max()),
            "waveform_snr_db": float(10 * np.log10(max(np.mean(reference.astype(np.float64)**2), 1e-20) / max(mse, 1e-20))),
            "logmel_mae": float((waveform_to_logmel(torch.from_numpy(waveform)) -
                                  waveform_to_logmel(torch.from_numpy(reference))).abs().mean()),
        }
    args.output.with_suffix(".json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
