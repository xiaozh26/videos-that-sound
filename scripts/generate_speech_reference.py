#!/usr/bin/env python3
"""Jointly generate reference-conditioned video and native Grad-TTS speech."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vts import doctor, new_output
from videosthatsound.joint_gradtts_reference import run, validate_config, load_reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    path = args.config if args.config.is_absolute() else ROOT/args.config
    cfg = json.loads(path.read_text()); layout = validate_config(cfg)
    if args.validate_only:
        _, info = load_reference(cfg)
        print(json.dumps({'valid': True, 'readout': layout.metadata(), 'reference': info}, indent=2))
        return
    doctor(cpu=False)
    out = new_output(args.out)
    print('Joint Wan/Grad-TTS denoising; no finished waveform or fixed target spectrogram input.', flush=True)
    run(cfg, out/'native')
    subprocess.run([sys.executable, str(ROOT/'scripts/export_speech_gray_frames.py'),
        '--source', str(out/'native'), '--out', str(out/'result')], check=True)
    print(f"Ready: {out/'result/video.mp4'}", flush=True)


if __name__ == '__main__': main()
