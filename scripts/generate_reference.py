#!/usr/bin/env python3
"""Generate a local reference-image joint demo and decode its grayscale frames."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vts import doctor, new_output, nonnegative_int
from videosthatsound.joint_reference import run, validate_config, load_reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', required=True, help='New local parent directory containing native/ and result/.')
    parser.add_argument('--drop-first', type=nonnegative_int, default=1)
    parser.add_argument('--drop-last', type=nonnegative_int, default=0)
    parser.add_argument('--validate-only', action='store_true', help='Validate reference pixels/config without loading models.')
    args = parser.parse_args()
    path = args.config if args.config.is_absolute() else ROOT/args.config
    cfg = json.loads(path.read_text())
    layout, owned, _ = validate_config(cfg)
    if args.drop_first+args.drop_last >= cfg['frames']:
        raise ValueError('Trimming must retain at least one generated frame')
    if args.validate_only:
        pixels, info = load_reference(cfg)
        print(json.dumps({'valid': True, 'generated_frames': cfg['frames'],
            'retained_frames': cfg['frames']-args.drop_first-args.drop_last,
            'retained_seconds': (cfg['frames']-args.drop_first-args.drop_last)/cfg['fps'],
            'spectral_columns_before_trim': owned, 'reference': info}, indent=2))
        return
    doctor(cpu=False)
    out = new_output(args.out)
    print('Using the declared external image as a fixed I2V anchor; jointly generating free video and audio states.', flush=True)
    run(cfg, out/'native')
    subprocess.run([sys.executable, str(ROOT/'vts.py'), 'export-hq', '--source', str(out/'native'),
        '--out', str(out/'result'), '--drop-first', str(args.drop_first), '--drop-last', str(args.drop_last)], check=True)
    print(f"Ready: {out/'result/video.mp4'}", flush=True)


if __name__ == '__main__':
    main()
