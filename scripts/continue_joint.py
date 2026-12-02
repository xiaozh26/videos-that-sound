#!/usr/bin/env python3
"""Continue a declared generated prefix, then decode sound from retained frames."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vts import doctor, new_output, nonnegative_int
from videosthatsound.joint_continuation import run, validate_config, load_generated_prefix, fixed_interior_columns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', required=True, help='New parent output; generation writes native/, then result/.')
    parser.add_argument('--drop-first', type=nonnegative_int, default=1)
    parser.add_argument('--drop-last', type=nonnegative_int, default=4)
    parser.add_argument('--validate-only', action='store_true', help='Check configuration and completed source provenance without loading models.')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    layout, columns, source = validate_config(cfg)
    if args.drop_first+args.drop_last >= cfg['frames']:
        raise ValueError('Trimming must retain at least one global frame')
    if args.validate_only:
        prefix, _, provenance = load_generated_prefix(cfg)
        print(json.dumps({'valid': True, 'global_frames': cfg['frames'],
            'retained_frames': cfg['frames']-args.drop_first-args.drop_last,
            'seconds': float(layout.duration), 'spectral_columns': columns,
            'fixed_prefix_audio_target_columns': [0, fixed_interior_columns(layout, len(prefix))],
            'source_manifest_sha256': provenance['source_manifest_sha256']}, indent=2))
        return
    doctor(cpu=False)
    out = new_output(args.out)
    print('Continuing actual generated RGB with official single-image conditioning and in-loop global audio feedback.', flush=True)
    run(cfg, out/'native')
    subprocess.run([sys.executable, str(ROOT/'vts.py'), 'export-hq',
        '--source', str(out/'native'), '--out', str(out/'result'),
        '--drop-first', str(args.drop_first), '--drop-last', str(args.drop_last)], check=True)
    print(f"Ready: {out/'result/video.mp4'}", flush=True)


if __name__ == '__main__':
    main()
