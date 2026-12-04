"""Command line for the frame-column experiment. Run from the repository root:

    python -m ryans_experiment generate --demo tiger --out outputs/ryan-tiger
    python -m ryans_experiment generate --demo tiger --validate-only
    python -m ryans_experiment export-hq --source outputs/ryan-tiger/native --out outputs/ryan-tiger/result2
    python -m ryans_experiment decode --sequence outputs/ryan-tiger/result --out outputs/ryan-tiger-audio

It reuses vts.py's argument helpers and the bundled configs in configs/.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

# Repository-root CLI helpers; importing vts also pins caches inside the checkout.
from vts import ROOT, doctor, new_output, nonnegative_int


def generate(args):
    config_path = Path(args.config) if args.config else ROOT/'configs'/f'{args.demo}.json'
    config = json.loads(config_path.read_text())
    if 'continuation' in config:
        raise ValueError('Continuation configs are not supported by this experiment.')
    # Same guards as vts.py: speech and reference-image configs use other samplers.
    if config.get('method') == 'joint_gradtts_reference_v1' or 'reference' in config:
        raise ValueError('Speech and reference-image configs are not supported by this experiment.')
    from ryans_experiment.sampler import run, validate_config
    if args.visual_prompt:
        if 'video_temporal_window' in config:
            raise ValueError('--visual-prompt cannot override a windowed run; edit video_temporal_window.prompts explicitly.')
        config['prompt']['image'] = args.visual_prompt
    if args.audio_prompt: config['prompt']['audio'] = args.audio_prompt
    if args.seed is not None: config['seed'] = args.seed
    if args.audio_seed is not None: config['audio_noise_seed'] = args.audio_seed
    layout, columns = validate_config(config)
    if args.drop_first+args.drop_last >= config['frames']:
        raise ValueError('Trimming must retain at least one native frame')
    if args.validate_only:
        print(json.dumps({'valid': True, 'readout': layout.metadata()['method'],
                          'generated_frames': config['frames'], 'seconds': float(layout.duration),
                          'spectral_columns': columns}, indent=2))
        return
    doctor(cpu=False)
    out = new_output(args.out or f'outputs/ryan-{args.demo}')
    print('Generating with the frame-column readout.', flush=True)
    run(config, out/'native')
    print('Exporting the retained HQ frames and decoding their soundtrack.', flush=True)
    # Fresh process, as in vts.py: the sampler's read guard stays in force.
    subprocess.run([sys.executable, '-m', 'ryans_experiment', 'export-hq',
                    '--source', str(out/'native'), '--out', str(out/'result'),
                    '--drop-first', str(args.drop_first), '--drop-last', str(args.drop_last)],
                   check=True, cwd=ROOT)
    print(f"Ready: {out/'result/video.mp4'}", flush=True)


def decode(sequence, out):
    import numpy as np
    from PIL import Image
    from ryans_experiment.hq import decode_hq_audio, write_hq_audio
    decoded = decode_hq_audio(sequence)
    write_hq_audio(out, decoded)
    Image.fromarray(np.rint(np.clip(decoded['spectrum'], 0, 1)*255).astype('uint8')).save(out/'spectrogram.png')
    return decoded


def main():
    parser = argparse.ArgumentParser(description='Frame-column readout experiment (one frame = one spectrogram moment).')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('generate')
    p.add_argument('--demo', choices=['tiger', 'train', 'dog', 'wave'], default='tiger')
    p.add_argument('--config', type=Path)
    p.add_argument('--out')
    p.add_argument('--visual-prompt'); p.add_argument('--audio-prompt')
    p.add_argument('--seed', type=int); p.add_argument('--audio-seed', type=int)
    p.add_argument('--drop-first', type=nonnegative_int, default=1)
    p.add_argument('--drop-last', type=nonnegative_int, default=0)
    p.add_argument('--validate-only', action='store_true')
    p = sub.add_parser('export-hq')
    p.add_argument('--source', type=Path, required=True); p.add_argument('--out', required=True)
    p.add_argument('--drop-first', type=nonnegative_int, default=1)
    p.add_argument('--drop-last', type=nonnegative_int, default=0)
    p = sub.add_parser('decode')
    p.add_argument('--sequence', type=Path, required=True); p.add_argument('--out', required=True)
    args = parser.parse_args()
    if args.command == 'generate':
        generate(args)
    elif args.command == 'export-hq':
        from ryans_experiment.hq import export_hq_gray_time
        out = new_output(args.out)
        export_hq_gray_time(args.source.resolve(), out, drop_first=args.drop_first, drop_last=args.drop_last)
        print(f"Ready: {out/'video.mp4'}")
    else:
        out = new_output(args.out)
        decode(args.sequence.resolve(), out)
        print(f"Ready: {out/'audio.wav'}")


if __name__ == '__main__':
    try:
        main()
    except (ValueError, RuntimeError, FileNotFoundError, FileExistsError, ArithmeticError) as error:
        raise SystemExit(f'Error: {error}') from error
