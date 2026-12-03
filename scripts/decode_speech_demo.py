"""Download the speech demo's lossless pixels and reconstruct its audio on CPU."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo', choices=('professor-male', 'professor-best-project'), default='professor-male',
                        help='Choose the published speech clip; the original intro remains the default.')
    parser.add_argument('--out', help='New output directory; defaults to outputs/<demo>-decoded.')
    parser.add_argument('--local-archive', type=Path, help='Use a previously downloaded archive; its pinned hash is still checked.')
    args = parser.parse_args()
    from vts import fetch_asset, new_output
    from scripts.setup_speech import setup
    from scripts.verification_paths import repository_path
    from videosthatsound.color_frames import read_canonical_pixels
    from videosthatsound.speech_gray_hq import decode_speech_audio, write_speech_audio
    import numpy as np

    catalog = ('canonical-assets.json' if args.demo == 'professor-male'
               else 'professor-best-project-canonical-assets.json')
    metadata = json.loads((ROOT/'demos/speech'/catalog).read_text())
    if metadata['schema'] != 'joint-speech-canonical-assets-v1':
        raise ValueError('Unexpected speech asset manifest')
    setup(ROOT, check_only=False)
    asset = metadata['video']
    archive = repository_path(args.local_archive, must_exist=True) if args.local_archive else fetch_asset(asset, metadata)
    if archive.stat().st_size != asset['bytes'] or sha(archive) != asset['sha256']:
        raise ValueError('Lossless speech archive differs from its published hash')
    timeline = repository_path(metadata['timeline']['path'], must_exist=True)
    if sha(timeline) != metadata['timeline']['sha256']:
        raise ValueError('Speech timeline differs from its published hash')
    out = new_output(args.out or f'outputs/{args.demo}-decoded')
    sequence = out/'input'; frames = sequence/'frames'; frames.mkdir(parents=True)
    shutil.copyfile(timeline, sequence/'timeline.json')
    print('Extracting only the video stream; the archived audio is not a decoder input.', flush=True)
    subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-n', '-i', str(archive),
        '-map', '0:v:0', '-an', '-vsync', '0', '-pix_fmt', 'rgb48be',
        '-start_number', '0', str(frames/'%04d.png')], check=True)
    paths = sorted(frames.glob('*.png')); pixel_hash = hashlib.sha256()
    if len(paths) != metadata['expected']['frames']:
        raise ValueError('Extracted speech frame count differs from the manifest')
    for path in paths:
        pixel_hash.update(read_canonical_pixels(path).astype('<u2', copy=False).tobytes())
    if pixel_hash.hexdigest() != metadata['expected']['rgb48le_sha256']:
        raise ValueError('Extracted speech pixels differ from the canonical release')
    decoded = decode_speech_audio(sequence)
    write_speech_audio(out/'decoded', decoded)
    # This is the first time the archive's audio stream is opened. It is only
    # comparison evidence after a complete independent pixel-only synthesis.
    original_bytes = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', str(archive),
        '-map', '0:a:0', '-f', 'f32le', 'pipe:1'])
    original = np.frombuffer(original_bytes, dtype='<f4'); actual = decoded['audio']
    if original.shape != actual.shape or len(actual) != metadata['expected']['audio_samples']:
        raise ValueError('Reconstructed speech has the wrong duration')
    error = actual.astype(np.float64)-original.astype(np.float64)
    maximum = float(np.abs(error).max())
    verification = {'demo': args.demo, 'pixels_bitexact': True, 'canonical_pixel_stream_sha256': pixel_hash.hexdigest(),
        'frames': len(paths), 'sample_rate': 22050, 'audio_samples': len(actual),
        'waveform_bitexact': bool(np.array_equal(original, actual)),
        'max_absolute_waveform_error': maximum, 'waveform_rmse': float(np.sqrt(np.mean(error**2))),
        'within_numerical_tolerance': maximum<=1e-5, 'numerical_tolerance': 1e-5,
        'reference_audio_read_after_reconstruction': True,
        'text_reference_photo_or_speech_state_read': False,
        'note': 'Pixel identity is exact; small CPU-kernel numerical differences are reported separately.'}
    (out/'verification.json').write_text(json.dumps(verification, indent=2)+'\n')
    if maximum>1e-5: raise ArithmeticError('Speech reconstruction exceeded the declared tolerance')
    subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-n', '-i', str(archive),
        '-i', str(out/'decoded/audio.wav'), '-map', '0:v:0', '-map', '1:a:0',
        '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p',
        '-c:a', 'aac', '-b:a', '192k', '-threads', '2', '-movflags', '+faststart',
        str(out/'redecoded.mp4')], check=True)
    print(json.dumps({'video': str(out/'redecoded.mp4'), 'verification': verification}, indent=2), flush=True)


if __name__ == '__main__': main()
