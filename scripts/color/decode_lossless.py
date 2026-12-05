#!/usr/bin/env python3
"""Recover sound from lossless color pixels; optional audio comparison comes last."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import soundfile as sf

from scripts.color.export_native_color import SCHEMA, output_path, sha, write_json
from videosthatsound.color_frames import read_canonical_pixels

SPEECH_SCHEMA = 'native_speech_color_exact_rgb_mean_v1'


def decode_frames(sequence, destination):
    """Dispatch only on the declared pixel schema, never on an archived waveform."""
    schema = json.loads((Path(sequence) / 'timeline.json').read_text()).get('schema')
    if schema == SCHEMA:
        from scripts.color.export_native_color import decode_color
        return decode_color(sequence, destination)
    if schema == SPEECH_SCHEMA:
        from scripts.color.export_native_color_speech import decode_speech_color
        return decode_speech_color(sequence, destination)
    raise ValueError('Unsupported color timeline schema')


def compare_waveforms(actual, rate, reference, reference_rate):
    if rate != reference_rate or actual.shape != reference.shape:
        raise ValueError('Reference audio has a different sample rate or sample count')
    delta = actual.astype(np.float64) - reference.astype(np.float64)
    maximum = float(np.max(np.abs(delta), initial=0))
    return {'waveform_bitexact': bool(np.array_equal(actual, reference)),
            'max_absolute_waveform_error': maximum,
            'waveform_rmse': float(np.sqrt(np.mean(delta ** 2))),
            'numerical_tolerance': 1e-5, 'within_numerical_tolerance': maximum <= 1e-5}


def decode_lossless(video, timeline, out, *, expected=None,
                    compare_archive_audio=False, reference_wav=None, make_preview=True):
    """Video pixels and fixed metadata synthesize the sound; refs only verify it."""
    video, timeline, out = Path(video).resolve(), Path(timeline).resolve(), output_path(out)
    if out.exists():
        raise FileExistsError(out)
    if compare_archive_audio and reference_wav is not None:
        raise ValueError('Choose either archive audio or a reference WAV for comparison')
    declaration = json.loads(timeline.read_text())
    if declaration.get('schema') not in (SCHEMA, SPEECH_SCHEMA):
        raise ValueError('Unsupported color timeline schema')
    probe = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-show_streams', '-of', 'json', str(video)]))
    streams = [s for s in probe['streams'] if s['codec_type'] == 'video']
    if len(streams) != 1 or streams[0]['codec_name'] != 'ffv1' or streams[0]['pix_fmt'] != 'gbrp16le':
        raise ValueError('Require the lossless FFV1 RGB16 archive, not the viewing MP4')
    layout = declaration['reconstructed_grayscale_layout']
    height = layout.get('physical_height', layout.get('height'))
    width = layout.get('physical_width', layout.get('width'))
    if (streams[0]['height'], streams[0]['width']) != (height, width):
        raise ValueError('Archive dimensions differ from its color timeline')
    frames = out / 'input' / 'frames'
    frames.mkdir(parents=True)
    shutil.copyfile(timeline, frames.parent / 'timeline.json')
    subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-n', '-threads', '2',
                    '-i', str(video), '-map', '0:v:0', '-an', '-vsync', '0',
                    '-pix_fmt', 'rgb48be', '-start_number', '0', str(frames / '%04d.png')], check=True)
    paths = sorted(frames.glob('*.png'))
    if len(paths) != layout['frames']:
        raise ValueError('Extracted frame count differs from the timeline')
    digest = hashlib.sha256()
    for path in paths:
        digest.update(read_canonical_pixels(path).astype('<u2', copy=False).tobytes())
    pixel_sha = digest.hexdigest()
    if expected is not None:
        if len(paths) != expected['frames'] or pixel_sha != expected['rgb48le_sha256']:
            raise ValueError('Extracted pixels differ from the registered release')
    # No archived audio, original gray sequence, native RGB or generation prompt
    # is read by this call. Only extracted PNGs + timeline + model weights enter.
    decode_frames(frames.parent, out / 'decoded')
    raw, rate = sf.read(out / 'decoded/audio_raw.wav', dtype='float32')
    actual, played_rate = sf.read(out / 'decoded/audio_float.wav', dtype='float32')
    if raw.ndim != 1 or actual.shape != raw.shape or rate != played_rate or not np.isfinite(actual).all():
        raise ValueError('Decoder produced invalid mono audio')
    raw_sha = hashlib.sha256(raw.astype('<f4').tobytes()).hexdigest()
    playback_sha = hashlib.sha256(actual.astype('<f4').tobytes()).hexdigest()
    verification = {
        'schema': declaration['schema'], 'device': 'cpu',
        'input_video_sha256': sha(video), 'input_timeline_sha256': sha(timeline),
        'canonical_pixel_stream_sha256': pixel_sha, 'frame_count': len(paths),
        'registered_pixel_hash_checked': expected is not None,
        'audio_sample_rate': rate, 'sample_count': len(actual),
        'raw_waveform_sha256': raw_sha, 'playback_waveform_sha256': playback_sha,
        'synthesis_inputs': ['lossless RGB16 video pixels', 'fixed color timeline', 'pinned matching vocoder'],
        'archive_audio_used_for_synthesis': False,
        'reference_read_after_reconstruction': False,
        'note': 'MP4 is a lossy viewing copy. CPU kernels may change waveform rounding; exact pixels and numerical tolerance are reported separately.'}
    if expected is not None:
        if len(actual) != expected['audio_samples'] or rate != expected['audio_sample_rate']:
            raise ValueError('Audio duration differs from the release manifest')
        verification['registered_raw_waveform_hash_match'] = raw_sha == expected['raw_audio_f32le_sha256']
        verification['registered_playback_waveform_hash_match'] = playback_sha == expected['playback_audio_f32le_sha256']
    # Reference audio is opened ONLY AFTER the complete frame-only synthesis.
    if compare_archive_audio:
        audio_streams = [s for s in probe['streams'] if s['codec_type'] == 'audio']
        if len(audio_streams) != 1 or audio_streams[0]['codec_name'] != 'pcm_f32le':
            raise ValueError('Reference archive must have one float32 PCM audio stream')
        reference_rate = int(audio_streams[0]['sample_rate'])
        reference = np.frombuffer(subprocess.check_output([
            'ffmpeg', '-v', 'error', '-nostdin', '-i', str(video), '-map', '0:a:0',
            '-vn', '-c:a', 'pcm_f32le', '-f', 'f32le', '-']), dtype='<f4')
        verification.update(compare_waveforms(actual, rate, reference, reference_rate),
                            reference_read_after_reconstruction=True)
    elif reference_wav is not None:
        reference, reference_rate = sf.read(reference_wav, dtype='float32')
        verification.update(compare_waveforms(actual, rate, reference, reference_rate),
                            reference_read_after_reconstruction=True)
    write_json(out / 'verification.json', verification)
    if verification.get('within_numerical_tolerance') is False:
        raise ArithmeticError('Frame recovery succeeded but waveform comparison failed; see verification.json')
    if make_preview:
        subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-n', '-i', str(video),
                        '-i', str(out / 'decoded/audio.wav'), '-map', '0:v:0', '-map', '1:a:0',
                        '-c:v', 'libx264', '-crf', '18', '-preset', 'veryfast', '-pix_fmt', 'yuv420p',
                        '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', '-threads', '2',
                        str(out / 'redecoded.mp4')], check=True)
    return verification


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', required=True, type=Path)
    parser.add_argument('--timeline', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument('--compare-archive-audio', action='store_true')
    reference.add_argument('--reference-wav', type=Path)
    parser.add_argument('--no-preview', action='store_true')
    args = parser.parse_args()
    report = decode_lossless(args.video, args.timeline, args.out,
                            compare_archive_audio=args.compare_archive_audio,
                            reference_wav=args.reference_wav, make_preview=not args.no_preview)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
