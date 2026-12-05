"""Recover the existing joint model's native colors without changing decoded sound.

This is an export experiment, not a new generation or an external colorizer.
Each stored RGB16 pixel has exactly three times the original gray16 value as
its channel sum. The decoder opens only the new PNGs and their fixed timeline.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, str(RELEASE))

import cv2
import numpy as np
from PIL import Image, ImageDraw
import soundfile as sf
import torch

from videosthatsound.audio_gain import _apply_recorded_gain
from videosthatsound.color_frames import read_canonical_pixels
from videosthatsound.gray_time_adapter import readout_numpy
from videosthatsound.gray_time_hq import HQGrayLayout, POLICY
from videosthatsound.gray_time_export import _runtime
from videosthatsound.models import load_vocoder
from videosthatsound.representation import HOP, SAMPLE_RATE, audio_stats, image_to_logmel

SCHEMA = 'native_color_exact_rgb_mean_area2_time_v1'
COLOR_RULE = {
    'operator': 'Arithmetic RGB mean, not weighted luminance',
    'integer_rule': 'Sum uint16 RGB channels as uint32; require sum divisible by 3; divide exactly by 3',
    'next_step': 'Unchanged grayscale 2x2 area mean, global FIR, original HiFi-GAN',
    'weighted_luma_or_gamma_conversion': False,
}


def inside(path):
    return Path(path).resolve()


def output_path(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('Choose an output directory inside this repository')
    parent = path.parent
    while not parent.exists():
        parent = parent.parent
    if shutil.disk_usage(parent).free < 8 * 2**30:
        raise RuntimeError('Keep at least 8 GiB free before starting a color export or decode')
    return path


def label_path(path):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def array_sha(value, dtype):
    return hashlib.sha256(np.asarray(value, dtype=dtype).tobytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def quantize_native_color(rgb, gray16):
    """Nearest bounded RGB integers with channel sum exactly 3*gray16.

    Start at independently rounded native RGB. The few remaining integer units
    go to the channels with the smallest increase in squared rounding error.
    This is only constrained file quantization; no spectrum is pasted in.
    """
    rgb = np.asarray(rgb, dtype=np.float64)
    gray16 = np.asarray(gray16)
    if rgb.shape != gray16.shape + (3,) or gray16.dtype != np.uint16:
        raise ValueError('Expected native RGB and matching uint16 grayscale')
    if not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
        raise ValueError('Native model RGB must be finite and in [0,1]')
    native_gray16 = np.rint(rgb.mean(-1) * 65535).astype(np.uint16)
    if not np.array_equal(native_gray16, gray16):
        raise ValueError('Reference grayscale is not this native RGB export')
    ideal = rgb * 65535
    integers = np.rint(ideal).astype(np.int64)
    residual = (3 * gray16.astype(np.int64) - integers.sum(-1)).reshape(-1)
    if np.max(np.abs(residual), initial=0) > 2:
        raise ArithmeticError('Unexpected independent-rounding residual')
    flat = integers.reshape(-1, 3)
    target = ideal.reshape(-1, 3)
    for _ in range(2):
        positive = np.flatnonzero(residual > 0)
        negative = np.flatnonzero(residual < 0)
        if len(positive):
            error = np.where(flat[positive] < 65535, target[positive] - flat[positive], -np.inf)
            channel = error.argmax(1)
            flat[positive, channel] += 1
            residual[positive] -= 1
        if len(negative):
            error = np.where(flat[negative] > 0, target[negative] - flat[negative], np.inf)
            channel = error.argmin(1)
            flat[negative, channel] -= 1
            residual[negative] += 1
    if np.any(residual) or integers.min() < 0 or integers.max() > 65535:
        raise ArithmeticError('Bounded integer balancing failed')
    result = integers.astype(np.uint16)
    if not np.array_equal(result.sum(-1, dtype=np.uint32), gray16.astype(np.uint32) * 3):
        raise ArithmeticError('Stored RGB changed the grayscale information')
    return result


def exact_gray16(pixels):
    if pixels.dtype != np.uint16 or pixels.ndim != 3 or pixels.shape[-1] != 3:
        raise ValueError('Expected canonical RGB16 pixels')
    sums = pixels.sum(-1, dtype=np.uint32)
    if np.any(sums % 3):
        raise ValueError('Color encoding does not have exactly representable gray16 means')
    return (sums // 3).astype(np.uint16)


def read_color_spectrum(sequence):
    """Read only actual color PNGs and timeline; no original media or manifest."""
    sequence = inside(sequence)
    timeline = json.loads((sequence / 'timeline.json').read_text())
    if timeline.get('schema') != SCHEMA or timeline.get('color_reduction') != COLOR_RULE:
        raise ValueError('Unknown color encoding')
    if timeline.get('audio_reconstruction') != POLICY:
        raise ValueError('Changed audio reconstruction policy')
    layout = HQGrayLayout.from_metadata(timeline['reconstructed_grayscale_layout'])
    paths = sorted((sequence / 'frames').glob('*.png'))
    if [p.name for p in paths] != [f'{i:04d}.png' for i in range(layout.frames)]:
        raise ValueError('Frame count/order differs from timeline')
    area = np.empty((layout.frames, 256, layout.width // 2), dtype=np.uint32)
    pixel_digest = hashlib.sha256()
    gray_digest = hashlib.sha256()
    for index, path in enumerate(paths):
        pixels = read_canonical_pixels(path)
        if pixels.shape != (layout.height, layout.width, 3):
            raise ValueError('Unexpected color frame geometry')
        gray = exact_gray16(pixels)
        area[index] = gray.reshape(256, 2, layout.width // 2, 2).sum((1, 3), dtype=np.uint32)
        pixel_digest.update(pixels.astype('<u2', copy=False).tobytes())
        gray_digest.update(gray.astype('<u2', copy=False).tobytes())
    spectrum, clamp = readout_numpy(area.astype(np.float64) / (4 * 65535), layout.effective,
                                    return_diagnostics=True)
    mel = image_to_logmel(torch.from_numpy(spectrum))
    report = {
        'schema': SCHEMA, 'audio_inputs': ['actual color RGB16 PNGs', 'fixed timeline', 'original HiFi-GAN weights'],
        'original_grayscale_or_native_rgb_or_old_audio_read': False,
        'ordered_rgb16_pixels_sha256': pixel_digest.hexdigest(),
        'ordered_reconstructed_gray16_sha256': gray_digest.hexdigest(),
        'spatial_integer_sums_sha256': array_sha(area, '<u4'),
        'spectrum_float32_sha256': array_sha(spectrum, '<f4'),
        'logmel_float32_sha256': array_sha(mel.numpy(), '<f4'),
        'timeline_sha256': sha(sequence / 'timeline.json'), 'clamp_diagnostics': clamp,
        'color_reduction': COLOR_RULE, 'lossy_spatial_and_temporal_readout': True,
        'time_and_frequency_rules_changed': False,
    }
    return layout, spectrum, mel, report


@torch.inference_mode()
def decode_color(sequence, out, *, vocoder=None):
    out = output_path(out)
    out.mkdir(parents=True, exist_ok=True)
    for filename in ['audio_raw.wav', 'audio_float.wav', 'audio.wav', 'audio_diagnostics.json']:
        if (out / filename).exists():
            raise FileExistsError(out / filename)
    torch.set_num_threads(4)
    layout, spectrum, mel, report = read_color_spectrum(sequence)
    if vocoder is None:
        vocoder = load_vocoder('cpu')
    raw = vocoder(mel[None]).flatten().float().cpu().numpy()
    if raw.shape != (layout.effective.target_cols * HOP,) or not np.isfinite(raw).all():
        raise ArithmeticError('Vocoder produced an invalid waveform')
    played, gain = _apply_recorded_gain(raw, POLICY)
    sf.write(out / 'audio_raw.wav', raw, SAMPLE_RATE, subtype='FLOAT')
    sf.write(out / 'audio_float.wav', played, SAMPLE_RATE, subtype='FLOAT')
    sf.write(out / 'audio.wav', played, SAMPLE_RATE, subtype='PCM_16')
    Image.fromarray(np.rint(spectrum * 65535).astype(np.uint16)).save(out / 'spectrogram.png')
    report.update(vocoder_calls=1, vocoder_device='cpu', gain=gain, runtime=_runtime(),
                  raw_statistics=audio_stats(raw), playback_statistics=audio_stats(played))
    write_json(out / 'audio_diagnostics.json', report)
    return layout, spectrum, report


def mux(out, layout, lossless=False):
    filename = 'video_exact.mkv' if lossless else 'video.mp4'
    command = ['ffmpeg', '-v', 'error', '-nostdin', '-n', '-framerate', str(layout.effective.fps_fraction),
               '-i', str(out / ('frames/%04d.png' if lossless else 'display/%04d.png')),
               '-i', str(out / ('audio_float.wav' if lossless else 'audio.wav')),
               '-map', '0:v:0', '-map', '1:a:0']
    command += (['-c:v', 'ffv1', '-level', '3', '-pix_fmt', 'gbrp16le', '-c:a', 'pcm_f32le'] if lossless else
                ['-c:v', 'libx264', '-crf', '16', '-preset', 'veryfast', '-pix_fmt', 'yuv420p',
                 '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart'])
    command += ['-threads', '2', str(out / filename)]
    subprocess.run(command, check=True, capture_output=True)
    return {'file': filename, 'sha256': sha(out / filename), 'bytes': (out / filename).stat().st_size,
            'command': command, 'exactness_independently_verified': False,
            'role': 'Lossless RGB16 and float PCM archive; verify readback separately' if lossless else
                    'Lossy color viewing copy; its pixels and AAC audio are not exact reconstruction inputs'}


def export(source, baseline, out):
    started = time.monotonic()
    source, baseline, out = inside(source), inside(baseline), output_path(out)
    if out.exists():
        raise FileExistsError(out)
    original = json.loads((source / 'manifest.json').read_text())
    previous = json.loads((baseline / 'hq_export.json').read_text())
    provenance = previous['provenance']
    # Relocated archives need not retain the original machine's path prefix.
    # The recorded generation manifest/native hashes and every gray pixel below
    # establish source identity; the old path remains descriptive provenance.
    if provenance['source_generation_manifest_sha256'] != sha(source / 'manifest.json'):
        raise ValueError('Native generation manifest changed')
    native_path = source / 'terminal_native_rgb.npy'
    native_sha = sha(native_path)
    if native_sha != provenance['source_native_rgb_sha256']:
        raise ValueError('Native RGB differs from the established grayscale source')
    native = np.load(native_path, mmap_mode='r', allow_pickle=False)
    layout = HQGrayLayout.from_metadata(previous['layout'])
    indices = provenance['retained_source_indices']
    if len(indices) != layout.frames or indices != list(range(indices[0], indices[-1] + 1)):
        raise ValueError('Require an unchanged contiguous baseline frame interval')
    if native.shape != tuple(provenance['source_native_shape']):
        raise ValueError('Native array geometry changed')
    out.mkdir(parents=True)
    (out / 'frames').mkdir()
    (out / 'display').mkdir()
    records, chroma_stats = [], []
    max_rgb_error, max_gray_error = 0., 0
    gray_digest = hashlib.sha256()
    for index, source_index in enumerate(indices):
        frame = native[source_index].astype(np.float64)
        old_path = baseline / 'frames' / f'{index:04d}.png'
        old = read_canonical_pixels(old_path)
        if not np.array_equal(old[..., 0], old[..., 1]) or not np.array_equal(old[..., 0], old[..., 2]):
            raise ValueError('Baseline is not physical grayscale')
        expected = np.rint(frame.mean(-1) * 65535).astype(np.uint16)
        if not np.array_equal(expected, old[..., 0]):
            raise ValueError('Baseline trimming/rounding does not match native generation')
        colored = quantize_native_color(frame, expected)
        path = out / 'frames' / f'{index:04d}.png'
        if not cv2.imwrite(str(path), np.ascontiguousarray(colored[..., ::-1])):
            raise IOError(path)
        reread = read_canonical_pixels(path)
        if not np.array_equal(reread, colored):
            raise ArithmeticError('RGB16 PNG storage changed the pixels')
        restored = exact_gray16(reread)
        max_gray_error = max(max_gray_error, int(np.abs(restored.astype(np.int32) - expected).max()))
        if max_gray_error:
            raise ArithmeticError('Export changed the original grayscale information')
        gray_digest.update(expected.astype('<u2', copy=False).tobytes())
        max_rgb_error = max(max_rgb_error, float(np.max(np.abs(reread.astype(np.float64) / 65535 - frame))))
        view = np.rint(reread.astype(np.float64) / 257).astype(np.uint8)
        Image.fromarray(view).save(out / 'display' / path.name)
        chroma = frame - frame.mean(-1, keepdims=True)
        chroma_stats.append({'frame': index, 'native_chroma_rms': float(np.sqrt(np.mean(chroma ** 2))),
                             'fraction_native_channel_range_above_0_05': float(np.mean(np.ptp(frame, axis=-1) > .05))})
        records.append({'path': str(path.relative_to(out)), 'source_frame_index': source_index,
                        'sha256': sha(path), 'baseline_gray_png_sha256': sha(old_path)})
        if index % 31 == 0:
            print(json.dumps({'exported_color_frame': index, 'out': str(out)}), flush=True)
    timeline = {'schema': SCHEMA, 'color_reduction': COLOR_RULE,
                'reconstructed_grayscale_layout': layout.metadata(), 'audio_reconstruction': POLICY}
    write_json(out / 'timeline.json', timeline)
    _, spectrum, audio_report = decode_color(out, out)
    # Only now may reference audio be opened. It never enters the new decoder.
    comparison = {'reference_audio_opened_only_after_new_synthesis': True,
                  'all_reconstructed_gray16_pixels_bitexact': max_gray_error == 0,
                  'original_grayscale_sha256': gray_digest.hexdigest()}
    if gray_digest.hexdigest() != audio_report['ordered_reconstructed_gray16_sha256']:
        raise ArithmeticError('Independent PNG readout differs from the exported grayscale')
    previous_audio = json.loads((baseline / 'hq_audio_diagnostics.json').read_text())
    comparison['spectrum_float32_bitexact'] = audio_report['spectrum_float32_sha256'] == previous_audio['source']['spectrum_float32_sha256']
    comparison['spatial_integer_sums_bitexact'] = audio_report['spatial_integer_sums_sha256'] == previous_audio['source']['spatial_integer_sums_sha256']
    comparison['logmel_float32_bitexact'] = audio_report['logmel_float32_sha256'] == previous_audio['source']['logmel_float32_sha256']
    comparison['waveforms'] = {}
    for name, dtype in [('audio_raw.wav', 'float32'), ('audio_float.wav', 'float32'), ('audio.wav', 'int16')]:
        new, rate = sf.read(out / name, dtype=dtype)
        old, old_rate = sf.read(baseline / name, dtype=dtype)
        if rate != old_rate or new.shape != old.shape:
            raise ArithmeticError('Color decoding changed audio duration or rate')
        difference = new.astype(np.float64) - old.astype(np.float64)
        comparison['waveforms'][name] = {'bitexact': bool(np.array_equal(new, old)),
                                        'max_abs_error': float(np.max(np.abs(difference))),
                                        'rmse': float(np.sqrt(np.mean(difference ** 2)))}
    comparison['gain_policy_identical'] = audio_report['gain'] == previous_audio['gain']
    comparison['passed'] = all([comparison['spectrum_float32_bitexact'], comparison['spatial_integer_sums_bitexact'],
                               comparison['logmel_float32_bitexact'], comparison['gain_policy_identical'],
                               all(v['bitexact'] for v in comparison['waveforms'].values())])
    write_json(out / 'baseline-comparison.json', comparison)
    selected = np.linspace(0, layout.frames - 1, 6).round().astype(int)
    sheet = Image.new('RGB', (layout.width * 2, (layout.height + 24) * 3), 'white')
    draw = ImageDraw.Draw(sheet)
    for panel, index in enumerate(selected):
        x, y = (panel % 2) * layout.width, (panel // 2) * (layout.height + 24)
        draw.text((x + 10, y + 5), f'Native generated color / frame {index}', fill='black')
        with Image.open(out / 'display' / f'{index:04d}.png') as image:
            sheet.paste(image, (x, y + 24))
    sheet.save(out / 'contact-sheet.jpg', quality=93)
    preview = mux(out, layout)
    lossless = mux(out, layout, lossless=True)
    snapshots = out / 'source_snapshot'
    snapshots.mkdir()
    files = [Path(__file__), RELEASE / 'videosthatsound/gray_time_adapter.py',
             RELEASE / 'videosthatsound/gray_time_hq.py', RELEASE / 'videosthatsound/color_frames.py',
             RELEASE / 'videosthatsound/representation.py', RELEASE / 'videosthatsound/audio_gain.py',
             RELEASE / 'videosthatsound/audio_level.py', RELEASE / 'videosthatsound/models.py',
             RELEASE / 'videosthatsound/vendor_hifigan.py']
    hashes = {}
    for path in files:
        shutil.copyfile(path, snapshots / path.name)
        hashes[str(path.relative_to(ROOT))] = sha(path)
    manifest = {'schema': SCHEMA, 'method': 'Recover jointly generated native RGB with exact grayscale-preserving integer quantization',
                'generation_is_new': False, 'external_colorizer_used': False, 'new_training': False,
                'external_spectrum_overlay': False, 'new_spectral_target_projection': False,
                'native_video_model_output_reused': True, 'source_generation_method': original.get('method'),
                'source_native': label_path(source), 'source_native_rgb_sha256': native_sha,
                'baseline_recorded_source_sequence': provenance['source_sequence'],
                'source_generation_manifest_sha256': sha(source / 'manifest.json'),
                'baseline_gray_sequence': label_path(baseline),
                'baseline_hq_export_sha256': sha(baseline / 'hq_export.json'),
                'baseline_timeline_sha256': sha(baseline / 'timeline.json'),
                'prompt': original['config']['prompt'], 'source_config': original['config'],
                'source_indices': indices, 'layout': timeline,
                'quantization': {'rule': 'Closest bounded RGB16 to native generated RGB with R+G+B=3*old_gray16',
                                 'maximum_channel_error_from_native_float': max_rgb_error,
                                 'maximum_gray16_integer_error': max_gray_error,
                                 'saturation_or_contrast_adjustment': False},
                'canonical_pngs': records, 'chroma_statistics': chroma_stats,
                'audio': audio_report, 'comparison': comparison, 'preview': preview, 'lossless': lossless,
                'source_sha256': hashes, 'seconds': time.monotonic() - started,
                'quality_approved': False,
                'limitations': ['Native color may be muted; no independent recoloring is introduced.',
                                'Ordinary weighted RGB luminance is not the arithmetic mean used for sound.',
                                'MP4 is lossy; use RGB16 PNGs or verified lossless MKV for exact reconstruction.',
                                'Temporal/frequency filtering is unchanged from the existing grayscale method.']}
    write_json(out / 'manifest.json', manifest)
    print(json.dumps({'complete': str(out), 'comparison_passed': comparison['passed'],
                      'seconds': manifest['seconds'], 'maximum_channel_error': max_rgb_error}), flush=True)
    if not comparison['passed']:
        raise ArithmeticError('Color export completed, but exact baseline audio comparison did not pass')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    create = commands.add_parser('export')
    create.add_argument('--source', required=True, type=Path)
    create.add_argument('--baseline', required=True, type=Path)
    create.add_argument('--out', required=True, type=Path)
    decode = commands.add_parser('decode')
    decode.add_argument('--sequence', required=True, type=Path)
    decode.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'export':
        export(args.source, args.baseline, args.out)
    else:
        if args.out.exists():
            raise FileExistsError(args.out)
        decode_color(args.sequence, args.out)


if __name__ == '__main__':
    main()
