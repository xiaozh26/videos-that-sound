"""Canonical grayscale export and PNG-only recovery for the fixed time adapter.

The image export is ordinary arithmetic grayscale conversion and RGB16 rounding.
Only the reopened PNGs define the soundtrack.  The changed horizontal time scale
and whole-canvas anti-alias filter are declared in the layout; this is not the
original one-pixel-column-per-10-ms decoder or an invertible image codec.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image
import scipy
import soundfile as sf
import torch

from . import ROOT
from .color_frames import read_canonical_pixels
from .gray_time_adapter import GrayTimeLayout, readout_numpy
from .representation import HOP, SAMPLE_RATE, audio_stats, image_to_logmel
from .audio_gain import _apply_recorded_gain


SCHEMA = 'gray_time_canonical_frames_v1'
METHOD = 'gray_full_canvas_antialias_original_hifigan_once_v1'
CPU_THREADS = 4
CHANNEL_MAX = 65535
GAIN_POLICY = {'method': METHOD, 'peak_limit': .95,
               'level_calibration': {'target_rms': .08, 'max_gain': 100., 'peak_limit': .95}}


def _inside(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('Keep every artifact inside the project')
    return path


def _sha(values):
    return hashlib.sha256(values).hexdigest()


def _json(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False) + '\n')


def _require_new(sequence, names):
    for name in names:
        if (sequence / name).exists():
            raise FileExistsError(sequence / name)


def _runtime():
    return {'device': 'cpu', 'torch': str(torch.__version__),
            'torch_cpu_threads': torch.get_num_threads(), 'numpy': np.__version__,
            'scipy': scipy.__version__, 'soundfile': sf.__version__,
            'cross_backend_bitexactness_claimed': False}


def export_gray_time_frames(out, final_rgb, adapter, prompt=None):
    """Save native final RGB as ordinary grayscale; no target or projection."""
    if not isinstance(adapter, GrayTimeLayout):
        raise TypeError('adapter must be the fixed GrayTimeLayout')
    out = _inside(out)
    _require_new(out, ('frames', 'display', 'timeline.json', 'gray_frame_export.json'))
    values = (final_rgb.detach().cpu().numpy() if isinstance(final_rgb, torch.Tensor)
              else np.asarray(final_rgb))
    if values.shape != (adapter.frames, adapter.height, adapter.width, 3):
        raise ValueError('Expected native FHWC RGB matching the declared layout')
    if not np.issubdtype(values.dtype, np.floating):
        raise ValueError('Native RGB input must be normalized floating point')
    if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
        raise ValueError('Native final RGB must be finite and in [0,1]; export does not clamp it')
    gray = values.astype(np.float64).mean(axis=-1)
    gray16 = np.rint(gray * CHANNEL_MAX).astype(np.uint16)
    quantization_error = float(np.max(np.abs(gray16.astype(np.float64) / CHANNEL_MAX - gray)))
    if quantization_error > .500001 / CHANNEL_MAX:
        raise ArithmeticError('Grayscale rounding exceeded half a uint16 count')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'frames').mkdir()
    (out / 'display').mkdir()
    records = []
    for index, plane in enumerate(gray16):
        path = out / 'frames' / f'{index:04d}.png'
        frame = np.repeat(plane[..., None], 3, axis=-1)
        if not cv2.imwrite(str(path), frame):
            raise IOError('Canonical grayscale RGB16 PNG write failed')
        reread = read_canonical_pixels(path)
        if not np.array_equal(reread, frame):
            raise ArithmeticError('Canonical PNG changed the exported pixels')
        path.chmod(0o444)
        Image.fromarray(np.rint(plane.astype(np.float64) / 257.).astype(np.uint8)).save(out / 'display' / path.name)
        records.append({'path': str(path.relative_to(out)), 'sha256': _sha(path.read_bytes()),
                        'rgb16_pixels_sha256': _sha(reread.astype('<u2').tobytes())})
    timeline = {'schema': SCHEMA, 'layout': adapter.metadata(),
                'audio_reconstruction': json.loads(json.dumps(GAIN_POLICY)),
                'canonical_pixels': 'RGB uint16 PNG, physical R=G=B, normalized gray=R/65535',
                'frame_order': 'frames/0000.png through the declared final index, inclusive'}
    _json(out / 'timeline.json', timeline)
    report = {'timeline': timeline, 'prompt': prompt, 'canonical_pngs': records,
              'grayscale_conversion': 'native RGB -> float64 arithmetic channel mean -> round(gray*65535) -> repeat into R,G,B',
              'ordinary_rounding_max_error': quantization_error, 'ordinary_rounding_bound': .5 / CHANNEL_MAX,
              'final_spectrum_projection': False, 'external_target_spectrum_used': False,
              'grayscale_is_physical_equal_rgb': True, 'gamma_or_chroma_encoding': False,
              'display_pngs_authoritative_for_audio': False, 'quality_approved': False}
    _json(out / 'gray_frame_export.json', report)
    return report


def load_gray_time_spectrogram(sequence):
    """Read only fixed metadata and canonical PNGs, never a cached spectrum."""
    sequence = _inside(sequence)
    metadata = json.loads((sequence / 'timeline.json').read_text())
    if metadata.get('schema') != SCHEMA:
        raise ValueError('Wrong gray-time frame schema')
    layout = GrayTimeLayout.from_metadata(metadata['layout'])
    policy = metadata.get('audio_reconstruction')
    if policy != GAIN_POLICY:
        raise ValueError('Unrecognized fixed audio playback policy')
    paths = sorted((sequence / 'frames').glob('*.png'))
    if [p.name for p in paths] != [f'{i:04d}.png' for i in range(layout.frames)]:
        raise ValueError('Canonical PNG count/order differs from the layout')
    frames = np.stack([read_canonical_pixels(path) for path in paths])
    if frames.shape != (layout.frames, layout.height, layout.width, 3) or frames.dtype != np.uint16:
        raise ValueError('Expected the declared FHWC RGB16 canonical PNGs')
    if not np.array_equal(frames[..., 0], frames[..., 1]) or not np.array_equal(frames[..., 0], frames[..., 2]):
        raise ValueError('Gray-time recovery requires physical R=G=B; hidden color is forbidden')
    gray = frames[..., 0].astype(np.float64) / CHANNEL_MAX
    spectrum, diagnostics = readout_numpy(gray, layout, return_diagnostics=True)
    if spectrum.shape != (256, layout.target_cols) or spectrum.dtype != np.float32:
        raise ValueError('Time adapter returned an unexpected spectrogram shape or dtype')
    mel = image_to_logmel(torch.from_numpy(spectrum))
    source = {'inputs': ['all canonical RGB16 grayscale PNGs in explicit order',
                         'fixed timeline.json layout and fixed scalar gain policy',
                         'original pretrained Auffusion HiFiGAN'],
              'canonical_png_sha256': [_sha(p.read_bytes()) for p in paths],
              'ordered_rgb16_pixels_sha256': _sha(frames.astype('<u2').tobytes()),
              'timeline_sha256': _sha((sequence / 'timeline.json').read_bytes()),
              'derived_spectrum_float32_sha256': _sha(spectrum.astype('<f4').tobytes()),
              'logmel_float32_sha256': _sha(mel.numpy().astype('<f4').tobytes()),
              'saved_spectrum_or_waveform_or_latent_read': False,
              'prompts_or_generation_manifest_read': False}
    audit = {'frames': layout.frames, 'source_columns': layout.source_cols,
             'mel_columns': layout.target_cols, 'samples': layout.target_cols * HOP,
             'duration_seconds': float(layout.duration), 'frame_rgb_channels_exactly_equal': True,
             'all_source_columns_considered': True, 'no_frequency_pooling_or_permutation': True,
             'frequency_flip_applied_once_by_original_logmel_converter': True,
             'horizontal_time_scale_changed': True, 'original_pixel_10ms_mapping': False,
             'lossy_antialias_downsampling': True, 'filter_clamp_diagnostics': diagnostics,
             'filter_crosses_frame_boundaries': True,
             'single_output_column_single_frame_ownership_claimed': False,
             'isolated_frame_waveform_equality_claimed': False,
             'per_frame_waveform_mix': False, 'playback_crop_samples': None,
             'quality_approved': False}
    return layout, policy, spectrum, mel, audit, source


@torch.inference_mode()
def decode_gray_time_audio(sequence, vocoder=None):
    """One original CPU vocoder call over the whole PNG-derived timeline."""
    torch.set_num_threads(CPU_THREADS)
    layout, policy, spectrum, mel, audit, source = load_gray_time_spectrogram(sequence)
    if vocoder is None:
        from .models import load_vocoder
        vocoder = load_vocoder('cpu')
    raw = vocoder(mel[None]).flatten().float().cpu().numpy()
    if raw.shape != (layout.target_cols * HOP,) or not np.isfinite(raw).all():
        raise ValueError('Original HiFiGAN returned nonfinite or wrong-duration whole-track audio')
    audio, gain = _apply_recorded_gain(raw, policy)
    if np.abs(audio).max() > 1:
        raise ValueError('Recorded playback policy would clip PCM')
    return {'layout': layout, 'policy': policy, 'spectrum': spectrum, 'mel': mel,
            'raw': raw, 'audio': audio, 'gain': gain, 'readout': audit, 'source': source,
            'runtime': _runtime()}


def write_gray_time_audio(out, decoded):
    """Persist reconstruction outputs without accessing any reference waveform."""
    out = _inside(out)
    _require_new(out, ('audio_raw.wav', 'audio_float.wav', 'audio.wav', 'gray_audio_diagnostics.json'))
    out.mkdir(parents=True, exist_ok=True)
    sf.write(out / 'audio_raw.wav', decoded['raw'], SAMPLE_RATE, subtype='FLOAT')
    sf.write(out / 'audio_float.wav', decoded['audio'], SAMPLE_RATE, subtype='FLOAT')
    sf.write(out / 'audio.wav', decoded['audio'], SAMPLE_RATE, subtype='PCM_16')
    report = {'method': METHOD, 'layout': decoded['layout'].metadata(),
              'vocoder_calls': 1, 'vocoder_device': 'cpu', 'source': decoded['source'],
              'readout': decoded['readout'], 'runtime': decoded['runtime'], 'gain': decoded['gain'],
              'raw_statistics': audio_stats(decoded['raw']),
              'playback_statistics': audio_stats(decoded['audio']),
              'audio_files': {'raw': 'audio_raw.wav', 'playback_float': 'audio_float.wav', 'playback_pcm16': 'audio.wav'},
              'quality_approved': False}
    _json(out / 'gray_audio_diagnostics.json', report)
    return report


def mux_gray_time_video(sequence, *, lossless=False):
    sequence = _inside(sequence)
    layout = GrayTimeLayout.from_metadata(json.loads((sequence / 'timeline.json').read_text())['layout'])
    name = 'video_exact.mkv' if lossless else 'video.mp4'
    _require_new(sequence, (name, 'lossless_container.json' if lossless else 'preview_container.json'))
    audio_path = sequence / ('audio_float.wav' if lossless else 'audio.wav')
    info = sf.info(audio_path)
    if info.frames != layout.target_cols * HOP or info.samplerate != SAMPLE_RATE or info.channels != 1:
        raise ValueError('Whole-track audio length does not equal the declared video duration')
    command = ['ffmpeg', '-v', 'error', '-nostdin', '-n', '-framerate', str(layout.fps_fraction),
               '-i', str(sequence / ('frames/%04d.png' if lossless else 'display/%04d.png')),
               '-i', str(audio_path), '-map', '0:v:0', '-map', '1:a:0', '-frames:v', str(layout.frames)]
    command += (['-c:v', 'ffv1', '-level', '3', '-pix_fmt', 'gbrp16le', '-c:a', 'pcm_f32le'] if lossless else
                ['-c:v', 'libx264', '-crf', '16', '-preset', 'veryfast', '-pix_fmt', 'yuv420p',
                 '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart'])
    command += ['-threads', '2', str(sequence / name)]
    subprocess.run(command, check=True, capture_output=True)
    report = {'file': name, 'command': command, 'lossless_codec_requested': lossless,
              'authoritative_pixels': 'frames/*.png', 'canonical_pixel_recovery_verified': False,
              'audio_recovery_verified': False, 'browser_support_verified': False,
              'display_warning': ('FFV1 RGB16 / float PCM archive; exact recovery requires independent readback.' if lossless else
                                  'Lossy gray8/YUV420/AAC preview. Do not use MP4 pixels as the exact soundtrack source.'),
              'quality_approved': False}
    _json(sequence / ('lossless_container.json' if lossless else 'preview_container.json'), report)
    return report


def export_gray_time(out, final_rgb, adapter, prompt=None, *, vocoder=None, mux=True):
    """Export final native RGB and recover all audio solely from its saved gray PNGs.

    The optional vocoder and mux arguments allow bounded CPU contract tests. The
    production default loads the original pretrained CPU HiFiGAN and muxes both
    inspection formats. No supplied target spectrum or waveform is accepted.
    """
    out = _inside(out)
    _require_new(out, ('gray_time_export.json', 'audio_raw.wav', 'audio_float.wav', 'audio.wav',
                       'video.mp4', 'video_exact.mkv'))
    frames = export_gray_time_frames(out, final_rgb, adapter, prompt)
    decoded = decode_gray_time_audio(out, vocoder)
    audio = write_gray_time_audio(out, decoded)
    preview = mux_gray_time_video(out) if mux else None
    lossless = mux_gray_time_video(out, lossless=True) if mux else None
    report = {'schema': SCHEMA, 'frame_export': frames, 'audio': audio,
              'preview_container': preview, 'lossless_container': lossless,
              'spectrum_source': 'Only actual reopened physical grayscale RGB16 PNG pixels',
              'final_spectrum_projection': False, 'quality_approved': False}
    _json(out / 'gray_time_export.json', report)
    return report
