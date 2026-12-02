"""Physical high-resolution grayscale frames with an explicit area2 decoder.

Sound is synthesized from actual HQ PNGs only: equal-channel gray16 -> 2x2 gray
area mean without requantization -> existing temporal FIR -> original HiFiGAN.
This is a declared changed representation, not the native ITS pixel-hop mapping.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image
import soundfile as sf
import torch

from . import ROOT
from .color_frames import read_canonical_pixels
from .gray_time_adapter import GrayTimeLayout, readout_numpy
from .gray_time_export import _runtime
from .representation import HOP, SAMPLE_RATE, audio_stats, image_to_logmel
from .audio_gain import _apply_recorded_gain


SCHEMA = 'hq_gray_area2_time_frames_v1'
METHOD = 'actual_hq_gray16_area2_global_fir_original_hifigan_once_v1'
POLICY = {'method': METHOD, 'peak_limit': .95,
          'level_calibration': {'target_rms': .08, 'max_gain': 100., 'peak_limit': .95}}


def inside(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('Keep all artifacts inside the project')
    return path


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(16*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


@dataclass(frozen=True)
class HQGrayLayout:
    frames: int
    width: int
    fps: float = 25.
    height: int = 512

    def __post_init__(self):
        if type(self.height) is not int or self.height != 512 or type(self.width) is not int or self.width < 2 or self.width % 2:
            raise ValueError('Require physical height512 and an even physical width')
        _ = self.effective  # Validate frame count, exact duration and FIR ratio.

    @property
    def effective(self):
        return GrayTimeLayout(frames=self.frames, height=256, width=self.width//2, fps=self.fps)

    def metadata(self):
        return {'schema': SCHEMA, 'frames': self.frames, 'physical_height': self.height,
            'physical_width': self.width, 'fps': float(self.fps),
            'canonical_pixels': 'Physical RGB16 PNG with R=G=B; use one equal channel',
            'spatial_readout': {'factor': 2, 'operator': 'Nonoverlapping 2x2 arithmetic gray area mean',
                'arithmetic': 'uint32 sum of four uint16 gray pixels, float64 divide by 4*65535',
                'padding_or_crop': None, 'intermediate_requantization': False, 'gamma': 1.},
            'effective_time_layout': self.effective.metadata(),
            'original_ITS_pixel_hop_mapping': False, 'lossy_spatial_and_temporal_readout': True}

    @classmethod
    def from_metadata(cls, value):
        layout = cls(frames=value['frames'], height=value['physical_height'], width=value['physical_width'], fps=value['fps'])
        if value != layout.metadata():
            raise ValueError('HQ layout differs from the fixed area2/time decoder')
        return layout


def gray_area_sums(pixels, layout):
    if pixels.shape != (layout.height, layout.width, 3) or pixels.dtype != np.uint16:
        raise ValueError('Expected declared physical RGB16 HQ frame')
    if not np.array_equal(pixels[..., 0], pixels[..., 1]) or not np.array_equal(pixels[..., 0], pixels[..., 2]):
        raise ValueError('HQ audio must come from physically equal grayscale channels')
    return pixels[..., 0].reshape(256, 2, layout.width//2, 2).sum(axis=(1, 3), dtype=np.uint32)


def load_hq_spectrogram(sequence):
    """Only frames + fixed timeline are read; no provenance/audio/latent input."""
    sequence = inside(sequence)
    timeline = json.loads((sequence/'timeline.json').read_text())
    if timeline.get('schema') != SCHEMA or timeline.get('audio_reconstruction') != POLICY:
        raise ValueError('Wrong HQ schema or fixed audio policy')
    layout = HQGrayLayout.from_metadata(timeline['layout'])
    paths = sorted((sequence/'frames').glob('*.png'))
    if [path.name for path in paths] != [f'{i:04d}.png' for i in range(layout.frames)]:
        raise ValueError('HQ PNG count/order differs from the declaration')
    sums = np.empty((layout.frames, 256, layout.width//2), dtype=np.uint32)
    pixel_digest = hashlib.sha256()
    hashes = []
    for i, path in enumerate(paths):
        pixels = read_canonical_pixels(path)
        sums[i] = gray_area_sums(pixels, layout)
        pixel_digest.update(pixels.astype('<u2', copy=False).tobytes())
        hashes.append(sha_file(path))
    effective = sums.astype(np.float64)/(4*65535)
    spectrum, clamp = readout_numpy(effective, layout.effective, return_diagnostics=True)
    mel = image_to_logmel(torch.from_numpy(spectrum))
    source = {'inputs': ['Actual physical HQ grayscale RGB16 PNGs', 'Fixed HQ timeline and scalar gain policy', 'Original CPU HiFiGAN'],
        'canonical_png_sha256': hashes, 'ordered_rgb16_pixels_sha256': pixel_digest.hexdigest(),
        'timeline_sha256': sha_file(sequence/'timeline.json'),
        'spatial_integer_sums_sha256': hashlib.sha256(sums.astype('<u4', copy=False).tobytes()).hexdigest(),
        'spectrum_float32_sha256': hashlib.sha256(spectrum.astype('<f4', copy=False).tobytes()).hexdigest(),
        'logmel_float32_sha256': hashlib.sha256(mel.numpy().astype('<f4', copy=False).tobytes()).hexdigest(),
        'saved_audio_spectrum_latent_or_source_video_read': False,
        'generation_manifest_prompt_or_native_rgb_read': False}
    audit = {'physical_frames': layout.frames, 'physical_height': layout.height, 'physical_width': layout.width,
        'effective_height': 256, 'effective_width': layout.width//2,
        'duration_seconds': float(layout.effective.duration), 'audio_samples': layout.effective.target_cols*HOP,
        'mel_columns': layout.effective.target_cols, 'physical_rgb_channels_identical': True,
        'all_present_pixels_used': True, 'intermediate_spatial_requantization': False,
        'filter_crosses_frame_boundaries': True, 'isolated_frame_waveform_equality_claimed': False,
        'per_frame_waveform_mixing': False, 'waveform_crop': None, 'clamp_diagnostics': clamp,
        'original_ITS_pixel_hop_mapping': False, 'quality_approved': False}
    return layout, spectrum, mel, source, audit


@torch.inference_mode()
def decode_hq_audio(sequence, vocoder=None):
    torch.set_num_threads(4)
    layout, spectrum, mel, source, audit = load_hq_spectrogram(sequence)
    if vocoder is None:
        from .models import load_vocoder
        vocoder = load_vocoder('cpu')
    raw = vocoder(mel[None]).flatten().float().cpu().numpy()
    if raw.shape != (layout.effective.target_cols*HOP,) or not np.isfinite(raw).all():
        raise ValueError('HiFiGAN returned invalid whole-track duration/values')
    audio, gain = _apply_recorded_gain(raw, POLICY)
    if np.max(np.abs(audio)) > 1:
        raise ValueError('HQ playback policy would clip PCM')
    return {'layout': layout, 'spectrum': spectrum, 'mel': mel, 'source': source,
            'readout': audit, 'raw': raw, 'audio': audio, 'gain': gain, 'runtime': _runtime()}


def write_hq_audio(out, decoded):
    out = inside(out)
    for name in ('audio_raw.wav', 'audio_float.wav', 'audio.wav', 'hq_audio_diagnostics.json'):
        if (out/name).exists():
            raise FileExistsError(out/name)
    out.mkdir(parents=True, exist_ok=True)
    sf.write(out/'audio_raw.wav', decoded['raw'], SAMPLE_RATE, subtype='FLOAT')
    sf.write(out/'audio_float.wav', decoded['audio'], SAMPLE_RATE, subtype='FLOAT')
    sf.write(out/'audio.wav', decoded['audio'], SAMPLE_RATE, subtype='PCM_16')
    report = {'method': METHOD, 'layout': decoded['layout'].metadata(), 'source': decoded['source'],
        'readout': decoded['readout'], 'gain': decoded['gain'], 'runtime': decoded['runtime'],
        'vocoder_calls': 1, 'vocoder_device': 'cpu', 'raw_statistics': audio_stats(decoded['raw']),
        'playback_statistics': audio_stats(decoded['audio']), 'quality_approved': False}
    write_json(out/'hq_audio_diagnostics.json', report)
    return report


def mux_hq_video(sequence, layout, *, lossless=False):
    sequence = inside(sequence)
    filename = 'video_exact.mkv' if lossless else 'video.mp4'
    if (sequence/filename).exists():
        raise FileExistsError(sequence/filename)
    audio = sequence/('audio_float.wav' if lossless else 'audio.wav')
    info = sf.info(audio)
    if info.frames != layout.effective.target_cols*HOP or info.samplerate != SAMPLE_RATE or info.channels != 1:
        raise ValueError('HQ audio does not match the complete present video interval')
    frame_directory = sequence/('frames' if lossless else 'display')
    expected_names = [f'{i:04d}.png' for i in range(layout.frames)]
    if sorted(p.name for p in frame_directory.glob('*.png')) != expected_names:
        raise ValueError('HQ image sequence must contain exactly the declared contiguous frames')
    command = ['ffmpeg', '-v', 'error', '-nostdin', '-n', '-framerate', str(layout.effective.fps_fraction),
        '-i', str(sequence/('frames/%04d.png' if lossless else 'display/%04d.png')),
        '-i', str(audio), '-map', '0:v:0', '-map', '1:a:0']
    # Let both finite inputs reach EOF. On older FFmpeg, -frames:v can stop
    # muxing before the last PCM packet has been written, even at equal lengths.
    command += (['-c:v', 'ffv1', '-level', '3', '-pix_fmt', 'gbrp16le', '-c:a', 'pcm_f32le'] if lossless else
                ['-c:v', 'libx264', '-crf', '16', '-preset', 'veryfast', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart'])
    command += ['-threads', '2', str(sequence/filename)]
    subprocess.run(command, check=True, capture_output=True)
    record = {'file': filename, 'command': command, 'physical_dimensions': [layout.width, layout.height],
        'lossless_codec_requested': lossless, 'canonical_pixel_recovery_verified': False,
        'audio_recovery_verified': False, 'authoritative_pixels': 'frames/*.png',
        'warning': ('HQ RGB16/float PCM archive; exactness requires independent readback.' if lossless else
                    'Lossy HQ grayscale/YUV420/AAC preview; pixels are not authoritative soundtrack input.')}
    write_json(sequence/('lossless_container.json' if lossless else 'preview_container.json'), record)
    return record


def export_hq_gray_time(source, out, *, drop_first=1, drop_last=0, vocoder=None, mux=True):
    """Export a retained native frame interval and freshly decode its audio."""
    source, out = inside(source), inside(out)
    if out.exists():
        raise FileExistsError(out)
    if type(drop_first) is not int or drop_first < 0:
        raise ValueError('drop_first must be an explicit nonnegative integer')
    if type(drop_last) is not int or drop_last < 0:
        raise ValueError('drop_last must be an explicit nonnegative integer')
    manifest_path = source/'manifest.json'
    original = json.loads(manifest_path.read_text())
    if original.get('native_to_canonical_downsample') != 2:
        raise ValueError('Require the declared native area2 gray-time generation source')
    native_path = source/'terminal_native_rgb.npy'
    native = np.load(native_path, mmap_mode='r', allow_pickle=False)
    if native.ndim != 4 or native.shape[-1] != 3 or native.shape[1] != 512:
        raise ValueError('Require completed native RGB FHWC with height512 and at least one retained frame')
    source_stop = len(native)-drop_last
    if drop_first >= source_stop:
        raise ValueError('Trimming must retain at least one native frame')
    if not np.issubdtype(native.dtype, np.floating):
        raise ValueError('Native model RGB must be floating point')
    if tuple(native.shape[:3]) != tuple(original['config'][key] for key in ('frames', 'height', 'width')):
        raise ValueError('Source generation geometry differs from actual native RGB')
    fps = original['config']['fps']
    layout = HQGrayLayout(frames=source_stop-drop_first, width=native.shape[2], fps=fps)
    out.mkdir(parents=True)
    (out/'frames').mkdir(); (out/'display').mkdir()
    records = []
    maximum = 0.
    for index, frame in enumerate(native[drop_first:source_stop]):
        if not np.isfinite(frame).all() or frame.min() < 0 or frame.max() > 1:
            raise ValueError('Native RGB must already lie in [0,1]; export does not clamp')
        gray = frame.astype(np.float64).mean(-1)
        gray16 = np.rint(gray*65535).astype(np.uint16)
        maximum = max(maximum, float(np.max(np.abs(gray16.astype(np.float64)/65535-gray))))
        pixels = np.repeat(gray16[..., None], 3, axis=-1)
        path = out/'frames'/f'{index:04d}.png'
        if not cv2.imwrite(str(path), pixels) or not np.array_equal(read_canonical_pixels(path), pixels):
            raise ArithmeticError('HQ PNG roundtrip changed exported pixels')
        path.chmod(0o444)
        Image.fromarray(np.rint(gray16.astype(np.float64)/257).astype(np.uint8)).save(out/'display'/path.name)
        records.append({'path': str(path.relative_to(out)), 'source_frame_index': index+drop_first, 'sha256': sha_file(path)})
    timeline = {'schema': SCHEMA, 'layout': layout.metadata(), 'audio_reconstruction': POLICY}
    write_json(out/'timeline.json', timeline)
    provenance = {'source_sequence': str(source.relative_to(ROOT)),
        'source_generation_manifest_sha256': sha_file(manifest_path),
        'source_native_rgb': str(native_path.relative_to(ROOT)), 'source_native_rgb_sha256': sha_file(native_path),
        'source_native_shape': list(native.shape), 'source_start_frame': drop_first,
        'source_stop_frame_exclusive': source_stop, 'retained_source_indices': list(range(drop_first, source_stop)),
        'dropped_start_seconds': drop_first/float(fps), 'source_video_seconds': len(native)/float(fps),
        'final_video_seconds': float(layout.effective.duration), 'frame_interpolation': False,
        'pixel_operation': 'Full-resolution native RGB float64 arithmetic gray, ordinary round(gray*65535), repeat R=G=B',
        'spatial_resize_during_export': False, 'maximum_gray_quantization_error': maximum,
        'fresh_audio_from_actual_present_hq_pngs': True, 'previous_waveform_read_or_cropped': False,
        'source_generation_readout': f'{len(native)}-frame native RGB area2 then gray and global FIR for this source experiment',
        'identical_full_readout_as_source_generation_claimed': False,
        'changed_readout_reasons': ['HQ gray quantization precedes decoder area2, unlike old canonical export.',
            'Removing leading frames changes the global FIR reflection boundary and vocoder context.'],
        'no_external_spectrum_overlay_or_terminal_target_projection': True}
    if drop_last:
        provenance['dropped_end_seconds'] = drop_last/float(fps)
        provenance['changed_readout_reasons'].append(
            'Removing trailing frames changes the global FIR reflection boundary and vocoder context.')
    audio = write_hq_audio(out, decode_hq_audio(out, vocoder))
    preview = mux_hq_video(out, layout) if mux else None
    lossless = mux_hq_video(out, layout, lossless=True) if mux else None
    implementation_root = Path(__file__).resolve().parents[1]
    source_files = ['videosthatsound/gray_time_hq.py', 'videosthatsound/gray_time_adapter.py', 'videosthatsound/gray_time_export.py', 'videosthatsound/representation.py', 'videosthatsound/models.py', 'videosthatsound/audio_gain.py', 'videosthatsound/audio_level.py', 'videosthatsound/color_frames.py', 'videosthatsound/vendor_hifigan.py']
    (out/'source_snapshot').mkdir()
    hashes = {}
    for name in source_files:
        data = (implementation_root/name).read_bytes()
        (out/'source_snapshot'/Path(name).name).write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    report = {'method': METHOD, 'layout': layout.metadata(), 'timeline': timeline, 'source_sha256': hashes,
        'prompt': original['config']['prompt'], 'provenance': provenance, 'canonical_pngs': records,
        'audio': audio, 'preview_container': preview, 'lossless_container': lossless,
        'quality_approved': False, 'generation_is_new_in_this_export': False,
        'scope': 'HQ grayscale presentation of selected existing jointly generated native frames, with a newly decoded exact frame-derived soundtrack.'}
    write_json(out/'hq_export.json', report)
    write_json(out/'manifest.json', report)
    return report
