"""Speech experiment export and fresh PNG-only waveform reconstruction.

Final images are ordinary16-bit grayscale conversions of native Wan RGB.
The decoder reads only retained PNGs, fixed timeline rules, and the matching
80-mel HiFiGAN. A transcript or the live speech diffusion state is never read.
"""
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import cv2
import numpy as np
from PIL import Image
import soundfile as sf
import torch

from . import ROOT
from .audio_gain import _apply_recorded_gain
from .color_frames import read_canonical_pixels
from .speech_gray import (SCHEMA, SAMPLE_RATE, HOP, SpeechGrayLayout,
    speech_readout_numpy, gray_to_logmel)

METHOD = 'native_gradtts_speech_gray_hq_v1'
POLICY = {'peak_limit': .95, 'level_calibration': None}


def inside(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT.resolve()):
        raise ValueError('Keep speech artifacts inside this checkout')
    return path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    if path.exists(): raise FileExistsError(path)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def vocoder_signature():
    from .gradtts_expert import checkpointinfo
    info = checkpointinfo()
    keys = ('vocoder_sha256', 'vocoder_config_sha256')
    if any(not isinstance(info.get(k), str) or len(info[k]) != 64 for k in keys):
        raise ValueError('Need pinned speech vocoder and configuration hashes')
    return {'model': 'official_gradtts_hifigan_80mel_22050', **{k: info[k] for k in keys}}


def load_speech_spectrum(sequence):
    """Read only actual PNGs, a fixed timeline and the vocoder identity."""
    sequence = inside(sequence)
    timeline_path = sequence/'timeline.json'
    timeline = json.loads(timeline_path.read_text())
    if set(timeline) != {'schema', 'layout', 'audio_reconstruction', 'vocoder'}:
        raise ValueError('Unexpected speech timeline fields')
    if timeline['schema'] != SCHEMA or timeline['audio_reconstruction'] != POLICY:
        raise ValueError('Unexpected speech decoder or gain policy')
    if timeline['vocoder'] != vocoder_signature():
        raise ValueError('Speech vocoder differs from its pinned timeline identity')
    layout = SpeechGrayLayout.from_metadata(timeline['layout'])
    paths = sorted((sequence/'frames').glob('*.png'))
    if [p.name for p in paths] != [f'{i:04d}.png' for i in range(layout.frames)]:
        raise ValueError('Require exactly the declared contiguous physical frames')
    gray = np.empty((layout.frames, layout.height, layout.width), dtype=np.float64)
    pixel_hash = hashlib.sha256(); files = []
    for i, path in enumerate(paths):
        pixels = read_canonical_pixels(path)
        if pixels.shape != (layout.height, layout.width, 3) or pixels.dtype != np.uint16:
            raise ValueError('Speech pixels must be physical RGB16 PNGs')
        if not np.array_equal(pixels[..., 0], pixels[..., 1]) or not np.array_equal(pixels[..., 0], pixels[..., 2]):
            raise ValueError('Speech frames must be physically grayscale, R=G=B')
        pixel_hash.update(pixels.astype('<u2', copy=False).tobytes())
        gray[i] = pixels[..., 0].astype(np.float64)/65535.
        files.append({'path': str(path.relative_to(sequence)), 'sha256': digest(path)})
    spectrum, audit = speech_readout_numpy(gray, layout, return_diagnostics=True)
    mel = gray_to_logmel(torch.from_numpy(spectrum))
    source = {'inputs': ['Retained physical RGB16 grayscale PNGs', 'Fixed speech timeline and gain policy', 'Pinned80-mel speech HiFiGAN'],
        'timeline_sha256': digest(timeline_path), 'frames': files,
        'ordered_rgb16_pixels_sha256': pixel_hash.hexdigest(),
        'spectrum_sha256_float32_le': hashlib.sha256(spectrum.astype('<f4').tobytes()).hexdigest(),
        'logmel_sha256_float32_le': hashlib.sha256(mel.numpy().astype('<f4').tobytes()).hexdigest(),
        'text_reference_image_audio_state_or_wav_read': False}
    return layout, spectrum, mel, source, audit


@torch.inference_mode()
def decode_speech_audio(sequence, vocoder=None):
    torch.set_num_threads(4)
    layout, spectrum, mel, source, audit = load_speech_spectrum(sequence)
    if vocoder is None:
        from .gradtts_expert import load_speech_vocoder
        vocoder = load_speech_vocoder(device='cpu')
    complete = vocoder(mel[None]).flatten().float().cpu().numpy()
    if complete.shape != (layout.target_cols*HOP,) or not np.isfinite(complete).all():
        raise ValueError('Speech vocoder returned invalid values or hop length')
    # The last mel hop extends by200samples for the standard4.96s demo.
    # Trim only this deterministic hop padding, never an imported soundtrack.
    raw = complete[:layout.audio_samples].copy()
    audio, gain = _apply_recorded_gain(raw, POLICY)
    return {'layout': layout, 'spectrum': spectrum, 'mel': mel, 'source': source,
        'readout': audit, 'raw': raw, 'audio': audio, 'gain': gain,
        'runtime': {'python': platform.python_version(), 'torch': torch.__version__,
            'numpy': np.__version__, 'device': 'cpu', 'threads': torch.get_num_threads()}}


def write_speech_audio(out, decoded):
    out = inside(out); out.mkdir(parents=True, exist_ok=True)
    names = ('audio_raw.wav', 'audio_float.wav', 'audio.wav', 'speech_audio_diagnostics.json', 'spectrogram.png')
    if any((out/name).exists() for name in names): raise FileExistsError('Speech audio output already exists')
    sf.write(out/'audio_raw.wav', decoded['raw'], SAMPLE_RATE, subtype='FLOAT')
    sf.write(out/'audio_float.wav', decoded['audio'], SAMPLE_RATE, subtype='FLOAT')
    sf.write(out/'audio.wav', decoded['audio'], SAMPLE_RATE, subtype='PCM_16')
    Image.fromarray(np.rint(decoded['spectrum']*255).astype(np.uint8)).save(out/'spectrogram.png')
    report = {'method': METHOD, 'layout': decoded['layout'].metadata(), 'source': decoded['source'],
        'readout': decoded['readout'], 'gain': decoded['gain'], 'runtime': decoded['runtime'],
        'sample_rate': SAMPLE_RATE, 'samples': len(decoded['raw']), 'vocoder_calls': 1,
        'vocoder_device': 'cpu', 'waveform_resampling': False,
        'speech_text_or_generation_state_used': False, 'quality_approved': False}
    write_json(out/'speech_audio_diagnostics.json', report)
    return report


def mux_speech(sequence, layout, *, lossless=False):
    sequence = inside(sequence)
    name = 'video_exact.mkv' if lossless else 'video.mp4'
    movie = sequence/name
    if movie.exists(): raise FileExistsError(movie)
    audio = sequence/('audio_float.wav' if lossless else 'audio.wav')
    info = sf.info(audio)
    if info.samplerate != SAMPLE_RATE or info.frames != layout.audio_samples or info.channels != 1:
        raise ValueError('Speech waveform does not span the declared video')
    frames = sequence/('frames' if lossless else 'display')
    if sorted(p.name for p in frames.glob('*.png')) != [f'{i:04d}.png' for i in range(layout.frames)]:
        raise ValueError('Unexpected speech video frame list')
    command = ['ffmpeg', '-v', 'error', '-nostdin', '-n', '-framerate', '25',
        '-i', str(frames/'%04d.png'), '-i', str(audio), '-map', '0:v:0', '-map', '1:a:0']
    command += (['-c:v', 'ffv1', '-level', '3', '-pix_fmt', 'gbrp16le', '-c:a', 'pcm_f32le'] if lossless else
        ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '16', '-pix_fmt', 'yuv420p',
         '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart'])
    command += ['-threads', '2', str(movie)]
    subprocess.run(command, check=True, capture_output=True)
    record = {'file': name, 'command': command, 'lossless_codec_requested': lossless,
        'authoritative_pixels': 'frames/*.png', 'exact_pixel_recovery_verified': False,
        'note': 'Independent readback is required; compressed MP4 is only a viewing copy.'}
    write_json(sequence/('lossless_container.json' if lossless else 'preview_container.json'), record)
    return record


def export_speech_hq(source, out, *, vocoder=None, mux=True):
    source, out = inside(source), inside(out)
    if out.exists(): raise FileExistsError(out)
    manifest_path = source/'manifest.json'; manifest = json.loads(manifest_path.read_text())
    cfg = json.loads((source/'config.json').read_text())
    if manifest.get('method') != 'joint_gradtts_reference_v1' or manifest.get('config') != cfg:
        raise ValueError('Require a completed declared native Grad-TTS/reference joint run')
    layout = SpeechGrayLayout.from_config(cfg)
    lineage_path = source/'reference_provenance.json'; lineage = json.loads(lineage_path.read_text())
    native_path = source/'terminal_native_rgb.npy'
    if lineage.get('terminal_native_rgb_sha256') != digest(native_path):
        raise ValueError('Native speech video differs from its saved reference provenance')
    native = np.load(native_path, mmap_mode='r')
    if native.shape != (layout.frames+1, layout.height, layout.width, 3) or native.dtype != np.float32:
        raise ValueError('Unexpected native speech video geometry or dtype')
    out.mkdir(parents=True); (out/'frames').mkdir(); (out/'display').mkdir()
    records = []; maximum_error = 0.
    for i in range(layout.frames):
        image = np.asarray(native[i+1], dtype=np.float64)
        if not np.isfinite(image).all() or image.min()<0 or image.max()>1:
            raise ValueError('Native image must already be normalized; export cannot repair it')
        gray = image.mean(-1); gray16 = np.rint(gray*65535).astype(np.uint16)
        maximum_error = max(maximum_error, float(np.abs(gray16.astype(np.float64)/65535-gray).max()))
        pixels = np.repeat(gray16[..., None], 3, -1); path = out/'frames'/f'{i:04d}.png'
        if not cv2.imwrite(str(path), pixels) or not np.array_equal(read_canonical_pixels(path), pixels):
            raise ArithmeticError('Speech PNG roundtrip changed its physical pixels')
        path.chmod(0o444)
        Image.fromarray(np.rint(gray16.astype(np.float64)/257).astype(np.uint8)).save(out/'display'/path.name)
        records.append({'path': str(path.relative_to(out)), 'source_frame_index': i+1, 'sha256': digest(path)})
    timeline = {'schema': SCHEMA, 'layout': layout.metadata(), 'audio_reconstruction': POLICY, 'vocoder': vocoder_signature()}
    write_json(out/'timeline.json', timeline)
    audio = write_speech_audio(out, decode_speech_audio(out, vocoder=vocoder))
    preview = mux_speech(out, layout) if mux else None
    lossless = mux_speech(out, layout, lossless=True) if mux else None
    provenance = {'source_sequence': str(source.relative_to(ROOT)),
        'source_generation_manifest_sha256': digest(manifest_path),
        'source_native_rgb_sha256': digest(native_path), 'source_start_frame': 1,
        'source_stop_frame_exclusive': len(native), 'source_reference_provenance_sha256': digest(lineage_path),
        'conditioning_frame_included': False, 'frame_interpolation': False,
        'pixel_operation': 'Native RGB float64 arithmetic gray, round(gray*65535), repeat R=G=B',
        'maximum_gray_quantization_error': maximum_error,
        'in_loop_and_export_retained_boundary_match': True,
        'terminal_spectrum_projection_or_overlay': False,
        'previous_waveform_text_or_speech_state_used_for_audio': False}
    hashes = {}; snapshots = out/'source_snapshot'; snapshots.mkdir()
    for name in ('speech_gray.py', 'speech_gray_hq.py', 'gradtts_expert.py', 'gray_time_adapter.py', 'audio_gain.py'):
        path = Path(__file__).parent/name
        data = path.read_bytes(); (snapshots/name).write_bytes(data)
        hashes['videosthatsound/'+name] = hashlib.sha256(data).hexdigest()
    report = {'method': METHOD, 'layout': layout.metadata(), 'timeline': timeline,
        'prompt': cfg.get('prompt'), 'speech_generation_conditioning': cfg.get('speech'),
        'provenance': provenance, 'canonical_pngs': records, 'audio': audio,
        'preview_container': preview, 'lossless_container': lossless,
        'source_sha256': hashes, 'quality_approved': False,
        'scope': 'Native joint speech/video result, ordinary grayscale export, fresh whole-track PNG-only reconstruction.'}
    write_json(out/'manifest.json', report)
    return report
