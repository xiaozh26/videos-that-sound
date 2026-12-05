"""Independently verify native-color export pixels, provenance and sound on CPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

import cv2
import numpy as np
import soundfile as sf
import torch

from videosthatsound.gray_time_hq import HQGrayLayout, load_hq_spectrogram
from videosthatsound.gray_time_adapter import readout_numpy
from videosthatsound.models import load_vocoder
from videosthatsound.representation import image_to_logmel
from videosthatsound.audio_gain import _apply_recorded_gain





def label_path(path):
    try:
        return str(Path(path).relative_to(PROJECT))
    except ValueError:
        return str(path)


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def array_sha(values, dtype):
    return hashlib.sha256(np.asarray(values).astype(dtype, copy=False).tobytes()).hexdigest()


def pixels(path):
    value = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if value is None or value.dtype != np.uint16 or value.ndim != 3 or value.shape[-1] != 3:
        raise ValueError('Require actual RGB16 canonical PNGs: '+str(path))
    return np.ascontiguousarray(value[..., ::-1])


def ffmpeg_hash(path, kind):
    arguments = (['-map', '0:v:0', '-pix_fmt', 'rgb48le', '-f', 'rawvideo']
                 if kind == 'video' else ['-map', '0:a:0', '-acodec', 'pcm_f32le', '-f', 'f32le'])
    command = ['ffmpeg', '-v', 'error', '-nostdin', '-threads', '2', '-i', str(path), *arguments, '-']
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    h = hashlib.sha256(); size = 0
    for chunk in iter(lambda: process.stdout.read(4 * 1024 * 1024), b''):
        h.update(chunk); size += len(chunk)
    error = process.stderr.read().decode()
    if process.wait() != 0:
        raise RuntimeError(error)
    return h.hexdigest(), size


def verify(source, baseline, output, destination):
    source, baseline, output, destination = map(lambda p: Path(p).resolve(), (source, baseline, output, destination))
    from scripts.color.export_native_color import output_path
    output_path(destination.parent)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    scene = output.name
    result = {'scene': scene, 'verified': False, 'checks': {}, 'device': 'cpu',
              'quality_approved': False, 'new_diffusion_generation_claimed': False,
              'role': 'Independent reproduction checks; not a perceptual quality approval'}
    checks = result['checks']

    def check(name, condition, detail=None):
        checks[name] = {'passed': bool(condition), 'detail': detail}
        if not condition:
            raise AssertionError(name)

    try:
        original = load(baseline/'manifest.json')
        native_manifest = load(source/'manifest.json')
        timeline = load(output/'timeline.json')
        baseline_timeline = load(baseline/'timeline.json')
        declaration = timeline['reconstructed_grayscale_layout']
        layout = HQGrayLayout.from_metadata(declaration)
        check('same_grayscale_readout_geometry_and_fir', declaration == baseline_timeline['layout'])
        policy = timeline['audio_reconstruction']
        check('same_explicit_audio_level_policy', {k:v for k,v in policy.items() if k != 'method'}
              == {k:v for k,v in baseline_timeline['audio_reconstruction'].items() if k != 'method'})
        check('color_schema_is_explicit', timeline['schema'] == 'native_color_exact_rgb_mean_area2_time_v1')
        check('original_native_source_unchanged', sha(source/'manifest.json') == original['provenance']['source_generation_manifest_sha256']
              and sha(source/'terminal_native_rgb.npy') == original['provenance']['source_native_rgb_sha256'])
        native = np.load(source/'terminal_native_rgb.npy', mmap_mode='r', allow_pickle=False)
        indices = original['provenance']['retained_source_indices']
        check('original_trim_and_duration', len(indices) == layout.frames and indices == list(range(indices[0], indices[-1]+1))
              and tuple(native.shape) == tuple(original['provenance']['source_native_shape'])
              and layout.metadata() == baseline_timeline['layout'])
        paths = sorted((output/'frames').glob('*.png'))
        check('all_declared_frames_present_in_order', [p.name for p in paths] == [f'{i:04d}.png' for i in range(layout.frames)])
        sums = np.empty((layout.frames,256,layout.width//2), dtype=np.uint32)
        color_digest = hashlib.sha256(); gray_digest = hashlib.sha256()
        png_hashes = []
        maximum_quantization_distance = 0.0
        minimum_exchange_cost = float('inf')
        chromatic_pixels = 0
        for number, path in enumerate(paths):
            rgb = pixels(path)
            base = pixels(baseline/'frames'/path.name)
            if rgb.shape != (layout.height,layout.width,3) or not np.array_equal(base[...,0],base[...,1]) or not np.array_equal(base[...,0],base[...,2]):
                raise AssertionError('Physical geometry or baseline gray channels differ')
            if sha(baseline/'frames'/path.name) != original['canonical_pngs'][number]['sha256']:
                raise AssertionError('Original canonical PNG changed')
            total = rgb.sum(-1, dtype=np.uint32)
            if not np.array_equal(total, base[...,0].astype(np.uint32)*3):
                raise AssertionError('Actual color pixels do not preserve every baseline gray pixel')
            gray = total//3
            raw_native = native[indices[number]].astype(np.float64)
            if not np.array_equal(np.rint(raw_native.mean(-1)*65535).astype(np.uint16), base[...,0]):
                raise AssertionError('Baseline grayscale does not match the recorded native frame')
            errors = rgb.astype(np.float64) - raw_native*65535
            maximum_quantization_distance = max(maximum_quantization_distance, float(np.abs(errors).max()))
            # For a separable convex integer L2 problem, no improving one-unit
            # exchange implies the bounded integer RGB vector is optimal.
            for receiving in range(3):
                for donating in range(3):
                    if receiving == donating: continue
                    valid = (rgb[...,receiving] < 65535) & (rgb[...,donating] > 0)
                    cost = 2*(errors[...,receiving]-errors[...,donating])+2
                    if np.any(valid):
                        minimum_exchange_cost = min(minimum_exchange_cost, float(cost[valid].min()))
            sums[number] = gray.reshape(256,2,layout.width//2,2).sum(axis=(1,3), dtype=np.uint32)
            color_digest.update(rgb.astype('<u2',copy=False).tobytes())
            gray_digest.update(gray.astype('<u2').tobytes())
            png_hashes.append(sha(path))
            chromatic_pixels += int(np.count_nonzero(np.ptp(rgb.astype(np.int32),axis=-1)))
        check('every_actual_rgb16_sum_is_three_times_original_gray16', True)
        check('all_original_gray_frames_match_their_native_source_indices', True)
        check('color_is_nearest_bounded_integer_native_rgb', minimum_exchange_cost >= -1e-8,
              {'minimum_allowed_exchange_l2_cost': minimum_exchange_cost,
               'maximum_rgb_distance_in_uint16_levels': maximum_quantization_distance})
        check('actual_pixels_contain_color', chromatic_pixels > 0,
              {'chromatic_pixel_fraction': chromatic_pixels/(layout.frames*layout.height*layout.width)})
        effective = sums.astype(np.float64)/(4*65535)
        spectrum = readout_numpy(effective,layout.effective)
        # This independent synthesis uses only the actual new PNGs, their timeline
        # and the pretrained vocoder. No saved audio is loaded until it finishes.
        mel = image_to_logmel(torch.from_numpy(spectrum))
        torch.set_num_threads(4)
        vocoder = load_vocoder('cpu')
        with torch.inference_mode():
            raw = vocoder(mel[None]).flatten().float().numpy()
        audio, gain = _apply_recorded_gain(raw,policy)
        check('fresh_decode_finite_complete_length', raw.shape == audio.shape == (layout.effective.target_cols*160,)
              and np.isfinite(raw).all() and np.isfinite(audio).all())
        baseline_area = np.stack([pixels(baseline/'frames'/p.name)[...,0].reshape(256,2,layout.width//2,2).sum((1,3),dtype=np.uint32) for p in paths])
        baseline_spectrum = readout_numpy(baseline_area.astype(np.float64)/(4*65535), layout.effective)
        baseline_mel = image_to_logmel(torch.from_numpy(baseline_spectrum))
        check('spectrum_bit_identical_to_original_gray_frame_readout', np.array_equal(spectrum,baseline_spectrum))
        check('logmel_bit_identical_to_original_gray_frame_readout', np.array_equal(mel.numpy(),baseline_mel.numpy()))
        stored_raw, rate = sf.read(output/'audio_raw.wav',dtype='float32')
        stored_audio, rate2 = sf.read(output/'audio_float.wav',dtype='float32')
        check('fresh_png_decode_equals_saved_raw_audio_bit_for_bit', rate == 16000 and np.array_equal(raw,stored_raw))
        check('fresh_png_decode_equals_saved_playback_audio_bit_for_bit', rate2 == 16000 and np.array_equal(audio,stored_audio))
        original_raw, original_rate = sf.read(baseline/'audio_raw.wav',dtype='float32')
        original_audio, original_rate2 = sf.read(baseline/'audio_float.wav',dtype='float32')
        check('color_audio_unchanged_from_original_gray_demo', original_rate == original_rate2 == 16000
              and np.array_equal(raw,original_raw) and np.array_equal(audio,original_audio))
        lossless = output/'video_exact.mkv'
        rgb_hash,rgb_bytes = ffmpeg_hash(lossless,'video')
        wave_hash,wave_bytes = ffmpeg_hash(lossless,'audio')
        check('ffv1_readback_exact_actual_rgb16_pngs', rgb_hash == color_digest.hexdigest()
              and rgb_bytes == layout.frames*layout.height*layout.width*3*2)
        check('lossless_pcm_readback_exact_fresh_frame_audio', wave_hash == array_sha(audio,'<f4')
              and wave_bytes == len(audio)*4)
        mp4 = json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(output/'video.mp4')]))
        check('viewing_mp4_present_with_correct_duration', abs(float(mp4['format']['duration'])-float(layout.effective.duration))<0.01
              and {s['codec_type'] for s in mp4['streams']} == {'video','audio'})
        exported = load(output/'manifest.json')
        check('prompt_matches_original_generation', exported['prompt'] == original['prompt'] == native_manifest['config']['prompt'])
        check('source_config_indices_and_timeline_match', exported['source_config'] == native_manifest['config']
              and exported['source_indices'] == indices and exported['layout'] == timeline)
        check('recorded_source_hashes_match', exported['source_native_rgb_sha256'] == original['provenance']['source_native_rgb_sha256']
              and exported['source_generation_manifest_sha256'] == sha(source/'manifest.json')
              and exported['baseline_hq_export_sha256'] == sha(baseline/'hq_export.json')
              and exported['baseline_timeline_sha256'] == sha(baseline/'timeline.json'))
        check('canonical_frame_provenance_matches_actual_files',
              len(exported['canonical_pngs']) == len(paths) and all(
                  item['path'] == f'frames/{number:04d}.png' and item['source_frame_index'] == indices[number]
                  and item['sha256'] == png_hashes[number]
                  and item['baseline_gray_png_sha256'] == original['canonical_pngs'][number]['sha256']
                  for number,item in enumerate(exported['canonical_pngs'])))
        check('exporter_source_snapshots_match_declared_hashes', all(
              sha(output/'source_snapshot'/Path(name).name) == digest
              for name,digest in exported['source_sha256'].items()))
        check('not_claimed_as_new_diffusion_generation_or_external_recoloring',
              exported['generation_is_new'] is False and exported['new_training'] is False
              and exported['external_colorizer_used'] is False
              and exported['external_spectrum_overlay'] is False
              and exported['new_spectral_target_projection'] is False
              and exported['native_video_model_output_reused'] is True)
        check('mp4_declared_lossy_viewing_copy', 'Lossy' in exported['preview']['role']
              and exported['preview']['sha256'] == sha(output/'video.mp4'))
        result.update(verified=True, source_native=label_path(source),
            baseline=label_path(baseline), scene_seconds=float(layout.effective.duration),
            retained_source_indices=indices, canonical_png_sha256=png_hashes,
            ordered_rgb16_pixels_sha256=color_digest.hexdigest(), ordered_gray16_pixels_sha256=gray_digest.hexdigest(),
            spectrum_float32_sha256=array_sha(spectrum,'<f4'), logmel_float32_sha256=array_sha(mel.numpy(),'<f4'),
            raw_waveform_float32_sha256=array_sha(raw,'<f4'), playback_waveform_float32_sha256=array_sha(audio,'<f4'),
            independently_recomputed_gain=gain,
            inputs_to_independent_synthesis=['actual new color PNGs','declared fixed grayscale/area2/FIR mapping','pretrained HiFi-GAN'],
            saved_audio_read_only_after_synthesis=True,
            mp4_warning='Lossy viewing copy. Exact recovery applies to canonical RGB16 PNGs and verified FFV1/float PCM archive, not MP4 pixels.',
            verifier_sha256=sha(__file__))
    except Exception as error:
        result['error'] = f'{type(error).__name__}: {error}'
        destination.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        raise
    destination.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'scene':scene,'verified':True,'checks':len(checks),'report':str(destination)}),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True,type=Path)
    parser.add_argument('--baseline',required=True,type=Path)
    parser.add_argument('--sequence',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    verify(args.source,args.baseline,args.sequence,args.out)
