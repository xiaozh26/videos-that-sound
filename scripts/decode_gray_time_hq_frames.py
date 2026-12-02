"""HQ PNG-only whole-track recovery, optionally followed by independent audit.

The synthesis phase reads only physical frames/ and timeline.json plus original
HiFiGAN weights. --verify then reads reference WAVs, original native RGB and the
HQ lossless container as comparison evidence, never as synthesis inputs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import soundfile as sf

from videosthatsound import ROOT
from videosthatsound.color_frames import read_canonical_pixels
from videosthatsound.gray_time_hq import decode_hq_audio, inside, sha_file, write_hq_audio, write_json
from scripts.verification_paths import PORTABILITY_NOTE, repository_path


def _difference(reference, actual):
    same_shape = reference.shape == actual.shape
    if not same_shape:
        return {'shape_equal': False, 'bitexact': False, 'reference_shape': list(reference.shape),
                'actual_shape': list(actual.shape)}
    difference = actual.astype(np.float64) - reference.astype(np.float64)
    return {'shape_equal': True, 'bitexact': bool(np.array_equal(reference, actual)),
            'samples_or_values': int(reference.size), 'max_abs_error': float(np.abs(difference).max()),
            'rmse': float(np.sqrt(np.mean(difference**2)))}


def verify_after_reconstruction(sequence, out, decoded):
    layout = decoded['layout']
    manifest = json.loads((sequence/'manifest.json').read_text())
    provenance = manifest['provenance']
    if manifest['layout'] != layout.metadata():
        raise ValueError('Export manifest layout differs from the PNG-only timeline')
    checks = {}
    for name, key in [('audio_raw.wav', 'raw'), ('audio_float.wav', 'audio')]:
        original, rate = sf.read(sequence/name, dtype='float32')
        checks[name] = _difference(original, decoded[key])
        checks[name]['sample_rate_16000'] = rate == 16000
    original_pcm, rate = sf.read(sequence/'audio.wav', dtype='int16')
    recovered_pcm, recovered_rate = sf.read(out/'audio.wav', dtype='int16')
    checks['audio_pcm16'] = _difference(original_pcm, recovered_pcm)
    checks['audio_pcm16']['sample_rate_16000'] = rate == recovered_rate == 16000

    native_path = inside(ROOT/provenance['source_native_rgb'])
    if sha_file(native_path) != provenance['source_native_rgb_sha256']:
        raise ValueError('Source native RGB file changed since HQ export')
    native = np.load(native_path, mmap_mode='r', allow_pickle=False)
    start, stop = provenance['source_start_frame'], provenance['source_stop_frame_exclusive']
    if (type(start) is not int or type(stop) is not int or not 0 <= start < stop <= len(native)
        or stop-start != layout.frames or list(native.shape) != provenance['source_native_shape']
        or provenance['retained_source_indices'] != list(range(start, stop))
        or native.shape[1:] != (layout.height, layout.width, 3)):
        raise ValueError('Invalid declared source frame selection or geometry')
    per_frame = []
    expected_digest = hashlib.sha256()
    for i in range(layout.frames):
        frame = native[start+i]
        if not np.isfinite(frame).all() or frame.min() < 0 or frame.max() > 1:
            raise ValueError('Source native RGB has invalid values')
        gray = np.rint(frame.astype(np.float64).mean(-1)*65535).astype(np.uint16)
        expected = np.repeat(gray[..., None], 3, axis=-1)
        stored = read_canonical_pixels(sequence/'frames'/f'{i:04d}.png')
        per_frame.append(bool(np.array_equal(expected, stored)))
        expected_digest.update(expected.astype('<u2', copy=False).tobytes())
    checks['selected_native_rgb_to_hq_gray16'] = {'bitexact': all(per_frame), 'per_frame_bitexact': per_frame,
        'source_indices': list(range(start, stop)), 'expected_ordered_pixels_sha256': expected_digest.hexdigest(),
        'actual_ordered_pixels_sha256': decoded['source']['ordered_rgb16_pixels_sha256']}
    original_proof = native_path.parent/'independent-verification/native-latent-verification.json'
    continuation_proof = native_path.parent/'independent-verification/joint-continuation-verification.json'
    if not original_proof.exists() and continuation_proof.exists():
        original_proof = continuation_proof
    checks['source_wan_latent_proof'] = {'available': original_proof.exists(), 'recomputed_in_this_audit': False}
    if original_proof.exists():
        prior = json.loads(original_proof.read_text())
        checks['source_wan_latent_proof'].update({'path': str(original_proof.relative_to(ROOT)), 'sha256': sha_file(original_proof),
            'native_rgb_bitexact': prior.get('native_rgb_bitexact', prior.get('summary', {}).get('full_terminal_rgb_bitexact')),
            'native_file_hash_matches': prior.get('saved_native_rgb_sha256', prior.get('input_sha256', {}).get('terminal_native_rgb')) == provenance['source_native_rgb_sha256']})

    # Stream complete HQ frames rather than allocating another full RGB movie.
    movie = sequence/'video_exact.mkv'
    process = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', str(movie), '-map', '0:v:0',
        '-f', 'rawvideo', '-pix_fmt', 'rgb48le', '-threads', '1', 'pipe:1'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    frame_bytes = layout.height*layout.width*3*2
    container_digest = hashlib.sha256()
    exact_frames = []
    try:
        for i in range(layout.frames):
            data = process.stdout.read(frame_bytes)
            if len(data) != frame_bytes:
                raise ValueError('FFV1 has fewer complete frames than declared')
            recovered = np.frombuffer(data, dtype='<u2').reshape(layout.height, layout.width, 3)
            original = read_canonical_pixels(sequence/'frames'/f'{i:04d}.png')
            exact_frames.append(bool(np.array_equal(original, recovered)))
            container_digest.update(data)
        extra, stderr = process.communicate()
        if process.returncode or extra:
            raise ValueError('FFV1 decode failed or contained undeclared frames: '+stderr.decode(errors='replace')[:300])
    except Exception:
        process.kill(); process.communicate()
        raise
    checks['ffv1_pixels'] = {'bitexact': all(exact_frames), 'frames': len(exact_frames),
        'per_frame_bitexact': exact_frames, 'recovered_rgb16_sha256': container_digest.hexdigest(),
        'expected_rgb16_sha256': decoded['source']['ordered_rgb16_pixels_sha256']}
    pcm = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(movie), '-map', '0:a:0', '-f', 'f32le', 'pipe:1'], check=True, capture_output=True).stdout
    checks['ffv1_float_audio'] = _difference(decoded['audio'], np.frombuffer(pcm, dtype='<f4'))
    probe = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'frame=best_effort_timestamp_time', '-of', 'json', str(movie)], check=True, capture_output=True, text=True).stdout)
    timestamps = np.array([float(row['best_effort_timestamp_time']) for row in probe['frames']])
    expected_times = np.arange(layout.frames)/float(layout.effective.fps_fraction)
    time_error = float(np.max(np.abs(timestamps-expected_times))) if len(timestamps) == layout.frames else None
    checks['timestamps'] = {'frames': len(timestamps), 'fps': float(layout.fps), 'max_error_seconds': time_error,
        'matches': time_error is not None and time_error <= .00051, 'tolerance_applies_only_to_container_time_ticks': True}
    packets = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'a:0',
        '-show_entries', 'packet=pts_time,duration_time', '-of', 'json', str(movie)], check=True, capture_output=True, text=True).stdout)['packets']
    starts = [float(row['pts_time']) for row in packets]; lengths = [float(row['duration_time']) for row in packets]
    gaps = [starts[i+1]-starts[i]-lengths[i] for i in range(len(starts)-1)]
    checks['audio_packet_timing'] = {'start_seconds': starts[0], 'end_seconds': starts[-1]+lengths[-1],
        'max_gap_seconds': max(map(abs, gaps), default=0.),
        'continuous_matching_interval': abs(starts[0]) <= .00051 and abs(starts[-1]+lengths[-1]-float(layout.effective.duration)) <= .00051 and max(map(abs,gaps),default=0.) <= .00101}
    summary = {'canonical_png_all_grayscale': True,
        'selected_native_rgb_to_hq_gray_bitexact': checks['selected_native_rgb_to_hq_gray16']['bitexact'],
        'png_only_raw_audio_bitexact': checks['audio_raw.wav']['bitexact'] and checks['audio_raw.wav']['sample_rate_16000'],
        'png_only_playback_audio_bitexact': checks['audio_float.wav']['bitexact'] and checks['audio_float.wav']['sample_rate_16000'],
        'png_only_pcm16_audio_bitexact': checks['audio_pcm16']['bitexact'] and checks['audio_pcm16']['sample_rate_16000'],
        'ffv1_pixels_bitexact': checks['ffv1_pixels']['bitexact'], 'ffv1_float_audio_bitexact': checks['ffv1_float_audio']['bitexact'],
        'timestamps_match': checks['timestamps']['matches'], 'audio_packets_continuous': checks['audio_packet_timing']['continuous_matching_interval']}
    summary['passed'] = all(summary.values()); summary['quality_approved'] = False
    report = {'sequence': str(sequence.relative_to(ROOT)), 'summary': summary, 'layout': layout.metadata(),
        'source': decoded['source'], 'runtime': decoded['runtime'], 'checks': checks,
        'temporal_view': {'source_frame_start': start, 'source_frame_stop_exclusive': stop,
            'dropped_start_seconds': start/float(layout.fps), 'final_seconds': float(layout.effective.duration),
            'fresh_waveform_decoded_from_present_frames': True, 'old_waveform_cropped_or_used': False,
            'original_generation_boundary_operator_unchanged_claimed': False},
        'procedure': 'Synthesize first from only actual HQ PNG+timeline. Read native RGB, reference WAV and FFV1 afterward only for comparisons.',
        'script_sha256': sha_file(Path(__file__)), 'packaging_note': PORTABILITY_NOTE,
        'mp4': 'Lossy viewing copy; not authoritative spectrogram pixels.', 'perceptual_quality_approval_claimed': False}
    write_json(out/'verification.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sequence', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    source, out = repository_path(args.sequence, must_exist=True), repository_path(args.out)
    if out.exists():
        parser.error('Choose a new independent output directory')
    decoded = decode_hq_audio(source)
    report = write_hq_audio(out, decoded)
    write_json(out/'decode.json', report)
    proof = verify_after_reconstruction(source, out, decoded) if args.verify else None
    print(json.dumps({'audio': str(out/'audio.wav'), 'seconds': float(decoded['layout'].effective.duration),
        'frames': decoded['layout'].frames, 'verification': proof['summary'] if proof else None}), flush=True)
    if proof and not proof['summary']['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
