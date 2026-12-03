"""Reconstruct speech from PNG pixels first, then optionally audit provenance.

The synthesis path reads only physical grayscale PNGs, a fixed timeline and
the pinned speech vocoder. References are opened only after fresh synthesis.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import soundfile as sf
from scripts.verification_paths import repository_path
from videosthatsound import ROOT
from videosthatsound.color_frames import read_canonical_pixels
from videosthatsound.speech_gray import SAMPLE_RATE
from videosthatsound.speech_gray_hq import (decode_speech_audio, write_speech_audio,
    write_json, digest, inside)


def difference(reference, actual):
    if reference.shape != actual.shape:
        return {'bitexact': False, 'reference_shape': list(reference.shape),
                'actual_shape': list(actual.shape)}
    error = actual.astype(np.float64)-reference.astype(np.float64)
    return {'bitexact': bool(np.array_equal(reference, actual)),
            'values': int(reference.size), 'max_abs_error': float(np.abs(error).max()),
            'rmse': float(np.sqrt(np.mean(error**2)))}


def verify_after_reconstruction(sequence, out, decoded):
    layout = decoded['layout']
    manifest = json.loads((sequence/'manifest.json').read_text())
    if manifest['layout'] != layout.metadata():
        raise ValueError('Manifest differs from the fixed PNG-only timeline')
    provenance = manifest['provenance']; checks = {}
    for name, key in [('audio_raw.wav', 'raw'), ('audio_float.wav', 'audio')]:
        reference, rate = sf.read(sequence/name, dtype='float32')
        checks[name] = difference(reference, decoded[key])
        checks[name]['sample_rate_correct'] = rate == SAMPLE_RATE
    reference, rate = sf.read(sequence/'audio.wav', dtype='int16')
    recovered, recovered_rate = sf.read(out/'audio.wav', dtype='int16')
    checks['audio_pcm16'] = difference(reference, recovered)
    checks['audio_pcm16']['sample_rate_correct'] = rate == recovered_rate == SAMPLE_RATE

    native_dir = inside(ROOT/provenance['source_sequence'])
    native_path = native_dir/'terminal_native_rgb.npy'
    if digest(native_path) != provenance['source_native_rgb_sha256']:
        raise ValueError('Native RGB source changed after export')
    native = np.load(native_path, mmap_mode='r', allow_pickle=False)
    if (native.shape != (layout.frames+1, layout.height, layout.width, 3)
        or native.dtype != np.float32 or provenance['source_start_frame'] != 1
        or provenance['source_stop_frame_exclusive'] != layout.frames+1
        or provenance['conditioning_frame_included'] is not False):
        raise ValueError('The complete retained frame boundary must match generation')
    exact = []; source_pixels_hash = hashlib.sha256()
    for index in range(layout.frames):
        rgb = np.asarray(native[index+1], dtype=np.float64)
        if not np.isfinite(rgb).all() or rgb.min()<0 or rgb.max()>1:
            raise ValueError('Invalid source RGB values')
        gray = np.rint(rgb.mean(-1)*65535).astype(np.uint16)
        expected = np.repeat(gray[..., None], 3, axis=-1)
        stored = read_canonical_pixels(sequence/'frames'/f'{index:04d}.png')
        exact.append(bool(np.array_equal(expected, stored)))
        source_pixels_hash.update(expected.astype('<u2', copy=False).tobytes())
    checks['native_rgb_to_png'] = {'bitexact': all(exact), 'per_frame_bitexact': exact,
        'source_indices': list(range(1, layout.frames+1)),
        'source_pixels_sha256': source_pixels_hash.hexdigest(),
        'png_pixels_sha256': decoded['source']['ordered_rgb16_pixels_sha256']}

    movie = sequence/'video_exact.mkv'
    process = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', str(movie), '-map', '0:v:0',
        '-f', 'rawvideo', '-pix_fmt', 'rgb48le', '-threads', '1', 'pipe:1'],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    count = layout.height*layout.width*3*2
    exact = []; movie_hash = hashlib.sha256()
    try:
        for index in range(layout.frames):
            data = process.stdout.read(count)
            if len(data) != count: raise ValueError('Lossless movie has too few frames')
            pixels = np.frombuffer(data, dtype='<u2').reshape(layout.height, layout.width, 3)
            exact.append(bool(np.array_equal(pixels, read_canonical_pixels(sequence/'frames'/f'{index:04d}.png'))))
            movie_hash.update(data)
        extra, stderr = process.communicate()
        if extra or process.returncode:
            raise ValueError('Lossless movie has extra frames or decoding failed: '+stderr.decode(errors='replace')[:300])
    except Exception:
        process.kill(); process.communicate(); raise
    checks['ffv1_pixels'] = {'bitexact': all(exact), 'per_frame_bitexact': exact,
        'movie_pixels_sha256': movie_hash.hexdigest(),
        'png_pixels_sha256': decoded['source']['ordered_rgb16_pixels_sha256']}
    pcm = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(movie), '-map', '0:a:0',
        '-f', 'f32le', 'pipe:1'], check=True, capture_output=True).stdout
    checks['ffv1_float_audio'] = difference(decoded['audio'], np.frombuffer(pcm, dtype='<f4'))
    probe = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'frame=best_effort_timestamp_time', '-of', 'json', str(movie)],
        check=True, capture_output=True, text=True).stdout)
    times = np.array([float(row['best_effort_timestamp_time']) for row in probe['frames']])
    error = float(np.max(np.abs(times-np.arange(layout.frames)/25.))) if len(times)==layout.frames else None
    checks['timestamps'] = {'frames': len(times), 'fps': 25., 'max_error_seconds': error,
        'matches': error is not None and error<=.00051}
    packets = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'a:0',
        '-show_entries', 'packet=pts_time,duration_time,size', '-of', 'json', str(movie)],
        check=True, capture_output=True, text=True).stdout)['packets']
    if not packets: raise ValueError('Lossless movie contains no audio packets')
    starts = [float(row['pts_time']) for row in packets]
    lengths = [float(row['duration_time']) for row in packets]
    # Matroska reports millisecond packet durations rounded down. At22.05kHz
    # those ticks cannot represent every sample boundary. Use actual mono
    # float32 PCM packet byte counts for durations, and compare every PTS with
    # its cumulative sample position, allowing only half a container tick.
    sizes = np.array([int(row['size']) for row in packets], dtype=np.int64)
    if np.any(sizes % 4): raise ValueError('Malformed float32 PCM packet size')
    samples = sizes//4
    expected_starts = np.concatenate(([0], np.cumsum(samples[:-1])))/SAMPLE_RATE
    packet_time_error = float(np.max(np.abs(np.asarray(starts)-expected_starts)))
    end = starts[-1]+int(samples[-1])/SAMPLE_RATE
    max_gap = max((abs(starts[i+1]-starts[i]-int(samples[i])/SAMPLE_RATE) for i in range(len(starts)-1)), default=0.)
    checks['audio_packet_timing'] = {'start_seconds': starts[0],
        'end_seconds_from_samples': end, 'max_gap_from_samples_seconds': max_gap,
        'reported_tick_end_seconds': starts[-1]+lengths[-1],
        'packet_samples': int(samples.sum()), 'max_pts_vs_sample_clock_error_seconds': packet_time_error,
        'container_tick_tolerance_seconds': .00051,
        'continuous_matching_interval': int(samples.sum())==layout.audio_samples
        and packet_time_error<=.00051 and abs(end-layout.duration)<=.00051}
    summary = {'canonical_png_all_grayscale': True,
        'native_rgb_to_png_bitexact': checks['native_rgb_to_png']['bitexact'],
        'png_only_raw_audio_bitexact': checks['audio_raw.wav']['bitexact'] and checks['audio_raw.wav']['sample_rate_correct'],
        'png_only_playback_audio_bitexact': checks['audio_float.wav']['bitexact'] and checks['audio_float.wav']['sample_rate_correct'],
        'png_only_pcm16_audio_bitexact': checks['audio_pcm16']['bitexact'] and checks['audio_pcm16']['sample_rate_correct'],
        'ffv1_pixels_bitexact': checks['ffv1_pixels']['bitexact'],
        'ffv1_float_audio_bitexact': checks['ffv1_float_audio']['bitexact'],
        'timestamps_match': checks['timestamps']['matches'],
        'audio_packets_continuous': checks['audio_packet_timing']['continuous_matching_interval']}
    summary['passed'] = all(summary.values())
    report = {'sequence': str(sequence.relative_to(ROOT)), 'summary': summary,
        'layout': layout.metadata(), 'source': decoded['source'], 'runtime': decoded['runtime'],
        'checks': checks, 'script_sha256': digest(Path(__file__)),
        'procedure': 'Synthesize from PNGs and the fixed timeline first; read reference RGB, WAVs and FFV1 only afterward for comparisons.',
        'source_anchor_and_native_latent_proof': 'Run verify_joint_reference.py separately; not inferred from PNG checks.',
        'mp4': 'Lossy viewing copy; PNGs and the verified FFV1 are authoritative.',
        'quality_approved': False}
    write_json(out/'verification.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sequence', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    sequence = repository_path(args.sequence, must_exist=True)
    out = repository_path(args.out)
    if out.exists(): parser.error('Choose a new independent output directory')
    decoded = decode_speech_audio(sequence)
    write_speech_audio(out, decoded)
    proof = verify_after_reconstruction(sequence, out, decoded) if args.verify else None
    print(json.dumps({'audio': str(out/'audio.wav'), 'seconds': decoded['layout'].duration,
        'verification': proof['summary'] if proof else None}), flush=True)
    if proof and not proof['summary']['passed']: raise SystemExit(1)


if __name__ == '__main__':
    main()
