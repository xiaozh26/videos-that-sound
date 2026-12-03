#!/usr/bin/env python3
"""Matched independent train sources for a deliberately naive overlay baseline.

The existing sampler is reused with every coupling step disabled. A read-only
wrapper captures its final audio decode; it does not change a prediction, state,
random draw or returned tensor. Compositing happens later in a separate process.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
REPO = PROJECT
sys.path.insert(0, str(REPO))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(REPO / 'scripts/baselines/configs/train-independent-v1.json'))
    parser.add_argument('--out', default=str(REPO / 'outputs/baselines/train-independent-v1'))
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    out = Path(args.out).resolve()
    cfg = json.loads(config_path.read_text())
    matched = json.loads((REPO / 'configs/train.json').read_text())
    matched['coupling_enabled'] = False
    if cfg != matched:
        raise ValueError('The only sampler configuration difference must be coupling_enabled=false')
    if not out.is_relative_to(REPO / 'outputs') or out.exists():
        raise ValueError('Choose a new output directory under this repository outputs/')
    if args.validate_only:
        print(json.dumps({'valid': True, 'only_config_change': 'coupling_enabled=false',
                          'output': str(out), 'native_frames': 125,
                          'retained_frames': [1, 125], 'retained_audio_columns': [4, 500]}))
        return
    device = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not device or ',' in device or not (device.isdigit() or device.startswith(('GPU-', 'MIG-'))):
        raise RuntimeError('Set CUDA_VISIBLE_DEVICES to one available, authorized GPU index or UUID')
    import numpy as np
    import vts  # Apply the same project cache policy and pinned environment check.
    from videosthatsound import gray_time_wan_native as sampler
    from videosthatsound.joint_helpers import CoupledWan
    vts.doctor(cpu=False)
    sampler.validate_config(cfg)
    native = out / 'native'
    wrapper_bytes = Path(__file__).read_bytes()
    captures = []
    original = CoupledWan.decode_audio

    def capture_final_audio(model, code):
        decoded = original(model, code)
        if captures:
            raise RuntimeError('Expected one final audio decode with coupling disabled')
        spectrum = decoded[0].detach().double().mean(-1).cpu().numpy()
        latent = code.detach().cpu().numpy()
        if spectrum.shape != (256, cfg['audio_width']):
            raise ValueError('Unexpected final independent spectrum geometry')
        if not np.isfinite(spectrum).all() or not np.isfinite(latent).all():
            raise FloatingPointError('Non-finite independent source')
        np.save(native / 'independent_audio_spectrum.npy', spectrum)
        np.save(native / 'independent_audio_latent.npy', latent)
        captures.append({'spectrum_shape': list(spectrum.shape),
                         'audio_latent_shape': list(latent.shape)})
        return decoded

    CoupledWan.decode_audio = capture_final_audio
    try:
        manifest = sampler.run(cfg, native)
    finally:
        CoupledWan.decode_audio = original
    trace = manifest['sampling_trace']
    if len(captures) != 1 or len(trace) != cfg['steps']:
        raise RuntimeError('Incomplete capture or sampler trace')
    if not all(row['coupling_active'] is False and row['consensus'] is None for row in trace):
        raise RuntimeError('Independent baseline unexpectedly used feedback')
    snapshot = native / 'source_snapshot' / Path(__file__).name
    snapshot.write_bytes(wrapper_bytes)
    record = {
        'schema_version': 1,
        'method': 'Independent Wan and Auffusion native denoising; coupling disabled at every step',
        'capture': 'Read-only final decode_audio wrapper; original result returned unchanged',
        'final_capture_count': len(captures),
        'feedback_inactive': True,
        'sampling_steps': len(trace),
        'coupling_enabled': False,
        'config_sha256': sha(native / 'config.json'),
        'wrapper_sha256': sha(snapshot),
        'spectrum_file': 'independent_audio_spectrum.npy',
        'spectrum_sha256': sha(native / 'independent_audio_spectrum.npy'),
        'spectrum_units': 'Normalized image pixels [0,1]; arithmetic RGB channel mean',
        'audio_latent_file': 'independent_audio_latent.npy',
        'audio_latent_sha256': sha(native / 'independent_audio_latent.npy'),
        **captures[0],
        'video_source': 'terminal_native_rgb.npy',
        'video_source_sha256': sha(native / 'terminal_native_rgb.npy'),
        'video_latent_sha256': sha(native / 'final_latent.npy'),
        'initial_video_noise_sha256': sha(native / 'initial_video_noise.npy'),
        'initial_audio_noise_sha256': sha(native / 'initial_audio_noise.npy'),
        'native_frames': [0, cfg['frames']],
        'retained_native_frames': [1, 125],
        'retained_audio_columns': [4, 500],
        'post_generation_compositing_in_this_run': False,
        'native_export_audio_role': 'Diagnostic decode of ordinary video pixels, not the independently generated audio',
        'external_audio_baseline_role': 'A later labeled mux uses the captured independent spectrum decoded by the original vocoder',
        'physical_gpu': os.environ['CUDA_VISIBLE_DEVICES'],
        'publication_approved': False,
    }
    (native / 'independent_capture.json').write_text(json.dumps(record, indent=2) + '\n')
    # Keep the original core label for provenance and explicitly correct its
    # hardcoded joint-method wording for this disabled-coupling ablation.
    manifest['core_sampler_method_label'] = manifest['method']
    manifest['method'] = record['method']
    manifest['independent_baseline_capture'] = record
    manifest['source_sha256']['independent_capture_wrapper'] = record['wrapper_sha256']
    (native / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'independent_sources_ready': str(native), 'capture': record}), flush=True)


if __name__ == '__main__':
    main()
