"""Independently recover native RGB from a saved 48-channel Wan final latent.

Loads ONLY the pinned official Wan2.2 VAE checkpoint/source, not DiT, T5, or an
audio model. Uses the official 48-channel mean/inverse-standard-deviation scale
and one complete temporal decode. Reference RGB is read only after decoding.
No new images, latents, or audio are written; only a fresh verification JSON.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from videosthatsound import ROOT
from videosthatsound.wan_native import SOURCE, SOURCE_REVISION, WEIGHT_REVISION
from scripts.verification_paths import PORTABILITY_NOTE, repository_path, selected_cuda_device


OFFICIAL_VAE_FILE = 'wan/modules/vae2_2.py'
CHECKPOINT_NAME = 'Wan2.2_VAE.pth'


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(16*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def inspect_pinned_vae():
    """CPU-only source and full checkpoint fingerprint verification."""
    revision = subprocess.check_output(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != SOURCE_REVISION:
        raise ValueError('Unexpected official Wan source revision')
    source = SOURCE / OFFICIAL_VAE_FILE
    committed = subprocess.check_output(['git', '-C', str(SOURCE), 'show', f'{SOURCE_REVISION}:{OFFICIAL_VAE_FILE}'])
    if source.read_bytes() != committed:
        raise ValueError('Official VAE source differs from the pinned committed file')
    model_dir = ROOT / 'models/wan22_ti2v5b'
    provenance = json.loads((model_dir / 'provenance.json').read_text())
    if provenance.get('repo') != 'Wan-AI/Wan2.2-TI2V-5B' or provenance.get('revision') != WEIGHT_REVISION:
        raise ValueError('Unexpected official Wan weight provenance')
    expected = provenance['files'][CHECKPOINT_NAME]
    locked = json.loads((ROOT/'models.lock.json').read_text())
    locked_model = locked['models']['wan22_ti2v5b']
    if (locked_model['revision'] != WEIGHT_REVISION
            or locked['wan_source']['revision'] != SOURCE_REVISION
            or expected != locked_model['files'][CHECKPOINT_NAME]):
        raise ValueError('Wan VAE provenance differs from this checkout model lock')
    checkpoint = model_dir / CHECKPOINT_NAME
    if checkpoint.stat().st_size != expected['bytes']:
        raise ValueError('Wan VAE checkpoint size changed')
    digest = file_sha(checkpoint)
    if digest != expected['sha256']:
        raise ValueError('Wan VAE checkpoint SHA256 changed')
    return source, checkpoint, {
        'source_revision': SOURCE_REVISION, 'weight_revision': WEIGHT_REVISION,
        'official_vae_source': str(source.relative_to(ROOT)),
        'official_vae_source_sha256': hashlib.sha256(committed).hexdigest(),
        'checkpoint': str(checkpoint.relative_to(ROOT)), 'checkpoint_sha256': digest,
        'checkpoint_bytes': expected['bytes'], 'full_checkpoint_sha256_verified': True,
        'checkpoint_load_scope': 'Only Wan2.2_VAE.pth; no DiT/T5/audio weights',
    }


def import_vae_only(source):
    """Import the standalone official VAE file without eager Wan package imports."""
    name = '_verified_official_wan22_vae_only'
    spec = importlib.util.spec_from_file_location(name, source)
    if spec is None or spec.loader is None:
        raise ImportError('Cannot load pinned standalone Wan VAE source')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def validate_native_latent(latent):
    if latent.ndim != 4 or latent.shape[0] != 48 or min(latent.shape[1:]) < 1:
        raise ValueError('Require nonempty native Wan CTHW latent with exactly 48 channels')
    if latent.dtype != np.float32 or not np.isfinite(latent).all():
        raise ValueError('Require finite float32 native terminal flow latent')
    return (4*(latent.shape[1]-1)+1, 16*latent.shape[2], 16*latent.shape[3], 3)


@torch.inference_mode()
def decode_native_rgb(vae, latent, device):
    expected = validate_native_latent(latent)
    if len(vae.scale) != 2 or any(tuple(value.shape) != (48,) for value in vae.scale):
        raise ValueError('Require the original 48-channel mean and inverse-std scale')
    z = torch.from_numpy(latent).to(device)
    # Do not divide by an SD scalar or split the temporal latent into images.
    result = vae.decode([z])
    if not isinstance(result, list) or len(result) != 1:
        raise ValueError('Official VAE did not return one complete video')
    rgb = result[0].permute(1, 2, 3, 0).float().add(1).div(2)
    if tuple(rgb.shape) != expected or not torch.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
        raise ValueError('Decoded native RGB has unexpected geometry or values')
    return rgb.cpu().numpy()


def compare_native_rgb(reference, actual):
    if reference.shape != actual.shape or reference.dtype != np.float32 or not np.isfinite(reference).all():
        raise ValueError('Saved native RGB shape/dtype differs from the decoded video')
    per_frame = []
    squared_error = 0.
    max_error = 0.
    for expected, reconstructed in zip(reference, actual):
        difference = reconstructed.astype(np.float64) - expected.astype(np.float64)
        per_frame.append(bool(np.array_equal(expected, reconstructed)))
        squared_error += float(np.sum(difference*difference))
        max_error = max(max_error, float(np.max(np.abs(difference))))
    return {'native_rgb_bitexact': all(per_frame), 'per_frame_bitexact': per_frame,
            'max_abs_error': max_error, 'rmse': float(np.sqrt(squared_error/reference.size)),
            'shape': list(actual.shape), 'native_frames': len(actual)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sequence', type=Path, nargs='+', default=[])
    parser.add_argument('--out', type=Path,
                        help='Optional new report path for a single sequence; paths are checkout-relative.')
    parser.add_argument('--validate-only', action='store_true',
                        help='Check pinned source/checkpoint hashes on CPU without allocating any model/GPU.')
    args = parser.parse_args()
    sequences = [repository_path(path, must_exist=True) for path in args.sequence]
    explicit_out = repository_path(args.out) if args.out is not None else None
    if explicit_out is not None and (args.validate_only or len(sequences) != 1):
        parser.error('--out requires exactly one --sequence and cannot accompany --validate-only')
    if not args.validate_only and not sequences:
        parser.error('Provide at least one completed sequence')
    if any(not path.is_relative_to(ROOT) for path in sequences):
        parser.error('Keep all sequences inside the project')
    for path in sequences:
        for name in ('manifest.json', 'final_latent.npy', 'terminal_native_rgb.npy'):
            if not (path/name).is_file():
                parser.error('Require complete generation artifacts: ' + str(path/name))
        report_path = explicit_out or path/'independent-verification/native-latent-verification.json'
        if report_path.exists():
            parser.error('Refuse to overwrite an existing latent verification')
    if not args.validate_only:
        try:
            selected_cuda_device()
        except ValueError as error:
            parser.error(str(error))
        if not torch.cuda.is_available():
            parser.error('The explicitly selected CUDA GPU must be available.')
    source, checkpoint, provenance = inspect_pinned_vae()
    if args.validate_only:
        print(json.dumps({'validated': True, 'gpu_used': False, **provenance}), flush=True)
        return
    torch.set_num_threads(4)
    official = import_vae_only(source)
    # Match upstream WanTI2V's VAE construction exactly: default float32 scale,
    # 48 channels, original checkpoint dtype, and the selected CUDA device.
    vae = official.Wan2_2_VAE(vae_pth=str(checkpoint), device=torch.device('cuda:0'))
    scales = [value.detach().cpu().float().numpy() for value in vae.scale]
    failed = False
    for sequence in sequences:
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        latent = np.load(sequence/'final_latent.npy', allow_pickle=False)
        reconstructed = decode_native_rgb(vae, latent, 'cuda:0')
        # The comparison image is deliberately loaded after independent decode.
        reference = np.load(sequence/'terminal_native_rgb.npy', mmap_mode='r', allow_pickle=False)
        comparison = compare_native_rgb(reference, reconstructed)
        report = {
            'sequence': str(sequence.relative_to(ROOT)), **comparison, 'provenance': provenance,
            'inputs': ['final_latent.npy', 'pinned original Wan2.2 VAE checkpoint and 48-channel normalization'],
            'comparison_only_input': 'terminal_native_rgb.npy (loaded after decode)',
            'normalization': {'formula': 'Upstream decode: z / inverse_std + mean; no SD scalar scaling',
                              'mean': scales[0].tolist(), 'inverse_std': scales[1].tolist()},
            'one_complete_temporal_decode': True, 'per_frame_independent_decode': False,
            'output_view': 'Upstream clamp[-1,1], CTHW→FHWC, float32 add(1).div(2)',
            'final_latent_sha256': file_sha(sequence/'final_latent.npy'),
            'saved_native_rgb_sha256': file_sha(sequence/'terminal_native_rgb.npy'),
            'redecoded_float32_pixels_sha256': hashlib.sha256(memoryview(np.ascontiguousarray(reconstructed))).hexdigest(),
            'saved_float32_pixels_sha256': hashlib.sha256(memoryview(np.ascontiguousarray(reference))).hexdigest(),
            'physical_gpu': selected_cuda_device(), 'cuda_device_name': torch.cuda.get_device_name(),
            'torch_version': str(torch.__version__), 'cpu_threads': torch.get_num_threads(),
            'peak_vram_mib': torch.cuda.max_memory_allocated()/2**20,
            'runtime_seconds': time.perf_counter()-started,
            'script_sha256': file_sha(Path(__file__)),
            'packaging_note': PORTABILITY_NOTE,
            'new_media_saved': False, 'quality_approved': False,
            'scope': 'Native latent provenance only. Canonical spatial conversion, PNG-derived audio, and FFV1 require their separate verification.',
        }
        out = explicit_out or sequence/'independent-verification/native-latent-verification.json'
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        print(json.dumps({'sequence': str(sequence), **comparison,
                          'runtime_seconds': report['runtime_seconds']}), flush=True)
        failed |= not comparison['native_rgb_bitexact']
        del latent, reconstructed, reference
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
