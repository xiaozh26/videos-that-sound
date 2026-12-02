#!/usr/bin/env python3
"""Independently verify the native VAE lineage of a joint I2V continuation.

Decode A and B with only the pinned original Wan VAE, then compare the saved
253-frame RGB sequence against A[:125] + B[1:129]. Re-encode independently
decoded A[124] and check the saved anchor and B's fixed first latent slice.
Prompt text, audio, saved RGB, and the main generation manifests are not read
before both independent decodes finish. Only a new JSON report is written.

Usage:
  CUDA_VISIBLE_DEVICES=0 python scripts/verify_joint_continuation.py \
      --sequence outputs/example/native \
      --out reports/example-continuation-verification.json
  CUDA_VISIBLE_DEVICES=-1 python scripts/verify_joint_continuation.py --self-test
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

# Always use this checkout, including when launched from a different directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

from videosthatsound import ROOT
from scripts import verify_wan_native_latent as native_verifier
from scripts.verify_wan_native_latent import (
    decode_native_rgb, file_sha, import_vae_only, inspect_pinned_vae,
    validate_native_latent,
)
from scripts.verification_paths import PORTABILITY_NOTE, repository_path, selected_cuda_device

PREFIX_FRAMES = 125
CONTINUATION_FRAMES = 129
TOTAL_FRAMES = 253
EXPECTED_LINEAGE = [
    {'segment': 'A', 'start': 0, 'stop': PREFIX_FRAMES},
    {'segment': 'B', 'start': 1, 'stop': CONTINUATION_FRAMES},
]


def lineage_indices(source_frames, continuation_frames, lineage=EXPECTED_LINEAGE):
    """Pure index validation: the conditioning image is present exactly once."""
    if (type(source_frames) is not int or source_frames < PREFIX_FRAMES
            or type(continuation_frames) is not int
            or continuation_frames != CONTINUATION_FRAMES
            or lineage != EXPECTED_LINEAGE):
        raise ValueError('Require A[:125] and B[1:129], with a 129-frame continuation.')
    result = [('A', index) for index in range(PREFIX_FRAMES)]
    result += [('B', index) for index in range(1, CONTINUATION_FRAMES)]
    if len(result) != TOTAL_FRAMES or len(set(result)) != TOTAL_FRAMES:
        raise AssertionError('Lineage must contain 253 distinct source-frame coordinates.')
    return result


def cpu_self_test():
    """Check boundary ownership, source truncation, and duplicate-anchor rejection."""
    mapping = lineage_indices(253, 129)
    assert len(mapping) == 253
    assert mapping[0] == ('A', 0)
    assert mapping[124] == ('A', 124)
    assert mapping[125] == ('B', 1)
    assert mapping[252] == ('B', 128)
    assert ('B', 0) not in mapping and ('A', 125) not in mapping
    source = np.arange(253, dtype=np.float32).reshape(253, 1, 1, 1)
    continuation = (1000+np.arange(129, dtype=np.float32)).reshape(129, 1, 1, 1)
    combined = np.concatenate([source[:125], continuation[1:129]])
    assert combined.shape == (253, 1, 1, 1)
    assert combined[124, 0, 0, 0] == 124
    assert combined[125, 0, 0, 0] == 1001
    assert combined[-1, 0, 0, 0] == 1128
    rejected = 0
    for args in [(124, 129, EXPECTED_LINEAGE), (125, 128, EXPECTED_LINEAGE),
                 (125, 129, [{'segment': 'A', 'start': 0, 'stop': 125},
                             {'segment': 'B', 'start': 0, 'stop': 129}])]:
        try:
            lineage_indices(*args)
        except ValueError:
            rejected += 1
    assert rejected == 3
    return {'passed': True, 'cpu_only': True, 'model_loaded': False,
            'final_frames': 253, 'boundary': [list(mapping[124]), list(mapping[125])],
            'duplicate_anchor_rejected': True, 'invalid_shapes_rejected': True}


def metadata_root(sequence):
    repository_path(sequence, root=ROOT)
    return ROOT.resolve()


def project_path(root, value):
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise ValueError('Lineage paths must be nonempty paths relative to their checkout root.')
    path = (root/value).resolve()
    if not path.is_relative_to(root) or not path.is_relative_to(ROOT.resolve()):
        raise ValueError('Lineage path escapes its checkout or project.')
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def load_lineage(sequence):
    """Read metadata without prompt text, reference RGB, or audio arrays."""
    path = sequence/'continuation_provenance.json'
    data = json.loads(path.read_text())
    if data.get('schema_version') != 1:
        raise ValueError('Require continuation provenance schema_version=1.')
    if any(key in data for key in ('source_config', 'source_models', 'prompt', 'audio', 'audio_prompt')):
        raise ValueError('Standalone lineage metadata must omit prompt and audio inputs.')
    if data.get('source_frames_used') != 125 or data.get('continuation_rgb_frames') != 129:
        raise ValueError('Unexpected continuation frame counts in provenance.')
    lineage_indices(125, 129, data.get('lineage'))
    root = metadata_root(sequence)
    keys = ['source_manifest', 'source_native_rgb', 'source_terminal_latent',
            'anchor_rgb', 'anchor_latent', 'continuation_latent']
    paths = {key: project_path(root, data[key]) for key in keys}
    for key in ('anchor_rgb', 'anchor_latent', 'continuation_latent'):
        if paths[key] != (sequence/f'{key}.npy').resolve():
            raise ValueError(f'{key} must belong to this exact sequence.')
    if paths['source_native_rgb'].parent != paths['source_manifest'].parent:
        raise ValueError('Source RGB must belong to the declared source manifest directory.')
    if paths['source_terminal_latent'].parent != paths['source_manifest'].parent:
        raise ValueError('Source latent must belong to the declared source manifest directory.')
    if paths['source_manifest'].parent == sequence:
        raise ValueError('A continuation cannot use its own final output as its source.')
    for key in ('source_manifest', 'source_native_rgb', 'anchor_rgb',
                'anchor_latent', 'continuation_latent'):
        digest = data.get(key+'_sha256')
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError(f'Missing or invalid SHA256 for {key}.')
    return data, paths, root, path


def compare_float32(expected, actual):
    if expected.shape != actual.shape or expected.dtype != np.float32 or actual.dtype != np.float32:
        raise ValueError('Compared arrays must have matching shapes and float32 dtype.')
    if not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError('Nonfinite comparison input.')
    difference = actual.astype(np.float64)-expected.astype(np.float64)
    return {'bitexact': bool(np.array_equal(expected, actual)),
            'shape': list(actual.shape), 'max_abs_error': float(np.abs(difference).max()),
            'rmse': float(np.sqrt(np.mean(difference*difference)))}


def compare_rgb_blocks(reference, blocks):
    """Compare full lineage without allocating another complete RGB sequence."""
    expected_shape = (sum(len(block) for block in blocks), *blocks[0].shape[1:])
    if reference.dtype != np.float32 or tuple(reference.shape) != expected_shape:
        raise ValueError('Saved native RGB shape/dtype does not match the declared lineage.')
    per_frame, maximum, squared, count = [], 0., 0., 0
    decoded_digest, reference_digest = hashlib.sha256(), hashlib.sha256()
    index = 0
    for block in blocks:
        for actual in block:
            expected = reference[index]
            if not np.isfinite(expected).all() or expected.min() < 0 or expected.max() > 1:
                raise ValueError('Saved RGB must be finite and normalized to [0,1].')
            comparison = compare_float32(expected, actual)
            per_frame.append(comparison['bitexact'])
            maximum = max(maximum, comparison['max_abs_error'])
            squared += comparison['rmse']**2 * actual.size
            count += actual.size
            decoded_digest.update(memoryview(np.ascontiguousarray(actual)))
            reference_digest.update(memoryview(np.ascontiguousarray(expected)))
            index += 1
    return {'bitexact': all(per_frame), 'shape': list(expected_shape),
            'per_frame_bitexact': per_frame, 'max_abs_error': maximum,
            'rmse': float(np.sqrt(squared/count)),
            'redecoded_pixel_sha256': decoded_digest.hexdigest(),
            'saved_pixel_sha256': reference_digest.hexdigest()}


@torch.inference_mode()
def verify(sequence):
    started = time.perf_counter()
    lineage, paths, path_root, lineage_path = load_lineage(sequence)
    source_file, checkpoint, model_provenance = inspect_pinned_vae()
    source_latent = np.load(paths['source_terminal_latent'], allow_pickle=False)
    continuation_latent = np.load(paths['continuation_latent'], allow_pickle=False)
    source_shape = validate_native_latent(source_latent)
    continuation_shape = validate_native_latent(continuation_latent)
    lineage_indices(source_shape[0], continuation_shape[0])
    if source_shape[1:] != continuation_shape[1:]:
        raise ValueError('A and B must have identical native spatial geometry.')
    if file_sha(paths['continuation_latent']) != lineage['continuation_latent_sha256']:
        raise ValueError('Continuation latent differs from its recorded SHA256.')
    source_latent_hash = file_sha(paths['source_terminal_latent'])
    if (lineage.get('source_terminal_latent_sha256') is not None
            and source_latent_hash != lineage['source_terminal_latent_sha256']):
        raise ValueError('Source latent differs from its recorded SHA256.')
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    official = import_vae_only(source_file)
    vae = official.Wan2_2_VAE(vae_pth=str(checkpoint), device=torch.device('cuda:0'))
    decoded_a = decode_native_rgb(vae, source_latent, 'cuda:0')
    decoded_b = decode_native_rgb(vae, continuation_latent, 'cuda:0')

    # Only independently decoded A pixels condition this encoding. Reference
    # RGB and the saved anchor are still unread at this point.
    actual_anchor = np.ascontiguousarray(decoded_a[124:125])
    anchor_input = torch.from_numpy(actual_anchor).to('cuda:0').float().mul(2).sub(1)
    anchor_input = anchor_input.permute(3, 0, 1, 2).contiguous()
    encoded_anchor = vae.encode([anchor_input])[0].float().cpu().numpy()
    del anchor_input

    # Comparison-only reads begin after the two independent video decodes and
    # independently computed anchor encoding. No soundtracks are read at all.
    hashes = {}
    for key in ('source_manifest', 'source_native_rgb', 'anchor_rgb', 'anchor_latent'):
        hashes[key] = file_sha(paths[key])
        if hashes[key] != lineage[key+'_sha256']:
            raise ValueError(f'Comparison artifact SHA256 mismatch: {key}')
    source_manifest = json.loads(paths['source_manifest'].read_text())
    declared_latent = (paths['source_manifest'].parent/source_manifest['terminal_latent']).resolve()
    if declared_latent != paths['source_terminal_latent']:
        raise ValueError('Source manifest terminal_latent disagrees with standalone lineage.')
    source_rgb = np.load(paths['source_native_rgb'], mmap_mode='r', allow_pickle=False)
    if len(source_rgb) < 125 or source_rgb.shape[1:] != decoded_a.shape[1:]:
        raise ValueError('Source RGB cannot supply the declared 125-frame prefix.')
    saved_anchor_rgb = np.load(paths['anchor_rgb'], allow_pickle=False)
    saved_anchor_latent = np.load(paths['anchor_latent'], allow_pickle=False)
    reference_path = sequence/'terminal_native_rgb.npy'
    reference = np.load(reference_path, mmap_mode='r', allow_pickle=False)
    checks = {
        'source_prefix_decode': compare_rgb_blocks(source_rgb[:125], [decoded_a[:125]]),
        'full_terminal_rgb': compare_rgb_blocks(reference, [decoded_a[:125], decoded_b[1:129]]),
        'saved_anchor_rgb_vs_source_frame124': compare_float32(saved_anchor_rgb, actual_anchor),
        'saved_anchor_latent_vs_independent_encode': compare_float32(saved_anchor_latent, encoded_anchor),
        'continuation_fixed_slice_vs_independent_encode': compare_float32(continuation_latent[:, :1], encoded_anchor),
        'continuation_fixed_slice_vs_saved_anchor': compare_float32(continuation_latent[:, :1], saved_anchor_latent),
    }
    summary = {name+'_bitexact': item['bitexact'] for name, item in checks.items()}
    summary.update(passed=all(summary.values()), quality_approved=False)
    # This image is intentionally absent from the final timeline. Its codec
    # reconstruction error is informative, not a failed lineage requirement.
    discarded_anchor = compare_float32(actual_anchor, decoded_b[:1])
    scales = [value.detach().cpu().float().tolist() for value in vae.scale]
    return {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'sequence': str(sequence.relative_to(ROOT)), 'summary': summary,
        'checks': checks, 'lineage': EXPECTED_LINEAGE,
        'source_decode_frames': len(decoded_a), 'continuation_decode_frames': len(decoded_b),
        'final_native_frames': 253, 'source_prefix_frames_retained': 125,
        'continuation_first_frame_discarded': True,
        'discarded_B0_reconstruction_comparison': discarded_anchor,
        'discarded_B0_bitexact_required': False,
        'model_provenance': model_provenance,
        'standalone_lineage_metadata': str(lineage_path.relative_to(ROOT)),
        'standalone_lineage_sha256': file_sha(lineage_path),
        'lineage_path_root': str(path_root.relative_to(ROOT)) or '.',
        'input_paths': {key: str(path.relative_to(ROOT)) for key, path in paths.items()},
        'input_sha256': {**hashes, 'source_terminal_latent': source_latent_hash,
                        'continuation_latent': file_sha(paths['continuation_latent']),
                        'terminal_native_rgb': file_sha(reference_path)},
        'source_latent_hash_recorded_by_generation': 'source_terminal_latent_sha256' in lineage,
        'normalization': {'mean': scales[0], 'inverse_std': scales[1],
                          'anchor_input': 'float32 RGB * 2 - 1, FHWC to CTHW',
                          'decode_output': 'Original VAE clamp[-1,1], then float32 add(1).div(2)'},
        'procedure': [
            'Read standalone paths/hashes and only the two native latent arrays.',
            'Verify pinned standalone VAE source and full checkpoint SHA256.',
            'Decode the complete source A latent and continuation B latent separately.',
            'Encode independently decoded A[124:125] as a single-frame anchor.',
            'Only then read saved RGB, anchor files and source manifest for comparisons.',
            'Compare the complete saved RGB against A[:125] + B[1:129] without RGB blending.',
        ],
        'two_complete_native_temporal_decodes': True,
        'one_global_video_latent_claimed': False,
        'prompt_or_audio_input_used_for_decode': False,
        'reference_rgb_read_before_decodes': False,
        'dit_t5_or_audio_weights_loaded': False,
        'new_media_saved': False,
        'physical_gpu': selected_cuda_device(),
        'cuda_device_name': torch.cuda.get_device_name(), 'torch_version': str(torch.__version__),
        'peak_vram_mib': torch.cuda.max_memory_allocated()/2**20,
        'runtime_seconds': time.perf_counter()-started,
        'script_sha256': file_sha(Path(__file__)),
        'helper_sha256': file_sha(Path(native_verifier.__file__).resolve()),
        'packaging_note': PORTABILITY_NOTE,
        'scope': 'Native VAE and frame lineage only. PNG-only audio recovery and container checks remain separate. This does not certify natural motion or perceptual audio quality.',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sequence', type=Path, help='Completed native continuation directory.')
    parser.add_argument('--out', type=Path, help='New verification JSON path inside the project.')
    parser.add_argument('--self-test', action='store_true', help='Run small CPU-only index/shape tests; no model loading.')
    args = parser.parse_args()
    if args.self_test:
        if args.sequence is not None or args.out is not None:
            parser.error('--self-test does not accept sequence or output paths.')
        print(json.dumps(cpu_self_test()), flush=True)
        return
    if args.sequence is None or args.out is None:
        parser.error('Provide --sequence and --out, or use --self-test.')
    sequence, out = repository_path(args.sequence, must_exist=True), repository_path(args.out)
    if not sequence.is_relative_to(ROOT.resolve()) or not out.is_relative_to(ROOT.resolve()):
        parser.error('Keep sequence and report inside the project.')
    if out.exists():
        parser.error('Refusing to overwrite an existing report.')
    if not sequence.is_dir() or not (sequence/'terminal_native_rgb.npy').is_file():
        parser.error('Require a completed native continuation sequence.')
    try:
        selected_cuda_device()
    except ValueError as error:
        parser.error(str(error))
    if not torch.cuda.is_available():
        parser.error('A CUDA GPU is required for the independent pinned-VAE verification.')
    report = verify(sequence)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'report': str(out.relative_to(ROOT)), 'summary': report['summary'],
                      'runtime_seconds': report['runtime_seconds']}), flush=True)
    if not report['summary']['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
