#!/usr/bin/env python3
"""Verify an external-image anchor and native RGB using only the pinned Wan VAE.

Reopen and independently preprocess the declared image, re-encode it, and decode
the full final video latent. Saved anchor/RGB arrays are comparison inputs read
only after those independent operations. No DiT, T5, audio model or soundtrack is
loaded. This establishes provenance, not perceptual identity or audio quality.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PIL import Image, ImageOps
import torch

from videosthatsound import ROOT
from scripts import verify_wan_native_latent as native_verifier
from scripts.verify_wan_native_latent import (compare_native_rgb, decode_native_rgb,
    file_sha, import_vae_only, inspect_pinned_vae, validate_native_latent)
from scripts.verify_joint_continuation import compare_float32
from scripts.verification_paths import repository_path, selected_cuda_device


def declared_file(root, value):
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise ValueError('Reference provenance paths must be checkout-relative strings')
    path = (root/value).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError('Reference provenance must identify an existing file inside its checkout')
    return path


def load_provenance(sequence, *, root=ROOT):
    """Read standalone paths/geometry; never import or call the sampler loader."""
    root, sequence = Path(root).resolve(), Path(sequence).resolve()
    if not sequence.is_relative_to(root):
        raise ValueError('Reference sequence must stay inside this checkout')
    path = sequence/'reference_provenance.json'
    info = json.loads(path.read_text())
    if (info.get('schema_version') != 1
            or info.get('input_kind') != 'user_supplied_external_conditioning_image'
            or info.get('generated_prefix_claimed') is not False
            or info.get('one_native_video_latent') is not True
            or info.get('reference_used_as_soundtrack') is not False
            or info.get('first_frame_is_conditioning_reconstruction') is not True):
        raise ValueError('Require explicit external-image conditioning provenance without a generated-prefix claim')
    if any(key in info for key in ('prompt', 'config', 'audio', 'audio_prompt', 'source_config')):
        raise ValueError('Standalone reference provenance must not contain prompt or audio inputs')
    count = info.get('generated_rgb_frames')
    if type(count) is not int or count < 5 or (count-1) % 4:
        raise ValueError('Require at least five native RGB frames with4n+1 geometry')
    keys = ('source_image', 'anchor_rgb', 'anchor_latent', 'final_latent')
    paths = {key: declared_file(root, info.get(key)) for key in keys}
    for key in keys[1:]:
        if paths[key] != sequence/(key+'.npy'):
            raise ValueError('Saved reference artifacts must belong to this exact sequence: '+key)
    if paths['source_image'].is_relative_to(sequence):
        raise ValueError('The original external image must be separate from generated outputs')
    paths['terminal_native_rgb'] = sequence/'terminal_native_rgb.npy'
    if not paths['terminal_native_rgb'].is_file():
        raise ValueError('Require the saved complete native RGB sequence')
    for key in (*keys, 'terminal_native_rgb'):
        digest = info.get(key+'_sha256')
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('Missing exact SHA256 for '+key)
    prep = info.get('preprocessing', {})
    box, size = prep.get('crop_box_after_exif'), prep.get('output_size_wh')
    if (not isinstance(box, list) or len(box) != 4 or any(type(v) is not int for v in box)
            or not 0 <= box[0] < box[2] or not 0 <= box[1] < box[3]):
        raise ValueError('Invalid preprocessing crop coordinates')
    if (not isinstance(size, list) or len(size) != 2 or any(type(v) is not int for v in size)
            or size[0] < 64 or size[0] % 64 or size[1] != 512):
        raise ValueError('Reference native geometry must have512 rows and width divisible by64')
    if (prep.get('color_conversion') != 'RGB' or prep.get('resize') != 'Pillow Lanczos'
            or prep.get('normalization') != 'float32 RGB /255'
            or prep.get('exif_orientation_applied') is not True
            or prep.get('generated_or_repainted_reference') is not False):
        raise ValueError('Unsupported or undisclosed reference preprocessing')
    return info, paths, path


def independently_prepare_reference(info, source):
    """An independent ordinary-image implementation; no saved anchor is read."""
    payload = source.read_bytes()
    if hashlib.sha256(payload).hexdigest() != info['source_image_sha256']:
        raise ValueError('Original reference bytes differ from their declared SHA256')
    if len(payload) != info.get('source_bytes'):
        raise ValueError('Original reference byte count differs from its provenance')
    prep = info['preprocessing']; box = prep['crop_box_after_exif']; size = prep['output_size_wh']
    with Image.open(io.BytesIO(payload)) as image:
        if getattr(image, 'n_frames', 1) != 1:
            raise ValueError('Only one still reference image is allowed')
        if list(image.size) != info.get('source_file_size_wh') or image.mode != info.get('source_file_mode'):
            raise ValueError('Original reference image geometry or mode changed')
        image = ImageOps.exif_transpose(image).convert('RGB')
        if box[2] > image.width or box[3] > image.height:
            raise ValueError('Declared crop lies outside the actual oriented reference')
        values = np.asarray(image.crop(tuple(box)).resize(tuple(size), Image.Resampling.LANCZOS), dtype=np.uint8)
    pixels = values[np.newaxis].astype(np.float32)/np.float32(255.)
    actual = hashlib.sha256(np.ascontiguousarray(pixels).tobytes()).hexdigest()
    if actual != info.get('anchor_rgb_float32_sha256'):
        raise ValueError('Independently preprocessed image does not match the declared input-pixel hash')
    scale = [size[0]/(box[2]-box[0]), size[1]/(box[3]-box[1])]
    if prep.get('scale_xy') != scale:
        raise ValueError('Recorded reference resize scales are inconsistent')
    return pixels


def validate_latent_geometry(info, latent):
    shape = validate_native_latent(latent)
    width, height = info['preprocessing']['output_size_wh']
    if shape != (info['generated_rgb_frames'], height, width, 3):
        raise ValueError('Final latent geometry differs from the declared reference-conditioned video')
    return shape


@torch.inference_mode()
def verify(sequence):
    begin = time.perf_counter()
    info, paths, provenance_path = load_provenance(sequence)
    reference_rgb = independently_prepare_reference(info, paths['source_image'])
    latent = np.load(paths['final_latent'], allow_pickle=False)
    shape = validate_latent_geometry(info, latent)
    if file_sha(paths['final_latent']) != info['final_latent_sha256']:
        raise ValueError('Final video latent differs from its recorded SHA256')
    source, checkpoint, model_provenance = inspect_pinned_vae()
    torch.set_num_threads(4); torch.cuda.reset_peak_memory_stats()
    official = import_vae_only(source)
    vae = official.Wan2_2_VAE(vae_pth=str(checkpoint), device=torch.device('cuda:0'))
    anchor_input = torch.from_numpy(reference_rgb).to('cuda:0').float().mul(2).sub(1)
    anchor_input = anchor_input.permute(3, 0, 1, 2).contiguous()
    encoded = vae.encode([anchor_input])[0].float().cpu().numpy()
    del anchor_input
    decoded = decode_native_rgb(vae, latent, 'cuda:0')
    # Only now open saved anchor/RGB arrays. They cannot guide either operation.
    for key in ('anchor_rgb', 'anchor_latent', 'terminal_native_rgb'):
        if file_sha(paths[key]) != info[key+'_sha256']:
            raise ValueError('Comparison artifact differs from its recorded SHA256: '+key)
    saved_anchor_rgb = np.load(paths['anchor_rgb'], allow_pickle=False)
    saved_anchor_latent = np.load(paths['anchor_latent'], allow_pickle=False)
    saved_rgb = np.load(paths['terminal_native_rgb'], mmap_mode='r', allow_pickle=False)
    checks = {
        'saved_anchor_rgb_vs_independent_preprocess': compare_float32(saved_anchor_rgb, reference_rgb),
        'saved_anchor_latent_vs_independent_encode': compare_float32(saved_anchor_latent, encoded),
        'final_first_latent_vs_independent_encode': compare_float32(latent[:, :1], encoded),
        'final_first_latent_vs_saved_anchor': compare_float32(latent[:, :1], saved_anchor_latent),
        'full_terminal_rgb': compare_native_rgb(saved_rgb, decoded),
    }
    summary = {key+'_bitexact': value.get('bitexact', value.get('native_rgb_bitexact')) for key, value in checks.items()}
    summary.update(original_reference_hash_matches=True, preprocessed_reference_hash_matches=True)
    summary.update(passed=all(summary.values()), identity_approved=False, audio_quality_approved=False)
    return {'created_utc': datetime.now(timezone.utc).isoformat(), 'sequence': str(sequence.relative_to(ROOT)),
        'summary': summary, 'checks': checks, 'native_geometry': list(shape),
        'reference_provenance_sha256': file_sha(provenance_path),
        'reference_input': {'path': str(paths['source_image'].relative_to(ROOT)), 'sha256': info['source_image_sha256'],
            'kind': info['input_kind'], 'preprocessing': info['preprocessing']},
        'model_provenance': model_provenance,
        'artifact_sha256': {key: info[key+'_sha256'] for key in paths},
        'conditioning_roundtrip': compare_float32(reference_rgb, decoded[:1]),
        'conditioning_roundtrip_bitexact_required': False,
        'one_complete_temporal_decode': True, 'source_is_external_image': True,
        'saved_anchor_or_rgb_read_before_independent_operations': False,
        'generation_config_or_prompt_read': False, 'audio_files_read': False,
        'dit_t5_or_audio_weights_loaded': False, 'new_media_saved': False,
        'physical_gpu': selected_cuda_device(), 'cuda_device_name': torch.cuda.get_device_name(),
        'torch_version': str(torch.__version__), 'peak_vram_mib': torch.cuda.max_memory_allocated()/2**20,
        'runtime_seconds': time.perf_counter()-begin, 'script_sha256': file_sha(Path(__file__)),
        'native_helper_sha256': file_sha(Path(native_verifier.__file__)),
        'comparison_helper_sha256': file_sha(PROJECT_ROOT/'scripts/verify_joint_continuation.py'),
        'path_helper_sha256': file_sha(PROJECT_ROOT/'scripts/verification_paths.py'),
        'procedure': ['Verify the declared original image hash and independently apply its ordinary crop/resize.',
            'Load the final native latent and only the pinned official Wan VAE.',
            'Independently encode the actual preprocessed source image and decode the full final video latent.',
            'Only then open saved anchor/RGB arrays and compare their exact values.',
            'Keep the lossy conditioning reconstruction error separate from required provenance checks.'],
        'scope': 'Source-image preprocessing, fixed anchor and native VAE output provenance only. This does not certify recognizable identity, motion, audio reconstruction or sound quality.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sequence', type=Path, required=True)
    parser.add_argument('--out', type=Path, help='Fresh checkout-relative JSON path; required for actual VAE verification.')
    parser.add_argument('--validate-only', action='store_true', help='Check declared image/hash/geometry on CPU; no models loaded.')
    args = parser.parse_args()
    sequence = repository_path(args.sequence, must_exist=True)
    if args.validate_only:
        info, paths, _ = load_provenance(sequence)
        pixels = independently_prepare_reference(info, paths['source_image'])
        latent = np.load(paths['final_latent'], allow_pickle=False)
        shape = validate_latent_geometry(info, latent)
        if file_sha(paths['final_latent']) != info['final_latent_sha256']:
            raise ValueError('Final video latent differs from its recorded SHA256')
        print(json.dumps({'valid': True, 'reference_shape': list(pixels.shape), 'native_shape': list(shape),
            'model_loaded': False, 'gpu_used': False, 'full_vae_verification_passed': False}), flush=True)
        return
    if args.out is None:
        parser.error('Actual verification requires --out with a fresh JSON path')
    out = repository_path(args.out)
    if out.exists():
        parser.error('Refusing to overwrite an existing report')
    try:
        selected_cuda_device()
    except ValueError as error:
        parser.error(str(error))
    if not torch.cuda.is_available():
        parser.error('The explicitly selected CUDA GPU must be available')
    report = verify(sequence)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'report': str(out.relative_to(ROOT)), 'summary': report['summary']}), flush=True)
    if not report['summary']['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
