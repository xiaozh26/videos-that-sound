"""Joint I2V continuation with an immutable, previously generated RGB prefix.

The final timeline is A[:P] + B[1:], without interpolation or RGB blending.
B starts from the official single-image VAE encoding of actual A[P-1]. One new
audio state and B's video state receive in-loop feedback through the full global
RGB/FIR readout. This extends official I2V conditioning; the joint solver remains
an experimental coupling, not a proven joint posterior.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from . import ROOT
from .gray_time_adapter import _taps
from .gray_time_native_view import native_rgb_view, project_native_rgb
from .gray_time_wan_native import (validate_config as validate_base_config, read_video,
    write_clean_forecast_checkpoint)
from .inference_inputs import install_reference_read_guard
from .joint_helpers import (CoupledWan, audio_times_for_flow, bounded_delta,
    clean_from_epsilon, contact, ddim_arbitrary_step, epsilon_with_clean_delta,
    flow_equivalent_alpha, project_audio_rgb, shifted_flow_schedule, transport_metrics)
from .models import model_path
from .wan_native import (SOURCE_REVISION, WEIGHT_REVISION, flow_clean_from_velocity,
    flow_euler_step, flow_velocity_from_clean)


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(16*1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def validate_config(cfg):
    if 'video_temporal_window' in cfg:
        raise ValueError('Joint continuation uses one native I2V block, not temporal windows')
    layout, owned = validate_base_config(cfg)
    if cfg['coupling_enabled'] is not True:
        raise ValueError('Joint continuation requires enabled in-loop audio/video coupling')
    continuation = cfg.get('continuation')
    if not isinstance(continuation, dict) or set(continuation) != {'prefix_native', 'prefix_frames', 'generated_frames'}:
        raise ValueError('continuation requires exactly prefix_native, prefix_frames and generated_frames')
    prefix, generated = continuation['prefix_frames'], continuation['generated_frames']
    if (type(prefix) is not int or prefix < 1 or (prefix-1) % 4
            or type(generated) is not int or generated < 5 or (generated-1) % 4
            or prefix+generated-1 != cfg['frames']):
        raise ValueError('Prefix and generated counts must be4n+1, with global frames=prefix+generated-1')
    if cfg['audio_width'] != 1024 or cfg['audio_owned_start'] != 0:
        raise ValueError('This continuation experiment requires the full1024-column audio context starting at0')
    value = continuation['prefix_native']
    if not isinstance(value, str) or not value.strip():
        raise ValueError('prefix_native must name an explicit generated native directory')
    source = (ROOT/Path(value)).resolve()
    if not source.is_relative_to(ROOT) or not source.is_dir():
        raise ValueError('Require an existing generated native source inside this release checkout')
    return layout, owned, source


def fixed_interior_columns(layout, prefix_frames):
    """Output centers whose entire declared FIR support lies inside the prefix."""
    if type(prefix_frames) is not int or not 0 <= prefix_frames < layout.frames:
        raise ValueError('Require a nonnegative fixed prefix and a nonempty free suffix')
    half = (len(_taps(layout.down))-1)//2
    dense_stop = prefix_frames*layout.width
    # A sample centered at j*down is wholly fixed only if j*down+half < stop.
    count = max(0, (dense_stop-half+layout.down-1)//layout.down)
    return min(layout.target_cols, count)


def load_generated_prefix(cfg):
    """Read only the explicitly declared source manifest and terminal RGB array."""
    layout, owned, source = validate_config(cfg)
    manifest_path, rgb_path = source/'manifest.json', source/'terminal_native_rgb.npy'
    manifest = json.loads(manifest_path.read_text())
    source_cfg = manifest.get('config', {})
    model = manifest.get('models', {}).get('wan', {})
    if (manifest.get('native_to_canonical_downsample') != 2
            or manifest.get('persistent_native_states') != 2
            or manifest.get('terminal_spectrum_projection') is not False
            or manifest.get('audio_state_used_as_soundtrack') is not False
            or model.get('source_revision') != SOURCE_REVISION
            or model.get('weight_revision') != WEIGHT_REVISION):
        raise ValueError('Require completed joint-native provenance with the pinned Wan model and no terminal overlay')
    if source_cfg.get('coupling_enabled') is not True or not any(
            row.get('coupling_active') is True for row in manifest.get('sampling_trace', [])):
        raise ValueError('Source prefix must have actually used joint audio/video coupling')
    if any(source_cfg.get(k) != cfg[k] for k in ('height', 'width', 'fps')):
        raise ValueError('Source and continuation must have identical native geometry and frame rate')
    latent_name = manifest.get('terminal_latent')
    if not isinstance(latent_name, str) or Path(latent_name).name != latent_name or not (source/latent_name).is_file():
        raise ValueError('Source must declare its independently verifiable original video latent')
    values = np.load(rgb_path, mmap_mode='r', allow_pickle=False)
    expected = (source_cfg.get('frames'), cfg['height'], cfg['width'], 3)
    prefix_count = cfg['continuation']['prefix_frames']
    if values.shape != expected or values.dtype != np.float32 or len(values) < prefix_count:
        raise ValueError('Source must contain enough float32 native RGB frames matching its manifest')
    declaration = manifest.get('export', {}).get('native_view', {})
    array_hash = hashlib.sha256(memoryview(np.ascontiguousarray(values))).hexdigest()
    if declaration.get('native_array_c_order_bytes_sha256') != array_hash:
        raise ValueError('Source terminal RGB does not match its completed native-export declaration')
    prefix = np.array(values[:prefix_count], dtype=np.float32, copy=True)
    if not np.isfinite(prefix).all() or prefix.min() < 0 or prefix.max() > 1:
        raise ValueError('Source prefix pixels must already be finite and normalized')
    info = {'schema_version': 1, 'source_manifest': str(manifest_path.relative_to(ROOT)),
        'source_manifest_sha256': file_sha(manifest_path),
        'source_native_rgb': str(rgb_path.relative_to(ROOT)),
        'source_native_rgb_sha256': file_sha(rgb_path),
        'source_native_array_sha256': array_hash,
        'source_terminal_latent': str((source/latent_name).relative_to(ROOT)),
        'source_frames_available': len(values), 'source_frames_used': prefix_count,
        'continuation_rgb_frames': cfg['continuation']['generated_frames'],
        'lineage': [{'segment': 'A', 'start': 0, 'stop': prefix_count},
                    {'segment': 'B', 'start': 1, 'stop': cfg['continuation']['generated_frames']}],
        'global_rgb_frames': cfg['frames']}
    return prefix, manifest, info


def compose_global(prefix, decoded_b):
    if prefix.ndim != 4 or decoded_b.ndim != 4 or prefix.shape[1:] != decoded_b.shape[1:]:
        raise ValueError('Prefix and continuation must share native FHWC geometry')
    return torch.cat((prefix, decoded_b[1:]), dim=0)


def continuation_feedback(model, clean_v, clean_a, prefix, layout, cfg, owned_width):
    rgb_b, rgb_a = model.decode_video(clean_v), model.decode_audio(clean_a)
    rgb_global = compose_global(prefix, rgb_b)
    fixed = len(prefix)
    old_v = read_video(rgb_global, layout)
    owned_audio = rgb_a[:, :, :owned_width]
    old_a = owned_audio[0].double().mean(-1)
    target = cfg['consensus_audio_weight']*old_a + (1-cfg['consensus_audio_weight'])*old_v
    interior = fixed_interior_columns(layout, fixed)
    target[:, :interior] = old_v[:, :interior]
    proposed_global, diagnostic = project_native_rgb(rgb_global, target, layout,
        fixed_prefix_frames=fixed, **cfg['pixel_proposal'])
    if not torch.equal(proposed_global[:fixed], prefix):
        raise ArithmeticError('Continuation proposal changed original prefix RGB')
    # B0 is a conditioning reconstruction, not part of the final timeline.
    proposed_b = torch.cat((rgb_b[:1], proposed_global[fixed:]), dim=0)
    proposed_a = rgb_a.double().clone()
    proposed_a[:, :, :owned_width] = project_audio_rgb(owned_audio, target[None])
    deltas = {}
    for name, current, proposed, encoder, clean in (
        ('video', rgb_b, proposed_b, model.encode_video, clean_v),
        ('audio', rgb_a, proposed_a, model.encode_audio, clean_a),
    ):
        before, after = encoder(current), encoder(proposed)
        if before.shape != clean.shape or after.shape != clean.shape:
            raise ValueError('Continuation native codec shape mismatch: '+name)
        raw = (after.float()-before.float())*cfg[name+'_feedback_gain']
        if name == 'video':
            raw[:, :1].zero_()
        delta, uncapped = bounded_delta(raw, cfg[name+'_feedback_max_rms'])
        deltas[name] = delta
        diagnostic[name+'_codec_feedback'] = {'uncapped_rms': uncapped,
            'applied_rms': float(delta.square().mean().sqrt()), 'own_codec_difference': True}
    diagnostic.update(fixed_global_rgb_frames=fixed, fixed_audio_target_columns=[0, interior],
        full_global_fir_across_join=True, video_encoder_frames=len(rgb_b),
        conditioning_rgb_in_exported_timeline=False, first_video_latent_feedback_zero=True,
        target_source='Actual immutable prefix pixels in the FIR interior; same-step joint consensus elsewhere',
        pre_consensus_gap_rms=float((old_v-old_a).square().mean().sqrt()),
        terminal_projection=False, native_latents_averaged=False)
    return deltas, {'video': old_v, 'audio': old_a, 'target': target}, diagnostic


def snapshot_sources(out):
    files = ['scripts/continue_joint.py', 'vts.py', 'videosthatsound/joint_continuation.py',
        'videosthatsound/gray_time_wan_native.py', 'videosthatsound/gray_time_adapter.py',
        'videosthatsound/gray_time_native_view.py', 'videosthatsound/gray_time_native_export.py',
        'videosthatsound/gray_time_export.py', 'videosthatsound/joint_helpers.py',
        'videosthatsound/wan_native.py', 'videosthatsound/temporal_window.py',
        'videosthatsound/inference_inputs.py', 'videosthatsound/models.py',
        'videosthatsound/representation.py', 'videosthatsound/audio_gain.py',
        'videosthatsound/audio_level.py', 'videosthatsound/color_frames.py',
        'videosthatsound/vendor_hifigan.py']
    hashes = {}
    for name in files:
        data = (ROOT/name).read_bytes()
        (out/'source_snapshot'/Path(name).name).write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    return hashes


@torch.no_grad()
def run(cfg, out):
    if not torch.cuda.is_available():
        raise RuntimeError('Joint continuation requires CUDA; select a GPU with CUDA_VISIBLE_DEVICES')
    layout, owned_width, source = validate_config(cfg)
    out = Path(out).resolve()
    if out.exists() or not out.is_relative_to(ROOT) or out.is_relative_to(source):
        raise ValueError('Use a new release-local output separate from its generated source')
    out.mkdir(parents=True); (out/'source_snapshot').mkdir(); (out/'checkpoints').mkdir()
    hashes = snapshot_sources(out)
    (out/'config.json').write_text(json.dumps(cfg, indent=2)+'\n')
    guard = install_reference_read_guard(ROOT, out,
        allowed_generated_sources=(source/'manifest.json', source/'terminal_native_rgb.npy'))
    prefix_numpy, source_manifest, provenance = load_generated_prefix(cfg)
    torch.set_num_threads(4)
    model = CoupledWan(audio_enabled=True)
    positive, negative = model.video.text_context(cfg['prompt']['image'], cfg.get('image_negative', ''), offload=True)
    ae = model.audio.embeddings(cfg['prompt']['audio'], cfg.get('audio_negative', ''))
    prefix = torch.from_numpy(prefix_numpy).to(model.device)
    anchor_rgb = prefix[-1:]
    anchor = model.encode_video(anchor_rgb).float()
    if tuple(anchor.shape) != (48, 1, cfg['height']//16, cfg['width']//16):
        raise ValueError('Official standalone image encode returned an unexpected anchor shape')
    np.save(out/'anchor_rgb.npy', anchor_rgb.cpu().numpy())
    np.save(out/'anchor_latent.npy', anchor.cpu().numpy())
    roundtrip = model.decode_video(anchor)
    difference = roundtrip-anchor_rgb
    anchor_audit = {'operation': 'Official VAE encode of actual last source RGB as a standalone one-frame image',
        'source_frame_index': len(prefix)-1, 'roundtrip_rms': float(difference.square().mean().sqrt()),
        'roundtrip_max_abs': float(difference.abs().max()),
        'roundtrip_bitexact_to_source_rgb': bool(torch.equal(roundtrip, anchor_rgb)),
        'decoded_conditioning_frame_exported': False}
    (out/'anchor_roundtrip.json').write_text(json.dumps(anchor_audit, indent=2)+'\n')
    del roundtrip, difference
    model.video.prepare_denoiser()
    torch.cuda.empty_cache()
    sigmas = shifted_flow_schedule(cfg['steps'], cfg.get('shift', 5.), model.device)
    aligned = audio_times_for_flow(sigmas, model.audio_schedule.alphas_cumprod.to(model.device))
    generator = torch.Generator(device='cpu').manual_seed(cfg['seed'])
    audio_generator = torch.Generator(device='cpu').manual_seed(cfg['audio_noise_seed'])
    generated = cfg['continuation']['generated_frames']
    z = torch.randn((48, (generated-1)//4+1, cfg['height']//16, cfg['width']//16), generator=generator).to(model.device)
    a = torch.randn((1, 4, 32, cfg['audio_width']//8), generator=audio_generator, dtype=torch.float16).to(model.device)
    np.save(out/'initial_continuation_noise.npy', z.cpu().numpy())
    np.save(out/'initial_audio_noise.npy', a.cpu().numpy())
    z[:, :1] = anchor
    trace = []; begin = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(model.device)
    with (out/'sampling_trace.jsonl').open('w') as stream:
        for k in range(cfg['steps']):
            sigma, sigma_next = sigmas[k], sigmas[k+1]
            velocity = model.video.predict_velocity(z, sigma*1000, positive, negative,
                guidance_scale=cfg['image_guidance'], known_prefix=anchor).float()
            velocity[:, :1].zero_()
            clean_v = flow_clean_from_velocity(z, velocity, sigma)
            clean_v[:, :1] = anchor
            ta = aligned[k]
            active = (cfg['coupling_enabled'] and ta is not None and
                cfg['coupling_start'] <= k/max(cfg['steps']-1, 1) <= cfg['coupling_end'] and
                (k % cfg['coupling_every'] == 0 or k == cfg['steps']-1))
            diagnostic = None
            if ta is not None:
                alpha = model.audio_schedule.alphas_cumprod[ta].to(model.device)
                epsilon = model.audio.predict(a.half(), torch.tensor(ta, device=model.device), ae, cfg['audio_guidance'])
                clean_a = clean_from_epsilon(a, epsilon, alpha)
                if active:
                    deltas, views, diagnostic = continuation_feedback(model, clean_v, clean_a, prefix, layout, cfg, owned_width)
                    clean_v = clean_v.float()+deltas['video']; clean_v[:, :1] = anchor
                    clean_a = clean_a.float()+deltas['audio']
                    velocity = flow_velocity_from_clean(z.float(), clean_v, sigma)
                    velocity[:, :1].zero_()
                    epsilon = epsilon_with_clean_delta(epsilon.float(), alpha, deltas['audio'])
                    if k % 10 == 0 or k == cfg['steps']-1:
                        realized = read_video(compose_global(prefix, model.decode_video(clean_v)), layout)
                        diagnostic['video_transport'] = transport_metrics(views['video'], views['target'], realized)
                        np.savez_compressed(out/'checkpoints'/f'consensus_{k:04d}.npz',
                            current_video=views['video'].cpu().numpy(), current_audio=views['audio'].cpu().numpy(),
                            target=views['target'].cpu().numpy(), realized_video=realized.cpu().numpy())
                future = next((t for t in aligned[k+1:] if t is not None), None)
                next_alpha = model.audio_schedule.alphas_cumprod[future].to(model.device) if future is not None else torch.ones((), device=model.device)
                a = ddim_arbitrary_step(clean_a, epsilon, next_alpha).half()
            z = flow_euler_step(z.float(), velocity.float(), sigma, sigma_next)
            z[:, :1] = anchor
            if not torch.isfinite(z).all() or not torch.isfinite(a).all():
                raise FloatingPointError('Nonfinite continuation state')
            row = {'step': k, 'sigma': float(sigma), 'sigma_next': float(sigma_next),
                'audio_timestep': ta, 'equivalent_flow_alpha': flow_equivalent_alpha(sigma),
                'coupling_active': active, 'consensus': diagnostic, 'persistent_native_states': 2,
                'video_solver_updates': 1, 'audio_solver_updates': int(ta is not None),
                'conditioning_first_latent_unchanged': bool(torch.equal(z[:, :1], anchor)),
                'seconds': time.perf_counter()-begin}
            trace.append(row); stream.write(json.dumps(row, allow_nan=False)+'\n'); stream.flush()
            if k == 0 or (k+1) % 10 == 0:
                preview_global = compose_global(prefix, model.decode_video(clean_v))
                preview = native_rgb_view(preview_global, layout).mean(-1, keepdim=True).expand(-1, -1, -1, 3).cpu().numpy()
                contact(out/'checkpoints'/f'step_{k+1:04d}.jpg', preview, 'fixed generated prefix + current I2V clean forecast')
                if cfg.get('diagnostic_video_checkpoints', False) and (k+1) % 10 == 0:
                    try:
                        write_clean_forecast_checkpoint(preview, out/'checkpoints', step=k+1, fps=layout.fps_fraction)
                    except (OSError, subprocess.CalledProcessError) as error:
                        print(json.dumps({'diagnostic_clean_forecast_failed': k+1, 'error': str(error)}), flush=True)
                del preview_global, preview
                print(json.dumps({'step': k, 'coupled': active, 'seconds': time.perf_counter()-begin}), flush=True)
    np.save(out/'continuation_latent.npy', z.cpu().numpy())
    decoded_b = model.decode_video(z)
    final = compose_global(prefix, decoded_b).cpu().numpy()
    if not np.array_equal(final[:len(prefix_numpy)], prefix_numpy):
        raise ArithmeticError('Final global RGB changed original generated prefix pixels')
    internal_a = model.decode_audio(a)[0, :, :owned_width].double().mean(-1)
    final_spectrum = read_video(torch.from_numpy(final).to(model.device), layout)
    final_gap = float((final_spectrum-internal_a).square().mean().sqrt())
    np.save(out/'terminal_native_rgb.npy', final)
    for key in ('anchor_rgb', 'anchor_latent', 'continuation_latent'):
        path = out/(key+'.npy')
        provenance[key] = str(path.relative_to(ROOT)); provenance[key+'_sha256'] = file_sha(path)
    (out/'continuation_provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    peak = torch.cuda.max_memory_allocated(model.device)/2**20
    model.video.pipeline.model.cpu(); torch.cuda.empty_cache()
    from .gray_time_native_export import export_gray_time_native
    exported = export_gray_time_native(out, final, layout, cfg['prompt'], native_downsample=2)
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(),
        'method': 'Autoregressive joint generation using official single-image Wan conditioning and one global grayscale audio readout',
        'config': cfg, 'source_sha256': hashes, 'sampling_trace': trace, 'export': exported,
        'inference_reference_read_audit': guard,
        'models': {'wan': model.video.metadata(), 'auffusion': json.loads((model_path('auffusion')/'manifest.json').read_text())},
        'continuation': {**provenance, 'source_models': source_manifest['models'], 'source_config': source_manifest['config'],
            'anchor_roundtrip': anchor_audit},
        'persistent_native_states': 2, 'same_latent_joint_denoising': False,
        'two_independently_decoded_video_segments': True,
        'frame_concatenation': 'A[:prefix_frames] + B[1:generated_frames], with no interpolation, overlap blend or terminal spectral repair',
        'source_prefix_rgb_bitexact': True, 'conditioning_rgb_in_timeline': False,
        'one_global_video_latent_claimed': False, 'native_to_canonical_downsample': 2,
        'native_geometry': [cfg['frames'], cfg['height'], cfg['width'], 3],
        'canonical_geometry': [cfg['frames'], 256, cfg['width']//2, 3],
        'terminal_native_rgb_saved_for_provenance': True, 'terminal_spectrum_projection': False,
        'model_weights_trained': False, 'audio_state_used_as_soundtrack': False,
        'final_audio_source': 'Reopened actual grayscale PNG pixels only',
        'internal_audio_context_columns': cfg['audio_width'], 'video_owned_audio_columns': [0, owned_width],
        'fixed_prefix_audio_target_columns': [0, fixed_interior_columns(layout, len(prefix_numpy))],
        'final_frame_vs_internal_spectrum_rmse': final_gap, 'original_ITS_time_mapping': False,
        'readout_identical_during_generation_and_export': True,
        'seconds': time.perf_counter()-begin, 'peak_vram_mib': peak,
        'limitations': ['This is sequential image-conditioned joint generation, not a single full-video latent.',
            'Official one-image conditioning is reused, but the coupled Euler/audio procedure is experimental.',
            'Conditioning-frame VAE reconstruction is lossy; B0 is excluded from the timeline.',
            'The unchanged global FIR and vocoder use context across the segment join.',
            'Frame/audio provenance does not prove natural motion, identity, audio quality or event synchronization.']}
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'out': str(out), 'seconds': manifest['seconds'], 'final_gap_rms': final_gap}), flush=True)
    return manifest
