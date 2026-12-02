"""Generate moving grayscale spectrograms using a declared global time readout.

Two frozen experts keep their own native latent coordinates. An explicit ordinary 2x2 area reduction forms the saved grayscale view.
The same canonical grayscale time-resampling operator is used during clean-view coupling and by the final
PNG-only decoder. No terminal spectrum projection or external waveform is used.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone

import numpy as np
import torch

from . import ROOT
from .gray_time_adapter import GrayTimeLayout
from .gray_time_native_view import native_rgb_view, readout_native_rgb, project_native_rgb
from .inference_inputs import install_reference_read_guard
from .models import model_path
from .joint_helpers import (epsilon_with_clean_delta, transport_metrics, bounded_delta,
    clean_from_epsilon, contact, CoupledWan, audio_times_for_flow, ddim_arbitrary_step,
    shifted_flow_schedule, flow_equivalent_alpha, project_audio_rgb)
from .wan_native import flow_clean_from_velocity, flow_velocity_from_clean, flow_euler_step
from .temporal_window import (validate_temporal_window, fuse_window_velocities,
    causal_window_velocities, causal_window_plan)


def validate_config(cfg):
    if cfg['height'] != 512 or cfg['width'] % 64 or (cfg['frames'] - 1) % 4:
        raise ValueError('Require native 512 rows, down2 canonical 256 frequency rows, and native Wan geometry')
    layout = GrayTimeLayout(frames=cfg['frames'], width=cfg['width']//2, height=256, fps=cfg['fps'])
    owned_width = round(cfg['frames'] * 100 / cfg['fps'])
    if cfg['audio_owned_start'] < 0 or cfg['audio_owned_start'] + owned_width > cfg['audio_width']:
        raise ValueError('Video interval exceeds internal audio context')
    if cfg['audio_width'] % 8 or cfg['audio_noise_dtype'] != 'float16':
        raise ValueError('Require native Auffusion audio grid/noise recipe')
    if not 0 < cfg['consensus_audio_weight'] < 1:
        raise ValueError('Both current views must contribute')
    if not 0 <= cfg['coupling_start'] <= cfg['coupling_end'] <= 1:
        raise ValueError('Invalid coupling interval')
    if type(cfg['coupling_enabled']) is not bool or type(cfg['coupling_every']) is not int or cfg['coupling_every'] < 1:
        raise ValueError('Invalid coupling setting')
    if type(cfg.get('diagnostic_video_checkpoints', False)) is not bool:
        raise ValueError('diagnostic_video_checkpoints must be a boolean')
    for name in ('video', 'audio'):
        gain, cap = cfg[name+'_feedback_gain'], cfg[name+'_feedback_max_rms']
        if not math.isfinite(gain) or not 0 < gain <= 1 or not math.isfinite(cap) or cap <= 0:
            raise ValueError('Invalid bounded native feedback')
    if 'video_temporal_window' in cfg:
        validate_temporal_window(cfg['video_temporal_window'], (cfg['frames']-1)//4+1)
    return layout, owned_width


def read_video(rgb, layout):
    # Same arithmetic grayscale used at export, before ordinary PNG rounding.
    return readout_native_rgb(rgb, layout)


def write_clean_forecast_checkpoint(preview, directory, *, step, fps):
    """Silent 8-bit display only, reusing the existing grayscale forecast array.

No model call, random draw, canonical-frame export or audio decoding occurs.
The supplied array is the same CPU array used for the checkpoint contact sheet.
"""
    directory = Path(directory)
    if (preview.ndim != 4 or preview.shape[-1] != 3 or min(preview.shape[:3]) < 1
            or preview.shape[1] % 2 or preview.shape[2] % 2
            or type(step) is not int or step < 1 or not math.isfinite(float(fps)) or float(fps) <= 0):
        raise ValueError('Invalid clean-forecast display geometry, step or frame rate')
    gray = preview[..., 0]
    if not np.isfinite(gray).all():
        raise ValueError('Clean-forecast display pixels must be finite')
    pixels = np.ascontiguousarray(np.rint(np.clip(gray, 0, 1) * 255).astype(np.uint8))
    path = directory/f'step_{step:04d}_intermediate_clean_forecast_silent.mp4'
    metadata = path.with_suffix('.json')
    if path.exists() or metadata.exists():
        raise FileExistsError('Refusing to overwrite a clean-forecast diagnostic')
    label = 'Intermediate clean forecast; silent diagnostic, not final frames or decoded audio'
    command = ['ffmpeg', '-v', 'error', '-nostdin', '-n', '-f', 'rawvideo', '-pixel_format', 'gray',
        '-video_size', f'{pixels.shape[2]}x{pixels.shape[1]}', '-framerate', str(fps), '-i', 'pipe:0',
        '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-threads', '2',
        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-metadata', f'title={label}', str(path)]
    subprocess.run(command, input=pixels.tobytes(), capture_output=True, check=True)
    record = {'kind': 'intermediate_clean_forecast_display', 'label': label,
        'step_one_based': step, 'video': path.name, 'frames': pixels.shape[0],
        'height': pixels.shape[1], 'width': pixels.shape[2], 'fps': float(fps),
        'seconds': pixels.shape[0]/float(fps), 'display_bits': 8,
        'source': 'Already computed grayscale clean-forecast array used for the contact sheet',
        'extra_model_decode': False, 'final_generated_frames': False,
        'has_audio': False, 'soundtrack_decoded': False, 'canonical_reconstruction_source': False,
        'video_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    metadata.write_text(json.dumps(record, indent=2)+'\n')
    return record


def feedback(model, clean_v, clean_a, layout, cfg, owned_width):
    """Jacobi clean-view proposals, followed by separate native codec differences."""
    rgb_v, rgb_a = model.decode_video(clean_v), model.decode_audio(clean_a)
    start = cfg['audio_owned_start']
    owned = rgb_a[:, :, start:start+owned_width]
    old_v = read_video(rgb_v, layout)
    old_a = owned[0].double().mean(-1)
    weight = cfg['consensus_audio_weight']
    target = weight * old_a + (1 - weight) * old_v
    proposed_v, diag = project_native_rgb(rgb_v, target, layout, **cfg['pixel_proposal'])
    proposed_a = rgb_a.double().clone()
    proposed_a[:, :, start:start+owned_width] = project_audio_rgb(owned, target[None])
    deltas = {}
    for name, current, proposed, encoder, clean in (
        ('video', rgb_v, proposed_v, model.encode_video, clean_v),
        ('audio', rgb_a, proposed_a, model.encode_audio, clean_a),
    ):
        before, after = encoder(current), encoder(proposed)
        if before.shape != clean.shape or after.shape != clean.shape:
            raise ValueError('Native codec shape mismatch: ' + name)
        delta, uncapped = bounded_delta((after.float() - before.float()) * cfg[name+'_feedback_gain'],
                                        cfg[name+'_feedback_max_rms'])
        deltas[name] = delta
        diag[name+'_codec_feedback'] = {'uncapped_rms': uncapped,
            'applied_rms': float(delta.square().mean().sqrt()),
            'own_codec_difference': True, 'identity': not bool(torch.count_nonzero(delta))}
    diag.update(pre_consensus_gap_rms=float((old_v-old_a).square().mean().sqrt()),
                target_source='Same-step video and audio clean forecasts; no reference media',
                video_readout='Global grayscale time adapter, same as PNG decoder',
                same_old_views_for_both_proposals=True, native_latents_averaged=False,
                terminal_projection=False)
    return deltas, {'video': old_v, 'audio': old_a, 'target': target}, diag


@torch.no_grad()
def run(cfg, out):
    if not torch.cuda.is_available():
        raise RuntimeError('Generation requires a CUDA GPU; select it with CUDA_VISIBLE_DEVICES')
    layout, owned_width = validate_config(cfg)
    window_config = (validate_temporal_window(cfg['video_temporal_window'], (cfg['frames']-1)//4+1)
                     if 'video_temporal_window' in cfg else None)
    out = Path(out).resolve()
    if out.exists() or not out.is_relative_to(ROOT):
        raise ValueError('Use a new project output')
    out.mkdir(parents=True)
    (out/'source_snapshot').mkdir()
    (out/'checkpoints').mkdir()
    sources = ['videosthatsound/gray_time_wan_native.py', 'videosthatsound/gray_time_adapter.py', 'videosthatsound/gray_time_native_view.py', 'videosthatsound/gray_time_native_export.py', 'videosthatsound/gray_time_export.py', 'videosthatsound/joint_helpers.py', 'videosthatsound/wan_native.py', 'videosthatsound/models.py', 'videosthatsound/representation.py', 'videosthatsound/inference_inputs.py', 'videosthatsound/audio_gain.py', 'videosthatsound/audio_level.py', 'videosthatsound/color_frames.py', 'videosthatsound/vendor_hifigan.py']
    sources.append('videosthatsound/temporal_window.py')
    hashes = {}
    for name in sources:
        data = (ROOT/name).read_bytes()
        (out/'source_snapshot'/Path(name).name).write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    (out/'config.json').write_text(json.dumps(cfg, indent=2)+'\n')
    guard = install_reference_read_guard(ROOT, out)
    torch.set_num_threads(4)
    model = CoupledWan(audio_enabled=True)
    if window_config is None:
        positive, negative = model.video.text_context(cfg['prompt']['image'], cfg.get('image_negative', ''), offload=True)
    else:
        window_contexts = []
        for index, prompt in enumerate(window_config['prompts']):
            positive, phase_negative = model.video.text_context(prompt, cfg.get('image_negative', ''),
                offload=index == len(window_config['prompts'])-1)
            window_contexts.append(positive)
            if index == 0:
                negative = phase_negative
    ae = model.audio.embeddings(cfg['prompt']['audio'], cfg.get('audio_negative', ''))
    model.video.prepare_denoiser()
    torch.cuda.empty_cache()
    sigmas = shifted_flow_schedule(cfg['steps'], cfg.get('shift', 5.), model.device)
    aligned = audio_times_for_flow(sigmas, model.audio_schedule.alphas_cumprod.to(model.device))
    vg = torch.Generator(device='cpu').manual_seed(cfg['seed'])
    ag = torch.Generator(device='cpu').manual_seed(cfg['audio_noise_seed'])
    z = torch.randn((48, (cfg['frames']-1)//4+1, cfg['height']//16, cfg['width']//16), generator=vg).to(model.device)
    a = torch.randn((1, 4, 32, cfg['audio_width']//8), generator=ag, dtype=torch.float16).to(model.device)
    np.save(out/'initial_video_noise.npy', z.cpu().numpy())
    np.save(out/'initial_audio_noise.npy', a.cpu().numpy())
    begin = time.perf_counter()
    trace = []
    torch.cuda.reset_peak_memory_stats(model.device)
    with (out/'sampling_trace.jsonl').open('w') as stream:
        for k in range(cfg['steps']):
            sigma, sigma_next = sigmas[k], sigmas[k+1]
            if window_config is None:
                velocity = model.video.predict_velocity(z, sigma*1000, positive, negative, guidance_scale=cfg['image_guidance'])
            elif window_config.get('mode', 'blend') == 'causal_overlap':
                velocity = causal_window_velocities(z,
                    lambda window, index, known: model.video.predict_velocity(window, sigma*1000,
                        window_contexts[index], negative, guidance_scale=cfg['image_guidance'],
                        known_prefix=known), sigma,
                    latent_frames=window_config['latent_frames'], stride=window_config['stride'])
            else:
                velocity = fuse_window_velocities(z,
                    lambda window, index: model.video.predict_velocity(window, sigma*1000,
                        window_contexts[index], negative, guidance_scale=cfg['image_guidance']),
                    latent_frames=window_config['latent_frames'], stride=window_config['stride'])
            clean_v = flow_clean_from_velocity(z, velocity, sigma)
            ta = aligned[k]
            progress = k/max(cfg['steps']-1, 1)
            active = (cfg['coupling_enabled'] and ta is not None and
                cfg['coupling_start'] <= progress <= cfg['coupling_end'] and
                (k % cfg['coupling_every'] == 0 or k == cfg['steps']-1))
            diagnostic = None
            if ta is not None:
                aa = model.audio_schedule.alphas_cumprod[ta].to(model.device)
                ea = model.audio.predict(a.half(), torch.tensor(ta, device=model.device), ae, cfg['audio_guidance'])
                clean_a = clean_from_epsilon(a, ea, aa)
                if active:
                    deltas, views, diagnostic = feedback(model, clean_v, clean_a, layout, cfg, owned_width)
                    clean_v = clean_v.float() + deltas['video']
                    clean_a = clean_a.float() + deltas['audio']
                    velocity = flow_velocity_from_clean(z.float(), clean_v, sigma)
                    ea = epsilon_with_clean_delta(ea.float(), aa, deltas['audio'])
                    if k % 10 == 0 or k == cfg['steps']-1:
                        realized = read_video(model.decode_video(clean_v), layout)
                        diagnostic['video_transport'] = transport_metrics(views['video'], views['target'], realized)
                        np.savez_compressed(out/'checkpoints'/f'consensus_{k:04d}.npz',
                            current_video=views['video'].cpu().numpy(), current_audio=views['audio'].cpu().numpy(),
                            target=views['target'].cpu().numpy(), realized_video=realized.cpu().numpy())
                future = next((t for t in aligned[k+1:] if t is not None), None)
                next_alpha = (model.audio_schedule.alphas_cumprod[future].to(model.device)
                              if future is not None else torch.ones((), device=model.device))
                a = ddim_arbitrary_step(clean_a, ea, next_alpha).half()
            z = flow_euler_step(z.float(), velocity.float(), sigma, sigma_next)
            if not torch.isfinite(z).all() or not torch.isfinite(a).all():
                raise FloatingPointError('Nonfinite joint state')
            row = {'step': k, 'sigma': float(sigma), 'sigma_next': float(sigma_next),
                'audio_timestep': ta, 'equivalent_flow_alpha': flow_equivalent_alpha(sigma),
                'coupling_active': active, 'consensus': diagnostic,
                'persistent_native_states': 2, 'video_solver_updates': 1,
                'audio_solver_updates': int(ta is not None), 'seconds': time.perf_counter()-begin}
            if window_config is not None:
                row['video_velocity_prediction_windows'] = len(window_config['starts'])
                if window_config.get('mode', 'blend') == 'causal_overlap':
                    row['video_window_mode'] = 'causal_overlap'
            trace.append(row)
            stream.write(json.dumps(row, allow_nan=False)+'\n')
            stream.flush()
            if k == 0 or (k+1) % 10 == 0:
                preview = native_rgb_view(model.decode_video(clean_v), layout).mean(-1, keepdim=True).expand(-1, -1, -1, 3).cpu().numpy()
                contact(out/'checkpoints'/f'step_{k+1:04d}.jpg', preview, 'current grayscale clean forecast')
                if cfg.get('diagnostic_video_checkpoints', False) and (k+1) % 10 == 0:
                    try:
                        checkpoint = write_clean_forecast_checkpoint(preview, out/'checkpoints',
                            step=k+1, fps=layout.fps_fraction)
                        print(json.dumps({'diagnostic_clean_forecast': checkpoint}), flush=True)
                    except (OSError, subprocess.CalledProcessError) as error:
                        # A display-only diagnostic must not discard a costly generation.
                        print(json.dumps({'diagnostic_clean_forecast_failed': k+1,
                            'error': str(error), 'sampling_continues': True}), flush=True)
                print(json.dumps({'step': k, 'coupled': active, 'seconds': time.perf_counter()-begin}), flush=True)
    np.save(out/'final_latent.npy', z.cpu().numpy())
    final = model.decode_video(z).cpu().numpy()
    internal_a = model.decode_audio(a)[0, :, cfg['audio_owned_start']:cfg['audio_owned_start']+owned_width].double().mean(-1)
    final_s = read_video(torch.from_numpy(final).to(model.device), layout)
    final_gap = float((final_s-internal_a).square().mean().sqrt())
    # Provenance of plain grayscale conversion; no spectral projection at export.
    np.save(out/'terminal_native_rgb.npy', final)
    canonical = native_rgb_view(torch.from_numpy(final), layout).numpy()
    contact(out/'contact-sheet.jpg', np.repeat(canonical.mean(-1, keepdims=True), 3, axis=-1),
            'native terminal decode / area down2 and ordinary grayscale')
    peak = torch.cuda.max_memory_allocated(model.device)/2**20
    model.video.pipeline.model.cpu()
    torch.cuda.empty_cache()
    from .gray_time_native_export import export_gray_time_native
    exported = export_gray_time_native(out, final, layout, cfg['prompt'], native_downsample=2)
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(),
        'method': 'Native-resolution Wan and Auffusion coupled through canonical grayscale global time-resampling',
        'config': cfg, 'source_sha256': hashes, 'sampling_trace': trace, 'export': exported,
        'inference_reference_read_audit': guard,
        'models': {'wan': model.video.metadata(), 'auffusion': json.loads((model_path('auffusion')/'manifest.json').read_text())},
        'persistent_native_states': 2, 'same_latent_joint_denoising': False,
        'terminal_native_rgb_saved_for_provenance': True,
        'terminal_pixel_operation': 'Fixed ordinary 2x2 RGB area downsample, arithmetic grayscale and RGB16 rounding only',
        'native_to_canonical_downsample': 2, 'terminal_latent': 'final_latent.npy',
        'native_geometry': [cfg['frames'], cfg['height'], cfg['width'], 3],
        'canonical_geometry': [cfg['frames'], 256, cfg['width']//2, 3],
        'terminal_spectrum_projection': False, 'model_weights_trained': False,
        'audio_state_used_as_soundtrack': False, 'final_audio_source': 'Reopened actual grayscale PNG pixels only',
        'internal_audio_context_columns': cfg['audio_width'],
        'video_owned_audio_columns': [cfg['audio_owned_start'], cfg['audio_owned_start']+owned_width],
        'final_frame_vs_internal_spectrum_rmse': final_gap,
        'original_ITS_time_mapping': False, 'readout_identical_during_generation_and_export': True,
        'frame_interpolation': False, 'quality_approved': False,
        'seconds': time.perf_counter()-begin, 'peak_vram_mib': peak,
        'physical_gpu': os.environ['CUDA_VISIBLE_DEVICES'],
        'limitations': ['Horizontal time axis is antialiased and rescaled; this loses fine column detail.',
            'Temporal FIR and original vocoder use neighboring frame context.',
            'Different native model coordinates use approximate codec feedback, not a proven joint posterior.',
            'Timing/source fidelity does not establish perceptual tiger identity or mouth-event synchronization.',
            'MP4 is a lossy display copy; PNGs are the authoritative grayscale spectrograms.']}
    if window_config is not None:
        manifest['video_temporal_window'] = {
            **window_config,
            'experimental': True,
            'weighting': 'min(j+1, latent_frames-j), normalized by the sum at each global latent time',
            'same_global_latent_for_all_windows': True,
            'independent_noise_or_persistent_state_per_window': False,
            'global_video_solver_updates_per_step': 1,
            't5_phase_contexts_cached_before_sampling': True,
            'negative_prompt_policy': 'The unchanged image_negative or native fallback is shared by all phases',
            'temporal_positions': 'Native local temporal positions per model call, blended at global latent indices',
            'full_video_audio_feedback_unchanged': True,
            'rgb_frame_stitching_or_terminal_spectrum_projection': False,
            'motion_quality_improvement_proven': False,
        }
        manifest['limitations'].append(
            'Temporal-window velocity fusion is experimental; phase continuity and improved motion require visual review.')
        if window_config.get('mode', 'blend') == 'causal_overlap':
            manifest['video_temporal_window'].update(
                weighting='None: each global latent slice is owned by the earliest window that reaches it',
                ownership=causal_window_plan(z.shape[1], window_config['latent_frames'], window_config['stride']),
                known_prefix='Fresh same-step clean forecast from already-owned global latent slices; token time zero',
                prefix_velocity_outputs_discarded=True,
                global_frames_fixed_or_audio_feedback_masked=False,
                temporal_positions='Native local temporal positions per call; only newly owned suffix velocities enter the global update',
                conditioning_status='Experimental teacher-forced native context, not a supported or guaranteed joint posterior')
            manifest['limitations'].append(
                'Multi-frame clean-latent prefix conditioning extends the official TI2V first-frame mechanism; distribution compatibility and motion quality are unproven.')
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'out': str(out), 'seconds': manifest['seconds'], 'final_gap_rms': final_gap}), flush=True)
    return manifest
