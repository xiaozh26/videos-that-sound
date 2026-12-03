"""Coupled Wan + Auffusion sampling with the frame-column readout.

`validate_config`, `read_video` and `feedback` are the original functions with
the layout class and readout swapped. `run` is a copy of
videosthatsound.gray_time_wan_native.run with these changes only:

1. It uses this module's validate_config / read_video / feedback.
2. It snapshots the experiment's source files as well as the originals.
3. It skips the in-run canonical 448-wide export, whose decoder only knows the
   original FIR layout. The HQ export (`python -m ryans_experiment export-hq`)
   decodes the soundtrack instead, exactly like `vts.py generate` does.
4. Manifest wording describes the frame-column readout.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone

import numpy as np
import torch

from videosthatsound import ROOT
from videosthatsound import gray_time_wan_native as base
from videosthatsound.gray_time_native_view import native_rgb_view
from videosthatsound.inference_inputs import install_reference_read_guard
from videosthatsound.models import model_path
from videosthatsound.joint_helpers import (epsilon_with_clean_delta, transport_metrics, clean_from_epsilon,
    contact, CoupledWan, audio_times_for_flow, ddim_arbitrary_step, shifted_flow_schedule, flow_equivalent_alpha)
from videosthatsound.wan_native import flow_clean_from_velocity, flow_velocity_from_clean, flow_euler_step
from videosthatsound.temporal_window import (validate_temporal_window, fuse_window_velocities,
    causal_window_velocities, causal_window_plan)

from ._reuse import with_globals
from .frame_columns import FrameColumnLayout
from .native_view import readout_native_rgb, project_native_rgb

write_clean_forecast_checkpoint = base.write_clean_forecast_checkpoint

validate_config = with_globals(base.validate_config, GrayTimeLayout=FrameColumnLayout)
read_video = with_globals(base.read_video, readout_native_rgb=readout_native_rgb)
feedback = with_globals(base.feedback, read_video=read_video, project_native_rgb=project_native_rgb)

EXPERIMENT_SOURCES = ['ryans_experiment/_reuse.py', 'ryans_experiment/frame_columns.py',
    'ryans_experiment/native_view.py', 'ryans_experiment/sampler.py', 'ryans_experiment/hq.py']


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
    sources = ['videosthatsound/gray_time_wan_native.py', 'videosthatsound/gray_time_adapter.py', 'videosthatsound/gray_time_native_view.py', 'videosthatsound/joint_helpers.py', 'videosthatsound/wan_native.py', 'videosthatsound/models.py', 'videosthatsound/representation.py', 'videosthatsound/inference_inputs.py', 'videosthatsound/temporal_window.py', 'videosthatsound/vendor_hifigan.py']
    sources += EXPERIMENT_SOURCES  # CHANGED: record the experiment's own code
    hashes = {}
    for name in sources:
        data = (ROOT/name).read_bytes()
        (out/'source_snapshot'/name.replace('/', '__')).write_bytes(data)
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
                    diagnostic['video_readout'] = 'Frame row means, linear time interpolation (ryans_experiment)'  # CHANGED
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
                        print(json.dumps({'diagnostic_clean_forecast_failed': k+1,
                            'error': str(error), 'sampling_continues': True}), flush=True)
                print(json.dumps({'step': k, 'coupled': active, 'seconds': time.perf_counter()-begin}), flush=True)
    np.save(out/'final_latent.npy', z.cpu().numpy())
    final = model.decode_video(z).cpu().numpy()
    internal_a = model.decode_audio(a)[0, :, cfg['audio_owned_start']:cfg['audio_owned_start']+owned_width].double().mean(-1)
    final_s = read_video(torch.from_numpy(final).to(model.device), layout)
    final_gap = float((final_s-internal_a).square().mean().sqrt())
    np.save(out/'terminal_native_rgb.npy', final)
    canonical = native_rgb_view(torch.from_numpy(final), layout).numpy()
    contact(out/'contact-sheet.jpg', np.repeat(canonical.mean(-1, keepdims=True), 3, axis=-1),
            'native terminal decode / area down2 and ordinary grayscale')
    peak = torch.cuda.max_memory_allocated(model.device)/2**20
    model.video.pipeline.model.cpu()
    torch.cuda.empty_cache()
    # CHANGED: no in-run canonical export; the HQ export step decodes the audio.
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(),
        'method': 'ryans_experiment: native Wan and Auffusion coupled through per-frame row means with linear time interpolation',
        'config': cfg, 'readout': layout.metadata(), 'source_sha256': hashes, 'sampling_trace': trace,
        'export': None, 'export_note': 'Run `python -m ryans_experiment export-hq` on this directory.',
        'inference_reference_read_audit': guard,
        'models': {'wan': model.video.metadata(), 'auffusion': json.loads((model_path('auffusion')/'manifest.json').read_text())},
        'persistent_native_states': 2, 'same_latent_joint_denoising': False,
        'terminal_native_rgb_saved_for_provenance': True,
        'native_to_canonical_downsample': 2, 'terminal_latent': 'final_latent.npy',
        'native_geometry': [cfg['frames'], cfg['height'], cfg['width'], 3],
        'canonical_geometry': [cfg['frames'], 256, cfg['width']//2, 3],
        'terminal_spectrum_projection': False, 'model_weights_trained': False,
        'audio_state_used_as_soundtrack': False, 'final_audio_source': 'Reopened actual grayscale PNG pixels only',
        'internal_audio_context_columns': cfg['audio_width'],
        'video_owned_audio_columns': [cfg['audio_owned_start'], cfg['audio_owned_start']+owned_width],
        'final_frame_vs_internal_spectrum_rmse': final_gap,
        'readout_identical_during_generation_and_export': True,
        'seconds': time.perf_counter()-begin, 'peak_vram_mib': peak,
        'physical_gpu': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'quality_approved': False,
        'limitations': layout.metadata()['limitations'] + [
            'Experimental readout; coupling parameters were tuned for the original FIR readout, not this one.',
            'Different native model coordinates use approximate codec feedback, not a proven joint posterior.']}
    if window_config is not None:
        manifest['video_temporal_window'] = {**window_config, 'experimental': True,
            'ownership': (causal_window_plan(z.shape[1], window_config['latent_frames'], window_config['stride'])
                          if window_config.get('mode', 'blend') == 'causal_overlap' else None)}
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'out': str(out), 'seconds': manifest['seconds'], 'final_gap_rms': final_gap}), flush=True)
    return manifest
