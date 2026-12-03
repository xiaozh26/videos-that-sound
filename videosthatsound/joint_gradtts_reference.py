"""Reference-conditioned Wan and native Grad-TTS exchange in-loop corrections.

There is no completed speech track or fixed target mel input. Both noisy states
evolve, and only retained generated grayscale frames supply the final sound.
"""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image
import torch

from . import ROOT
from . import joint_reference as reference
from .gradtts_expert import (GradTTSExpert, DEFAULT_MANIFEST, checkpointinfo,
    times_for_flow, clean_from_score, score_with_clean_delta, ode_step)
from .gray_time_native_view import native_rgb_view
from .gray_time_wan_native import write_clean_forecast_checkpoint
from .joint_helpers import CoupledWan, bounded_delta, contact, shifted_flow_schedule, transport_metrics
from .wan_native import flow_clean_from_velocity, flow_euler_step, flow_velocity_from_clean


def _reference_validation_config(cfg):
    # Reuse only the existing image-validation/preprocessing contract. These
    # legacy fields never instantiate an Auffusion model or speech state.
    temporary = dict(cfg)
    temporary.update(audio_width=1024, audio_owned_start=0, audio_noise_dtype='float16')
    return temporary


def validate_config(cfg):
    if cfg.get('method') != 'joint_gradtts_reference_v1':
        raise ValueError('Use the explicitly labeled joint_gradtts_reference_v1 method')
    for key in ('audio_width', 'audio_owned_start', 'audio_noise_dtype', 'audio_guidance'):
        if key in cfg: raise ValueError('Auffusion setting is not part of native Grad-TTS: '+key)
    if cfg.get('frames') != 125 or cfg.get('height') != 512 or cfg.get('width') != 896 or cfg.get('fps') != 25:
        raise ValueError('This speech pilot uses125 native512x896 frames at25fps, retaining frames1:125')
    for name in ('frames', 'height', 'width', 'fps', 'steps', 'seed', 'audio_noise_seed'):
        if type(cfg.get(name)) is not int: raise ValueError('Require integer '+name)
    if cfg['steps'] < 2: raise ValueError('Require at least two joint diffusion steps')
    reference.validate_config(_reference_validation_config(cfg))
    speech = cfg.get('speech')
    if not isinstance(speech, dict) or set(speech) != {'manifest', 'text', 'speaker_id', 'temperature'}:
        raise ValueError('speech requires exactly manifest, text, speaker_id and temperature; no audio/mel inputs')
    if not isinstance(speech['text'], str) or not speech['text'].strip() or cfg['prompt']['audio'] != speech['text']:
        raise ValueError('Declare the same explicit spoken text in speech.text and prompt.audio')
    if type(speech['speaker_id']) is not int or not 0 <= speech['speaker_id'] < 247:
        raise ValueError('Choose a valid generic pretrained Grad-TTS speaker')
    temperature = speech['temperature']
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Speech temperature must be finite and positive')
    if speech['manifest'] != DEFAULT_MANIFEST:
        raise ValueError('Require the explicitly pinned small official speech manifest')
    from .speech_gray import SpeechGrayLayout
    return SpeechGrayLayout.from_config(cfg)


def load_reference(cfg):
    validate_config(cfg)
    return reference.load_reference(_reference_validation_config(cfg))


def speech_feedback(video, clean_v, clean_a, cfg, layout):
    from .speech_gray import read_speech_video, project_speech_native_rgb, gray_to_logmel, logmel_to_gray
    rgb = video.decode_video(clean_v)
    old_v = read_speech_video(rgb, cfg).double()
    old_a = logmel_to_gray(clean_a[0, :, :layout.target_cols], clamp=True).double()
    if old_v.shape != old_a.shape or old_v.shape != (80, layout.target_cols):
        raise ValueError('Speech/video readout geometry mismatch')
    target = cfg['consensus_audio_weight']*old_a+(1-cfg['consensus_audio_weight'])*old_v
    proposed, diagnostic = project_speech_native_rgb(rgb, target, cfg, **cfg['pixel_proposal'])
    if not torch.equal(proposed[:1], rgb[:1]):
        raise ArithmeticError('Speech pixel proposal altered the excluded conditioning frame')
    before, after = video.encode_video(rgb), video.encode_video(proposed)
    if before.shape != clean_v.shape or after.shape != clean_v.shape:
        raise ValueError('Native video feedback changed latent geometry')
    raw_v = (after.float()-before.float())*cfg['video_feedback_gain']
    raw_v[:, :1].zero_()
    delta_v, uncapped_v = bounded_delta(raw_v, cfg['video_feedback_max_rms'])
    raw_a = torch.zeros_like(clean_a)
    raw_a[0, :, :layout.target_cols] = (gray_to_logmel(target).to(clean_a)-clean_a[0, :, :layout.target_cols])*cfg['audio_feedback_gain']
    delta_a, uncapped_a = bounded_delta(raw_a, cfg['audio_feedback_max_rms'])
    diagnostic.update(
        target_source='Same-step generated video readout and evolving Grad-TTS clean forecast',
        retained_native_frames=[1, cfg['frames']], conditioning_frame_in_readout=False,
        fixed_decoded_conditioning_frames=1, first_video_latent_feedback_zero=True,
        pre_consensus_gap_rms=float((old_v-old_a).square().mean().sqrt()),
        video_codec_feedback={'uncapped_rms': uncapped_v, 'applied_rms': float(delta_v.square().mean().sqrt()), 'own_codec_difference': True},
        audio_direct_mel_feedback={'uncapped_rms': uncapped_a, 'applied_rms': float(delta_a.square().mean().sqrt()), 'units': 'Natural-log mel'},
        finished_audio_or_target_mel_input=False, terminal_projection=False,
        same_old_views_for_both_proposals=True)
    return {'video': delta_v, 'audio': delta_a}, {'video': old_v, 'audio': old_a, 'target': target}, diagnostic


def snapshot_sources(out):
    hashes = reference.snapshot_sources(out)
    for name in ('videosthatsound/gradtts_expert.py', 'videosthatsound/joint_gradtts_reference.py',
                 'videosthatsound/speech_gray.py', 'videosthatsound/speech_gray_hq.py',
                 'scripts/generate_speech_reference.py', 'scripts/export_speech_gray_frames.py',
                 'scripts/decode_speech_gray_frames.py'):
        data = (ROOT/name).read_bytes()
        (out/'source_snapshot'/Path(name).name).write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    return hashes


@torch.no_grad()
def run(cfg, out):
    from .speech_gray import read_speech_video, logmel_to_gray
    if not torch.cuda.is_available(): raise RuntimeError('Joint speech/video generation requires an explicitly selected CUDA GPU')
    layout = validate_config(cfg)
    _, _, source = reference.validate_config(_reference_validation_config(cfg))
    out = Path(out).resolve()
    if out.exists() or not out.is_relative_to(ROOT) or source.is_relative_to(out):
        raise ValueError('Use a new output separate from the conditioning image')
    out.mkdir(parents=True); (out/'source_snapshot').mkdir(); (out/'checkpoints').mkdir()
    hashes = snapshot_sources(out)
    (out/'config.json').write_text(json.dumps(cfg, indent=2)+'\n')
    guard = reference.install_conditioning_read_guard(ROOT, out, source)
    anchor_numpy, provenance = load_reference(cfg)
    np.save(out/'anchor_rgb.npy', anchor_numpy)
    Image.fromarray(np.rint(anchor_numpy[0]*255).astype(np.uint8)).save(out/'reference_preprocessed.png')
    torch.set_num_threads(4)
    video = CoupledWan(audio_enabled=False)
    positive, negative = video.video.text_context(cfg['prompt']['image'], cfg.get('image_negative', ''), offload=True)
    speech = GradTTSExpert(device=video.device, manifest_path=cfg['speech']['manifest'])
    condition = speech.condition(cfg['speech']['text'], cfg['speech']['speaker_id'], target_columns=layout.target_cols)
    if condition.columns != layout.target_cols: raise ValueError('Speech duration does not match retained-frame readout')
    (out/'speech_conditioning.json').write_text(json.dumps(condition.metadata, indent=2)+'\n')
    np.save(out/'speech_conditioning_mean.npy', condition.mean.cpu().numpy())
    anchor_rgb = torch.from_numpy(anchor_numpy).to(video.device)
    anchor = video.encode_video(anchor_rgb).float()
    if tuple(anchor.shape) != (48, 1, cfg['height']//16, cfg['width']//16):
        raise ValueError('Unexpected official standalone image-encode geometry')
    np.save(out/'anchor_latent.npy', anchor.cpu().numpy())
    roundtrip = video.decode_video(anchor); error = roundtrip-anchor_rgb
    anchor_audit = {'operation': 'Official single-image VAE encode of declared source crop',
        'roundtrip_rms': float(error.square().mean().sqrt()), 'roundtrip_max_abs': float(error.abs().max()),
        'roundtrip_bitexact_to_source_rgb': bool(torch.equal(roundtrip, anchor_rgb)),
        'original_image_pixels_pasted_into_final_video': False, 'conditioning_frame_excluded_from_speech_readout': True}
    (out/'anchor_roundtrip.json').write_text(json.dumps(anchor_audit, indent=2)+'\n')
    del roundtrip, error
    video.video.prepare_denoiser(); torch.cuda.empty_cache()
    sigmas = shifted_flow_schedule(cfg['steps'], cfg.get('shift', 5.), video.device)
    speech_times = times_for_flow(sigmas, speech.beta_min, speech.beta_max)
    generator = torch.Generator(device='cpu').manual_seed(cfg['seed'])
    z = torch.randn((48, (cfg['frames']-1)//4+1, cfg['height']//16, cfg['width']//16), generator=generator).to(video.device)
    a, noise_a = speech.initial_state(condition, seed=cfg['audio_noise_seed'], temperature=cfg['speech']['temperature'])
    np.save(out/'initial_video_noise.npy', z.cpu().numpy()); np.save(out/'initial_speech_noise.npy', noise_a.cpu().numpy())
    z[:, :1] = anchor
    preview_layout, _, _ = reference.validate_config(_reference_validation_config(cfg))
    trace = []; begin = time.perf_counter(); torch.cuda.reset_peak_memory_stats(video.device)
    with (out/'sampling_trace.jsonl').open('w') as stream:
        for k in range(cfg['steps']):
            sigma, sigma_next = sigmas[k], sigmas[k+1]
            velocity = video.video.predict_velocity(z, sigma*1000, positive, negative,
                guidance_scale=cfg['image_guidance'], known_prefix=anchor).float()
            velocity[:, :1].zero_()
            clean_v = flow_clean_from_velocity(z, velocity, sigma); clean_v[:, :1] = anchor
            t, t_next = speech_times[k], speech_times[k+1]
            dt, t_mid = t-t_next, (t+t_next)*.5
            score = speech.score(a, t_mid, condition)
            clean_a = clean_from_score(a, condition.mean, score, t_mid, speech.beta_min, speech.beta_max)*condition.mask
            active = (float(dt) > 0 and cfg['coupling_start'] <= k/max(cfg['steps']-1, 1) <= cfg['coupling_end']
                      and (k % cfg['coupling_every'] == 0 or k == cfg['steps']-1))
            diagnostic = None
            if active:
                deltas, views, diagnostic = speech_feedback(video, clean_v, clean_a, cfg, layout)
                clean_v = clean_v.float()+deltas['video']; clean_v[:, :1] = anchor
                velocity = flow_velocity_from_clean(z.float(), clean_v, sigma); velocity[:, :1].zero_()
                score = score_with_clean_delta(score, deltas['audio'], t_mid, speech.beta_min, speech.beta_max)
                clean_a = clean_a+deltas['audio']
                if k % 10 == 0 or k == cfg['steps']-1:
                    realized = read_speech_video(video.decode_video(clean_v), cfg)
                    diagnostic['video_transport'] = transport_metrics(views['video'], views['target'], realized)
                    np.savez_compressed(out/'checkpoints'/f'consensus_{k:04d}.npz',
                        current_video=views['video'].cpu().numpy(), current_audio=views['audio'].cpu().numpy(),
                        target=views['target'].cpu().numpy(), realized_video=realized.cpu().numpy())
            a = ode_step(a, condition.mean, score, t_mid, dt, condition.mask, speech.beta_min, speech.beta_max)
            z = flow_euler_step(z.float(), velocity.float(), sigma, sigma_next); z[:, :1] = anchor
            if not torch.isfinite(z).all() or not torch.isfinite(a).all():
                raise FloatingPointError('Nonfinite native joint speech/video state')
            row = {'step': k, 'sigma': float(sigma), 'sigma_next': float(sigma_next),
                'speech_time': float(t), 'speech_next_time': float(t_next), 'speech_score_midpoint': float(t_mid),
                'coupling_active': active, 'consensus': diagnostic, 'persistent_native_states': 2,
                'video_solver_updates': 1, 'speech_solver_updates': int(float(dt) > 0),
                'speech_score_recomputed_from_current_state': True,
                'conditioning_first_latent_unchanged': bool(torch.equal(z[:, :1], anchor)),
                'seconds': time.perf_counter()-begin}
            trace.append(row); stream.write(json.dumps(row, allow_nan=False)+'\n'); stream.flush()
            if k == 0 or (k+1) % 10 == 0:
                preview = native_rgb_view(video.decode_video(clean_v), preview_layout).mean(-1, keepdim=True).expand(-1, -1, -1, 3).cpu().numpy()
                contact(out/'checkpoints'/f'step_{k+1:04d}.jpg', preview, 'joint speech/reference intermediate clean forecast')
                if cfg.get('diagnostic_video_checkpoints', False) and (k+1) % 10 == 0:
                    try: write_clean_forecast_checkpoint(preview, out/'checkpoints', step=k+1, fps=cfg['fps'])
                    except (OSError, subprocess.CalledProcessError) as e:
                        print(json.dumps({'diagnostic_clean_forecast_failed': k+1, 'error': str(e)}), flush=True)
                del preview
                print(json.dumps({'step': k, 'coupled': active, 'seconds': time.perf_counter()-begin}), flush=True)
    np.save(out/'final_latent.npy', z.cpu().numpy())
    np.save(out/'final_speech_state.npy', a.cpu().numpy())
    final = video.decode_video(z).cpu().numpy()
    np.save(out/'terminal_native_rgb.npy', final)
    final_spectrum = read_speech_video(torch.from_numpy(final).to(video.device), cfg)
    internal_gray = logmel_to_gray(a[0, :, :layout.target_cols], clamp=True)
    final_gap = float((final_spectrum-internal_gray).double().square().mean().sqrt())
    comparison = reference.write_reference_comparison(out, anchor_numpy, final)
    for key in ('anchor_rgb', 'anchor_latent', 'final_latent'):
        path = out/(key+'.npy')
        provenance[key] = str(path.relative_to(ROOT)); provenance[key+'_sha256'] = reference.file_sha(path)
    provenance.update(one_native_video_latent=True, generated_rgb_frames=cfg['frames'],
        first_frame_is_conditioning_reconstruction=True, terminal_native_rgb_sha256=reference.file_sha(out/'terminal_native_rgb.npy'))
    (out/'reference_provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(), 'method': 'joint_gradtts_reference_v1',
        'config': cfg, 'source_sha256': hashes, 'sampling_trace': trace, 'inference_reference_read_audit': guard,
        'reference': {**provenance, 'anchor_roundtrip': anchor_audit}, 'identity_review': comparison,
        'models': {'wan': video.video.metadata(), 'gradtts': speech.metadata(), 'vocoder': checkpointinfo(cfg['speech']['manifest'])},
        'speech_conditioning': condition.metadata, 'speech_readout': layout.metadata(),
        'native_geometry': [cfg['frames'], cfg['height'], cfg['width'], 3],
        'native_to_canonical_downsample': 2, 'terminal_latent': 'final_latent.npy',
        'persistent_native_states': 2, 'same_latent_joint_denoising': False, 'one_global_video_latent_claimed': True,
        'external_conditioning_image_used': True, 'generated_prefix_claimed': False,
        'terminal_projection': False, 'terminal_spectrum_projection': False,
        'terminal_native_rgb_from_final_vae_only': True, 'terminal_native_rgb_saved_for_provenance': True,
        'finished_waveform_input': False, 'fixed_target_spectrogram_input': False, 'audio_state_used_as_soundtrack': False,
        'final_audio_source': 'Retained generated grayscale PNG pixels through fixed80-mel readout and22.05kHz HiFiGAN',
        'readout_identical_during_generation_and_export': True, 'retained_native_frames': [1, cfg['frames']],
        'model_weights_trained': False, 'frame_interpolation': False,
        'final_frame_vs_internal_gray_spectrum_rmse': final_gap,
        'quality_approved': False, 'english_intelligibility_approved': False, 'lip_synchronization_claimed': False,
        'seconds': time.perf_counter()-begin, 'peak_vram_mib': torch.cuda.max_memory_allocated(video.device)/2**20,
        'limitations': ['This experiment uses a new80-mel speech readout and matching vocoder, separate from the256-mel baseline.',
            'Text conditions a live speech diffusion state; visual feedback can still reduce intelligibility.',
            'The supplied photograph conditions the first image; its decoded frame is excluded from the speech timeline.',
            'The generic pretrained speaker is not a clone of the person in the reference.',
            'Source/decoding proofs do not certify English intelligibility, recognizable appearance or lip synchronization.']}
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'out': str(out), 'seconds': manifest['seconds'], 'final_gap_rms': final_gap}), flush=True)
    return manifest
