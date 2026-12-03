"""Explicit external-image conditioning with in-loop joint grayscale/audio feedback.

One supplied image anchors the first native Wan latent. Free video coordinates
and a new Auffusion state start from noise. Final audio is decoded from generated
grayscale PNGs, never from the supplied image, an external WAV, or the audio state.
This isolated experiment does not change the default text-only sampler.
"""
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch

from . import ROOT
from .gray_time_native_view import native_rgb_view, project_native_rgb
from .gray_time_wan_native import validate_config as validate_base_config, read_video, write_clean_forecast_checkpoint
from .joint_continuation import file_sha, snapshot_sources as snapshot_base_sources
from .joint_helpers import (CoupledWan, audio_times_for_flow, bounded_delta,
    clean_from_epsilon, contact, ddim_arbitrary_step, epsilon_with_clean_delta,
    flow_equivalent_alpha, project_audio_rgb, shifted_flow_schedule, transport_metrics)
from .models import model_path
from .wan_native import flow_clean_from_velocity, flow_euler_step, flow_velocity_from_clean


def validate_config(cfg):
    if 'continuation' in cfg or 'video_temporal_window' in cfg:
        raise ValueError('Reference generation uses one image-conditioned block, not a generated prefix or temporal windows')
    layout, owned = validate_base_config(cfg)
    if cfg['coupling_enabled'] is not True:
        raise ValueError('Reference generation requires enabled in-loop audio/video coupling')
    if type(cfg['frames']) is not int or cfg['frames'] < 5:
        raise ValueError('Require at least five native frames and a nonempty free video region')
    if cfg['audio_width'] != 1024 or cfg['audio_owned_start'] != 0:
        raise ValueError('Require full1024-column audio context starting at0')
    reference = cfg.get('reference')
    keys = {'image', 'sha256', 'crop_box', 'resize'}
    if not isinstance(reference, dict) or set(reference) != keys:
        raise ValueError('reference requires exactly image, sha256, crop_box and resize')
    if not isinstance(reference['image'], str) or not reference['image'].strip():
        raise ValueError('Declare one explicit external conditioning image')
    source = (ROOT/reference['image']).resolve()
    if not source.is_relative_to(ROOT) or not source.is_file():
        raise ValueError('Conditioning image must already exist inside this checkout; keep private inputs under ignored outputs/')
    digest = reference['sha256']
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('Declare the exact lowercase SHA256 of the conditioning image')
    box = reference['crop_box']
    if box is not None and (not isinstance(box, list) or len(box) != 4
            or any(type(value) is not int for value in box)
            or not 0 <= box[0] < box[2] or not 0 <= box[1] < box[3]):
        raise ValueError('crop_box must be null or four integer pixel coordinates [left, top, right, bottom]')
    if reference['resize'] != 'lanczos':
        raise ValueError('Only explicit crop followed by ordinary Lanczos resize is supported')
    return layout, owned, source


def load_reference(cfg):
    """Decode only the declared image; record every ordinary preprocessing step."""
    _, _, source = validate_config(cfg)
    data = source.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != cfg['reference']['sha256']:
        raise ValueError('Conditioning image SHA256 differs from the declared reference')
    with Image.open(io.BytesIO(data)) as image:
        if getattr(image, 'n_frames', 1) != 1:
            raise ValueError('Use one still image, not an animation or video')
        file_size, file_mode = list(image.size), image.mode
        oriented = ImageOps.exif_transpose(image).convert('RGB')
        box = cfg['reference']['crop_box'] or [0, 0, *oriented.size]
        if box[2] > oriented.width or box[3] > oriented.height:
            raise ValueError('Declared crop extends beyond the oriented reference image')
        prepared = oriented.crop(tuple(box)).resize((cfg['width'], cfg['height']), Image.Resampling.LANCZOS)
        pixels = np.array(prepared, dtype=np.uint8, copy=True)
    values = pixels[None].astype(np.float32)/255.
    info = {'schema_version': 1, 'input_kind': 'user_supplied_external_conditioning_image',
        'source_image': str(source.relative_to(ROOT)), 'source_image_sha256': digest,
        'source_bytes': len(data), 'source_file_size_wh': file_size, 'source_file_mode': file_mode,
        'preprocessing': {'exif_orientation_applied': True, 'color_conversion': 'RGB',
            'crop_box_after_exif': box, 'resize': 'Pillow Lanczos',
            'output_size_wh': [cfg['width'], cfg['height']],
            'scale_xy': [cfg['width']/(box[2]-box[0]), cfg['height']/(box[3]-box[1])],
            'normalization': 'float32 RGB /255', 'generated_or_repainted_reference': False},
        'anchor_rgb_float32_sha256': hashlib.sha256(values.tobytes()).hexdigest(),
        'generated_prefix_claimed': False, 'reference_used_as_soundtrack': False,
        'reference_identity_recognition_claimed': False}
    return values, info


def install_conditioning_read_guard(root, output, reference):
    """Keep a truthful exact-file exception for an external conditioning image.

    Like the existing guard, this audits Python opens rather than native-library
    I/O. It is a reproducibility diagnostic, not an operating-system sandbox.
    """
    root, output, reference = (Path(p).resolve() for p in (root, output, reference))
    if not reference.is_file() or not reference.is_relative_to(root):
        raise ValueError('Require one exact project-local conditioning image')
    forbidden = (root/'data', root/'outputs')
    state = {'checked_python_reads': 0, 'rejected_reads': [], 'reference_image_reads': [],
        'allowed_conditioning_image': str(reference.relative_to(root)),
        'conditioning_input_kind': 'explicit external image, not a generated source',
        'allowed_output': str(output.relative_to(root)),
        'scope': 'Python open audit events; not an OS sandbox or complete native-library I/O trace'}
    def check(event, args):
        if event != 'open' or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        mode, flags = args[1:3]
        reading = isinstance(mode, str) and ('r' in mode or '+' in mode)
        if mode is None and isinstance(flags, int):
            reading = (flags & os.O_ACCMODE) != os.O_WRONLY
        if not reading or not (path == reference or any(path.is_relative_to(p) for p in forbidden)):
            return
        state['checked_python_reads'] += 1
        if path == reference:
            state['reference_image_reads'].append(str(path.relative_to(root)))
        elif not path.is_relative_to(output):
            state['rejected_reads'].append(str(path.relative_to(root)))
            raise PermissionError('Undeclared reference media unavailable during reference generation: '+str(path))
    sys.addaudithook(check)
    return state


def reference_feedback(model, clean_v, clean_a, layout, cfg, owned_width):
    rgb_v, rgb_a = model.decode_video(clean_v), model.decode_audio(clean_a)
    old_v = read_video(rgb_v, layout)
    owned_audio = rgb_a[:, :, :owned_width]
    old_a = owned_audio[0].double().mean(-1)
    target = cfg['consensus_audio_weight']*old_a+(1-cfg['consensus_audio_weight'])*old_v
    # First decoded frame is protected within the proposal; it is not replaced
    # with the source photograph. The full FIR still sees the whole sequence.
    proposed_v, diagnostic = project_native_rgb(rgb_v, target, layout,
        fixed_prefix_frames=1, **cfg['pixel_proposal'])
    if not torch.equal(proposed_v[:1], rgb_v[:1]):
        raise ArithmeticError('Reference proposal changed its conditioning reconstruction')
    proposed_a = rgb_a.double().clone()
    proposed_a[:, :, :owned_width] = project_audio_rgb(owned_audio, target[None])
    deltas = {}
    for name, current, proposed, encoder, clean in (
        ('video', rgb_v, proposed_v, model.encode_video, clean_v),
        ('audio', rgb_a, proposed_a, model.encode_audio, clean_a),
    ):
        before, after = encoder(current), encoder(proposed)
        if before.shape != clean.shape or after.shape != clean.shape:
            raise ValueError('Reference native codec shape mismatch: '+name)
        raw = (after.float()-before.float())*cfg[name+'_feedback_gain']
        if name == 'video':
            raw[:, :1].zero_()
        delta, uncapped = bounded_delta(raw, cfg[name+'_feedback_max_rms'])
        deltas[name] = delta
        diagnostic[name+'_codec_feedback'] = {'uncapped_rms': uncapped,
            'applied_rms': float(delta.square().mean().sqrt()), 'own_codec_difference': True}
    diagnostic.update(fixed_decoded_conditioning_frames=1, first_video_latent_feedback_zero=True,
        full_sequence_fir=True, target_source='Same-step video/audio consensus; no reference spectrum or external waveform',
        pre_consensus_gap_rms=float((old_v-old_a).square().mean().sqrt()),
        terminal_projection=False, native_latents_averaged=False)
    return deltas, {'video': old_v, 'audio': old_a, 'target': target}, diagnostic


def snapshot_sources(out):
    hashes = snapshot_base_sources(out)
    for name in ('videosthatsound/joint_reference.py', 'scripts/generate_reference.py'):
        data = (ROOT/name).read_bytes()
        (out/'source_snapshot'/Path(name).name).write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    return hashes


def write_reference_comparison(out, anchor_rgb, generated_rgb):
    """Display-only aligned crops for human identity review, never decoder input."""
    height, width = generated_rgb.shape[1:3]
    indices = np.linspace(1, len(generated_rgb)-1, min(4, len(generated_rgb)-1)).round().astype(int)
    canvas = Image.new('RGB', (2*width, len(indices)*(height+24)), '#f7f7f7')
    draw = ImageDraw.Draw(canvas)
    def gray(image):
        values = np.rint(np.clip(image.mean(-1), 0, 1)*255).astype(np.uint8)
        return Image.fromarray(values).convert('RGB')
    reference_image = gray(anchor_rgb[0])
    for row, index in enumerate(indices):
        y = row*(height+24)
        draw.text((6, y+4), 'Supplied reference: ordinary crop/resize', fill='black')
        draw.text((width+6, y+4), f'Generated native frame {index}: identity review', fill='black')
        canvas.paste(reference_image, (0, y+24))
        canvas.paste(gray(generated_rgb[index]), (width, y+24))
    path = Path(out)/'reference-comparison.jpg'; canvas.save(path, quality=95)
    info = {'file': path.name, 'sha256': file_sha(path), 'generated_native_frame_indices': indices.tolist(),
        'reference_display': 'Ordinary preprocessed reference converted by arithmetic RGB mean',
        'comparison_geometry': 'Identical pixel coordinates and size; no face warp or alignment fitting',
        'purpose': 'Human review of face, glasses, hairline, shoulders, shirt and microphone',
        'identity_preservation_approved': False, 'decoder_input': False}
    path.with_suffix('.json').write_text(json.dumps(info, indent=2)+'\n')
    return info


@torch.no_grad()
def run(cfg, out):
    if not torch.cuda.is_available():
        raise RuntimeError('Joint reference generation requires CUDA; select a GPU explicitly')
    layout, owned_width, source = validate_config(cfg)
    out = Path(out).resolve()
    if out.exists() or not out.is_relative_to(ROOT) or source.is_relative_to(out):
        raise ValueError('Use a new project output separate from the conditioning image')
    out.mkdir(parents=True); (out/'source_snapshot').mkdir(); (out/'checkpoints').mkdir()
    hashes = snapshot_sources(out)
    (out/'config.json').write_text(json.dumps(cfg, indent=2)+'\n')
    guard = install_conditioning_read_guard(ROOT, out, source)
    anchor_numpy, provenance = load_reference(cfg)
    np.save(out/'anchor_rgb.npy', anchor_numpy)
    Image.fromarray(np.rint(anchor_numpy[0]*255).astype(np.uint8)).save(out/'reference_preprocessed.png')
    torch.set_num_threads(4)
    model = CoupledWan(audio_enabled=True)
    positive, negative = model.video.text_context(cfg['prompt']['image'], cfg.get('image_negative', ''), offload=True)
    ae = model.audio.embeddings(cfg['prompt']['audio'], cfg.get('audio_negative', ''))
    anchor_rgb = torch.from_numpy(anchor_numpy).to(model.device)
    anchor = model.encode_video(anchor_rgb).float()
    if tuple(anchor.shape) != (48, 1, cfg['height']//16, cfg['width']//16):
        raise ValueError('Official standalone image encode returned an unexpected anchor shape')
    np.save(out/'anchor_latent.npy', anchor.cpu().numpy())
    roundtrip = model.decode_video(anchor)
    error = roundtrip-anchor_rgb
    anchor_audit = {'operation': 'Official VAE encode of declared external RGB image as one standalone frame',
        'roundtrip_rms': float(error.square().mean().sqrt()), 'roundtrip_max_abs': float(error.abs().max()),
        'roundtrip_bitexact_to_source_rgb': bool(torch.equal(roundtrip, anchor_rgb)),
        'original_image_pixels_pasted_into_final_video': False,
        'first_native_frame': 'Lossy conditioning reconstruction; default HQ export removes it'}
    (out/'anchor_roundtrip.json').write_text(json.dumps(anchor_audit, indent=2)+'\n')
    del roundtrip, error
    model.video.prepare_denoiser(); torch.cuda.empty_cache()
    sigmas = shifted_flow_schedule(cfg['steps'], cfg.get('shift', 5.), model.device)
    aligned = audio_times_for_flow(sigmas, model.audio_schedule.alphas_cumprod.to(model.device))
    generator = torch.Generator(device='cpu').manual_seed(cfg['seed'])
    audio_generator = torch.Generator(device='cpu').manual_seed(cfg['audio_noise_seed'])
    z = torch.randn((48, (cfg['frames']-1)//4+1, cfg['height']//16, cfg['width']//16), generator=generator).to(model.device)
    a = torch.randn((1, 4, 32, cfg['audio_width']//8), generator=audio_generator, dtype=torch.float16).to(model.device)
    np.save(out/'initial_video_noise.npy', z.cpu().numpy())
    np.save(out/'initial_audio_noise.npy', a.cpu().numpy())
    z[:, :1] = anchor
    trace = []; begin = time.perf_counter(); torch.cuda.reset_peak_memory_stats(model.device)
    with (out/'sampling_trace.jsonl').open('w') as stream:
        for k in range(cfg['steps']):
            sigma, sigma_next = sigmas[k], sigmas[k+1]
            velocity = model.video.predict_velocity(z, sigma*1000, positive, negative,
                guidance_scale=cfg['image_guidance'], known_prefix=anchor).float()
            velocity[:, :1].zero_()
            clean_v = flow_clean_from_velocity(z, velocity, sigma); clean_v[:, :1] = anchor
            ta = aligned[k]
            active = (ta is not None and cfg['coupling_start'] <= k/max(cfg['steps']-1, 1) <= cfg['coupling_end']
                and (k % cfg['coupling_every'] == 0 or k == cfg['steps']-1))
            diagnostic = None
            if ta is not None:
                alpha = model.audio_schedule.alphas_cumprod[ta].to(model.device)
                epsilon = model.audio.predict(a.half(), torch.tensor(ta, device=model.device), ae, cfg['audio_guidance'])
                clean_a = clean_from_epsilon(a, epsilon, alpha)
                if active:
                    deltas, views, diagnostic = reference_feedback(model, clean_v, clean_a, layout, cfg, owned_width)
                    clean_v = clean_v.float()+deltas['video']; clean_v[:, :1] = anchor
                    clean_a = clean_a.float()+deltas['audio']
                    velocity = flow_velocity_from_clean(z.float(), clean_v, sigma); velocity[:, :1].zero_()
                    epsilon = epsilon_with_clean_delta(epsilon.float(), alpha, deltas['audio'])
                    if k % 10 == 0 or k == cfg['steps']-1:
                        realized = read_video(model.decode_video(clean_v), layout)
                        diagnostic['video_transport'] = transport_metrics(views['video'], views['target'], realized)
                        np.savez_compressed(out/'checkpoints'/f'consensus_{k:04d}.npz',
                            current_video=views['video'].cpu().numpy(), current_audio=views['audio'].cpu().numpy(),
                            target=views['target'].cpu().numpy(), realized_video=realized.cpu().numpy())
                future = next((t for t in aligned[k+1:] if t is not None), None)
                next_alpha = model.audio_schedule.alphas_cumprod[future].to(model.device) if future is not None else torch.ones((), device=model.device)
                a = ddim_arbitrary_step(clean_a, epsilon, next_alpha).half()
            z = flow_euler_step(z.float(), velocity.float(), sigma, sigma_next); z[:, :1] = anchor
            if not torch.isfinite(z).all() or not torch.isfinite(a).all():
                raise FloatingPointError('Nonfinite reference generation state')
            row = {'step': k, 'sigma': float(sigma), 'sigma_next': float(sigma_next),
                'audio_timestep': ta, 'equivalent_flow_alpha': flow_equivalent_alpha(sigma),
                'coupling_active': active, 'consensus': diagnostic, 'persistent_native_states': 2,
                'video_solver_updates': 1, 'audio_solver_updates': int(ta is not None),
                'conditioning_first_latent_unchanged': bool(torch.equal(z[:, :1], anchor)),
                'seconds': time.perf_counter()-begin}
            trace.append(row); stream.write(json.dumps(row, allow_nan=False)+'\n'); stream.flush()
            if k == 0 or (k+1) % 10 == 0:
                preview = native_rgb_view(model.decode_video(clean_v), layout).mean(-1, keepdim=True).expand(-1, -1, -1, 3).cpu().numpy()
                contact(out/'checkpoints'/f'step_{k+1:04d}.jpg', preview, 'reference-conditioned intermediate clean forecast')
                if cfg.get('diagnostic_video_checkpoints', False) and (k+1) % 10 == 0:
                    try:
                        write_clean_forecast_checkpoint(preview, out/'checkpoints', step=k+1, fps=layout.fps_fraction)
                    except (OSError, subprocess.CalledProcessError) as error:
                        print(json.dumps({'diagnostic_clean_forecast_failed': k+1, 'error': str(error)}), flush=True)
                del preview
                print(json.dumps({'step': k, 'coupled': active, 'seconds': time.perf_counter()-begin}), flush=True)
    np.save(out/'final_latent.npy', z.cpu().numpy())
    final = model.decode_video(z).cpu().numpy()
    internal_a = model.decode_audio(a)[0, :, :owned_width].double().mean(-1)
    final_spectrum = read_video(torch.from_numpy(final).to(model.device), layout)
    final_gap = float((final_spectrum-internal_a).square().mean().sqrt())
    np.save(out/'terminal_native_rgb.npy', final)
    comparison = write_reference_comparison(out, anchor_numpy, final)
    for key in ('anchor_rgb', 'anchor_latent', 'final_latent'):
        path = out/(key+'.npy')
        provenance[key] = str(path.relative_to(ROOT)); provenance[key+'_sha256'] = file_sha(path)
    provenance.update(one_native_video_latent=True, generated_rgb_frames=cfg['frames'],
        first_frame_is_conditioning_reconstruction=True, terminal_native_rgb_sha256=file_sha(out/'terminal_native_rgb.npy'))
    (out/'reference_provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    peak = torch.cuda.max_memory_allocated(model.device)/2**20
    model.video.pipeline.model.cpu(); torch.cuda.empty_cache()
    from .gray_time_native_export import export_gray_time_native
    exported = export_gray_time_native(out, final, layout, cfg['prompt'], native_downsample=2)
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(),
        'method': 'Explicit user-image-conditioned Wan generation with in-loop joint grayscale/audio feedback',
        'config': cfg, 'source_sha256': hashes, 'sampling_trace': trace, 'export': exported,
        'inference_reference_read_audit': guard, 'reference': {**provenance, 'anchor_roundtrip': anchor_audit},
        'identity_review': comparison,
        'models': {'wan': model.video.metadata(), 'auffusion': json.loads((model_path('auffusion')/'manifest.json').read_text())},
        'persistent_native_states': 2, 'same_latent_joint_denoising': False,
        'terminal_latent': 'final_latent.npy', 'one_global_video_latent_claimed': True,
        'generated_prefix_claimed': False, 'external_conditioning_image_used': True,
        'native_to_canonical_downsample': 2,
        'native_geometry': [cfg['frames'], cfg['height'], cfg['width'], 3],
        'canonical_geometry': [cfg['frames'], 256, cfg['width']//2, 3],
        'terminal_native_rgb_saved_for_provenance': True, 'terminal_spectrum_projection': False,
        'model_weights_trained': False, 'audio_state_used_as_soundtrack': False,
        'final_audio_source': 'Reopened generated grayscale PNG pixels only',
        'internal_audio_context_columns': cfg['audio_width'], 'video_owned_audio_columns': [0, owned_width],
        'final_frame_vs_internal_spectrum_rmse': final_gap, 'original_ITS_time_mapping': False,
        'readout_identical_during_generation_and_export': True, 'frame_interpolation': False,
        'quality_approved': False, 'reference_identity_preservation_verified': False,
        'seconds': time.perf_counter()-begin, 'peak_vram_mib': peak,
        'limitations': ['The input is an explicitly supplied photograph, not a generated prefix.',
            'First-image conditioning encourages identity but does not guarantee it through every frame.',
            'The conditioning VAE round trip is lossy; default HQ export removes its first frame.',
            'Frozen image-conditioned Wan is reused; this joint audio feedback remains experimental.',
            'Spectral feedback can affect appearance, brightness and motion.',
            'Frame-derived animal sounds are an intentional offscreen sound; no human speech is synthesized.',
            'Pixel/audio provenance does not establish perceptual quality or event synchronization.']}
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'out': str(out), 'seconds': manifest['seconds'], 'final_gap_rms': final_gap}), flush=True)
    return manifest
