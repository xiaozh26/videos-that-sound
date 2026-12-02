"""Optional flow-velocity fusion over windows of one native Wan video latent.

Every predictor sees a slice of the same unchanged CTHW state. Positive temporal
weights blend overlapping velocity predictions before a single global solver
update. Optional causal overlap instead provides freshly predicted clean latent
prefixes as temporary context and owns each new suffix exactly once. This module
creates no independent noise, persistent window state, RGB frames, or audio.
The default sampler does not use either experimental path.
"""
import math
import torch


def window_starts(total_frames, latent_frames, stride):
    """Cover the latent time axis, including a final window aligned to its end."""
    if any(type(value) is not int or value < 1 for value in (total_frames, latent_frames, stride)):
        raise ValueError('Temporal window dimensions and stride must be positive integers')
    if latent_frames > total_frames:
        raise ValueError('A temporal window cannot exceed the complete latent time axis')
    if stride > latent_frames:
        raise ValueError('Temporal window stride cannot leave uncovered gaps')
    starts = list(range(0, total_frames-latent_frames+1, stride))
    final = total_frames-latent_frames
    if starts[-1] != final:
        starts.append(final)
    return starts


def validate_temporal_window(config, total_latent_frames):
    """Validate the explicit JSON configuration; do not invent phase prompts."""
    required = {'latent_frames', 'stride', 'prompts'}
    if (not isinstance(config, dict) or not required <= set(config)
            or set(config) - required - {'mode'}):
        raise ValueError('video_temporal_window requires latent_frames, stride and prompts, with optional mode')
    mode = config.get('mode', 'blend')
    if mode not in ('blend', 'causal_overlap'):
        raise ValueError('Temporal window mode must be blend or causal_overlap')
    starts = window_starts(total_latent_frames, config['latent_frames'], config['stride'])
    if mode == 'causal_overlap':
        causal_window_plan(total_latent_frames, config['latent_frames'], config['stride'])
    prompts = config['prompts']
    if not isinstance(prompts, list) or len(prompts) != len(starts):
        raise ValueError('Temporal phase prompt count must equal the number of latent windows')
    if any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompts):
        raise ValueError('Every temporal phase prompt must be a nonempty string')
    return {**config, 'prompts': list(prompts), 'starts': starts}


def temporal_window_weights(total_frames, latent_frames, stride, device=None):
    """Positive triangular weights, normalized at each absolute latent time."""
    starts = window_starts(total_frames, latent_frames, stride)
    position = torch.arange(latent_frames, device=device, dtype=torch.float32)
    triangle = torch.minimum(position+1, latent_frames-position)
    coverage = torch.zeros(total_frames, device=device, dtype=torch.float32)
    for start in starts:
        coverage[start:start+latent_frames] += triangle
    weights = torch.stack([triangle/coverage[start:start+latent_frames] for start in starts])
    return starts, weights


def fuse_window_velocities(latent, predict, *, latent_frames, stride):
    """Return one float32 CTHW velocity from predict(window, window_index).

The native Wan model resets its temporal positions within each model call; the
predictions are placed back at their original global time indices. A one-window
case bypasses arithmetic blending so the native float32 prediction is unchanged.
The caller performs the only solver update after all predictions are combined.
"""
    if (not isinstance(latent, torch.Tensor) or latent.ndim != 4 or latent.shape[0] != 48
            or any(size < 1 for size in latent.shape[1:]) or latent.shape[2] % 2 or latent.shape[3] % 2):
        raise ValueError('Require a native 48-channel CTHW latent with positive, even spatial dimensions')
    if not latent.is_floating_point() or not bool(torch.isfinite(latent).all()):
        raise ValueError('Require a finite floating-point native latent')
    starts, weights = temporal_window_weights(latent.shape[1], latent_frames, stride, latent.device)
    fused = None if len(starts) == 1 else torch.zeros_like(latent, dtype=torch.float32)
    for index, start in enumerate(starts):
        window = latent[:, start:start+latent_frames]
        velocity = predict(window, index)
        if (not isinstance(velocity, torch.Tensor) or velocity.shape != window.shape
                or velocity.device != latent.device or not velocity.is_floating_point()
                or not bool(torch.isfinite(velocity).all())):
            raise ValueError('Each temporal predictor must return a finite, same-device velocity with the native window shape')
        if fused is None:
            return velocity.float()
        fused[:, start:start+latent_frames] += velocity.float()*weights[index][None, :, None, None]
    return fused


def causal_window_plan(total_frames, latent_frames, stride):
    """Contiguous suffix ownership; overlap is context, never a second output."""
    starts = window_starts(total_frames, latent_frames, stride)
    if len(starts) > 1 and stride >= latent_frames:
        raise ValueError('Causal windows require a positive overlap between windows')
    owned_stop = 0
    plan = []
    for start in starts:
        stop = start + latent_frames
        prefix = owned_stop - start if plan else 0
        if prefix < 0 or prefix >= latent_frames:
            raise ValueError('Causal window ownership must advance without gaps')
        plan.append({'start': start, 'stop': stop, 'known_prefix_frames': prefix,
                     'owned_start': owned_stop, 'owned_stop': stop})
        owned_stop = stop
    return plan


def causal_window_velocities(latent, predict, sigma, *, latent_frames, stride):
    """Predict(window,index,known_prefix), retaining only each new suffix.

All noisy windows come from this step's one global state. Later windows receive
the already-owned clean forecast z-sigma*v as a temporary native-latent prefix.
The predictor must mark that prefix with token time zero. Prefix velocities are
discarded; no global frame is frozen. This is experimental teacher-forced native
context, not a supported or guaranteed joint posterior. Multi-frame clean-prefix
conditioning extends the official TI2V first-frame mechanism and is untested.
"""
    if (not isinstance(latent, torch.Tensor) or latent.ndim != 4 or latent.shape[0] != 48
            or any(size < 1 for size in latent.shape[1:]) or latent.shape[2] % 2 or latent.shape[3] % 2):
        raise ValueError('Require a native 48-channel CTHW latent with positive, even spatial dimensions')
    if not latent.is_floating_point() or not bool(torch.isfinite(latent).all()):
        raise ValueError('Require a finite floating-point native latent')
    if (isinstance(sigma, torch.Tensor) and (sigma.numel() != 1 or not sigma.is_floating_point())
            or not isinstance(sigma, torch.Tensor) and type(sigma) not in (float, int)):
        raise ValueError('Causal clean forecast requires one finite sigma in (0,1]')
    sigma = float(sigma)
    if not math.isfinite(sigma) or not 0 < sigma <= 1:
        raise ValueError('Causal clean forecast requires one finite sigma in (0,1]')
    plan = causal_window_plan(latent.shape[1], latent_frames, stride)
    velocity = torch.empty_like(latent, dtype=torch.float32)
    clean = torch.empty_like(latent, dtype=torch.float32)
    for index, item in enumerate(plan):
        start, stop, owned = item['start'], item['stop'], item['owned_start']
        prefix = item['known_prefix_frames']
        known = clean[:, start:owned].clone() if prefix else None
        window = latent[:, start:stop].clone()
        proposed = predict(window, index, known)
        if (not isinstance(proposed, torch.Tensor) or proposed.shape != window.shape
                or proposed.device != latent.device or not proposed.is_floating_point()
                or not bool(torch.isfinite(proposed).all())):
            raise ValueError('Each causal predictor must return a finite, same-device velocity with the native window shape')
        velocity[:, owned:stop] = proposed[:, prefix:].float()
        clean[:, owned:stop] = latent[:, owned:stop].float() - sigma * velocity[:, owned:stop]
        if not bool(torch.isfinite(clean[:, owned:stop]).all()):
            raise ValueError('Causal clean forecast became nonfinite')
    return velocity
