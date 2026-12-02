"""Native Wan RGB -> declared 2x2 area view -> grayscale global time readout.

This fixed view matches ordinary 2x2 area reduction, then arithmetic RGB mean.
The optional proposal optimizes native RGB pixels DURING diffusion through that
exact readout. It is never an export operation or a replacement final frame.
Native optimization buffers stay float32; only bounded frame chunks and the
smaller canonical grayscale canvas use float64.
"""
import math

import torch

from .gray_time_adapter import GrayTimeLayout, readout_torch


def _validate_native(rgb, layout, frame_batch):
    if not isinstance(layout, GrayTimeLayout):
        raise ValueError('Require a declared canonical GrayTimeLayout')
    if not isinstance(rgb, torch.Tensor) or tuple(rgb.shape) != (layout.frames, 2*layout.height, 2*layout.width, 3):
        raise ValueError('Native RGB must be FHWC with exactly twice the canonical height and width')
    if not rgb.is_floating_point() or not bool(torch.isfinite(rgb).all()) or bool((rgb < 0).any()) or bool((rgb > 1).any()):
        raise ValueError('Native RGB must already be finite and normalized to [0,1]')
    if type(frame_batch) is not int or not 1 <= frame_batch <= 4:
        raise ValueError('Use a bounded native frame batch of 1 through 4')


def _area_chunks(rgb, layout, frame_batch):
    for part in rgb.split(frame_batch):
        # Preserve the explicit export ordering: spatial RGB area first, gray
        # channel mean second. No complete native float64 video is allocated.
        yield part.double().reshape(len(part), layout.height, 2, layout.width, 2, 3).mean(dim=(2, 4))


def native_rgb_view(rgb, layout, *, frame_batch=4):
    """Differentiable native FHWC -> canonical FHWC RGB float64, exact 2x2 area."""
    _validate_native(rgb, layout, frame_batch)
    return torch.cat(list(_area_chunks(rgb, layout, frame_batch)), dim=0)


def native_gray_view(rgb, layout, *, frame_batch=4):
    """Same area-then-gray formula, without retaining full canonical RGB."""
    _validate_native(rgb, layout, frame_batch)
    return torch.cat([part.mean(-1) for part in _area_chunks(rgb, layout, frame_batch)], dim=0)


def readout_native_rgb(rgb, layout, *, return_diagnostics=False, frame_batch=4):
    """Native RGB -> ordinary area/gray view -> existing exact global FIR R."""
    return readout_torch(native_gray_view(rgb, layout, frame_batch=frame_batch), layout,
                         return_diagnostics=return_diagnostics)


def _mean_square(value):
    # Float32 squares, float64 accumulation: no full-size double native buffer.
    return value.square().mean(dtype=torch.float64)


@torch.inference_mode(False)
@torch.enable_grad()
def project_native_rgb(rgb, target, layout, *, steps=12, max_rms=.25, attempts=6,
                       regularization=.002, frame_batch=4, fixed_prefix_frames=0):
    """True-gradient bounded proposal in the FULL native RGB variable space.

    Minimize mean((R(area2(gray RGB))-target)^2) plus native pixel regularization.
    Area/gray/FIR derivatives are real autograd derivatives; all 12 native RGB
    values contributing to a canonical gray pixel receive their adjoint weight.
    Backtracking requires spectral and regularized loss descent. The native RGB
    trust region and gamut hold, but exact target attainment is not promised.
    """
    _validate_native(rgb, layout, frame_batch)
    if type(fixed_prefix_frames) is not int or not 0 <= fixed_prefix_frames < layout.frames:
        raise ValueError('fixed_prefix_frames must be an integer from zero through frames-1')
    if type(steps) is not int or not 1 <= steps <= 24 or type(attempts) is not int or not 1 <= attempts <= 10:
        raise ValueError('Require bounded integer optimization/backtracking counts')
    if isinstance(max_rms, bool) or not math.isfinite(max_rms) or not 0 < max_rms <= 1:
        raise ValueError('Require native pixel RMS bound in (0,1]')
    if isinstance(regularization, bool) or not math.isfinite(regularization) or regularization < 0:
        raise ValueError('Require nonnegative finite native pixel regularization')
    desired = torch.as_tensor(target, device=rgb.device).detach().double().clone()
    if desired.shape != (layout.height, layout.target_cols) or not bool(torch.isfinite(desired).all()) or bool((desired < 0).any()) or bool((desired > 1).any()):
        raise ValueError('Require finite normalized target with declared 256,T shape')
    # clone also turns a possible inference tensor into a normal tensor. Native
    # x0 from the model is never modified and no hidden target is stored.
    base = rgb.detach().float().clone()
    current = base.clone()

    def evaluate(value):
        spectral = (readout_native_rgb(value, layout, frame_batch=frame_batch)-desired).square().mean()
        objective = spectral + regularization*_mean_square(value-base)
        return objective, spectral

    with torch.no_grad():
        initial_objective, initial_data = evaluate(base)
    history = []
    for iteration in range(steps):
        variable = current.detach().requires_grad_(True)
        objective, data = evaluate(variable)
        gradient, = torch.autograd.grad(objective, variable)
        if fixed_prefix_frames:
            gradient[:fixed_prefix_frames].zero_()
        gradient_rms = float(_mean_square(gradient).sqrt())
        if not math.isfinite(gradient_rms):
            raise FloatingPointError('Nonfinite native image gradient')
        if gradient_rms < 1e-18:
            break
        # Autograd does not retain this gradient; in-place normalization saves
        # one native-video-sized direction allocation.
        gradient.div_(gradient_rms)
        accepted = False
        trials = []
        with torch.no_grad():
            for attempt in range(attempts):
                amount = max_rms/(2**attempt)
                candidate = (current-amount*gradient).clamp_(0, 1)
                displacement = candidate-base
                distance = _mean_square(displacement).sqrt()
                if distance > max_rms:
                    candidate = base+displacement*(max_rms/float(distance))
                del displacement
                if fixed_prefix_frames:
                    candidate[:fixed_prefix_frames].copy_(base[:fixed_prefix_frames])
                candidate_objective, candidate_data = evaluate(candidate)
                trials.append({'step_rms_budget': amount, 'objective': float(candidate_objective),
                               'spectral_mse': float(candidate_data)})
                if candidate_objective < objective.detach() and candidate_data < data.detach():
                    current = candidate
                    accepted = True
                    break
        history.append({'iteration': iteration, 'gradient_rms': gradient_rms,
                        'accepted': accepted, 'trials': trials})
        del gradient, variable, objective, data
        if not accepted:
            break
    result = current.detach()
    with torch.no_grad():
        actual_spectrum, clamp_report = readout_native_rgb(result, layout,
            return_diagnostics=True, frame_batch=frame_batch)
        final_data = (actual_spectrum-desired).square().mean()
        pixel_rms = _mean_square(result-base).sqrt()
        if pixel_rms > max_rms+2e-7 or final_data > initial_data+1e-10:
            raise ArithmeticError('Native proposal violated trust region or true-readout descent')
    report = {
        'method': 'in_loop_native_rgb_true_area_gray_global_fir_gradient',
        'native_shape': list(rgb.shape), 'canonical_shape': [layout.frames, layout.height, layout.width, 3],
        'view': 'float64 2x2 spatial RGB area mean, then arithmetic RGB gray, then fixed global FIR',
        'native_state_and_gradient_dtype': 'float32', 'area_and_global_readout_dtype': 'float64',
        'native_frame_batch': frame_batch, 'full_native_float64_buffer_allocated': False,
        'steps_requested': steps, 'steps_attempted': len(history),
        'steps_accepted': sum(row['accepted'] for row in history), 'history': history,
        'initial_spectral_mse': float(initial_data), 'final_spectral_mse': float(final_data),
        'initial_spectral_rms': float(initial_data.sqrt()), 'final_spectral_rms': float(final_data.sqrt()),
        'pixel_delta_rms': float(pixel_rms), 'pixel_delta_rms_bound': max_rms,
        'regularization': regularization, 'final_filter_clamp': clamp_report,
        'proposal_min': float(result.min()), 'proposal_max': float(result.max()),
        'full_native_rgb_variable_optimized': True, 'uses_true_area_gray_fir_adjoint': True,
        'exact_target_agreement_guaranteed': False, 'model_weights_trained': False,
        'terminal_export_operation': False, 'external_media_or_spectrum_read': False,
    }
    if fixed_prefix_frames:
        if not torch.equal(result[:fixed_prefix_frames], base[:fixed_prefix_frames]):
            raise ArithmeticError('Native proposal changed its fixed RGB prefix')
        report.update(fixed_prefix_frames=fixed_prefix_frames,
            fixed_prefix_bitexact_to_float32_base=True, full_native_rgb_variable_optimized=False,
            variable_region='Only the native RGB suffix; objective still uses the full global FIR readout')
    return result, report
