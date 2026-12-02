"""CPU contracts for a fixed native RGB prefix in the whole-video proposal.

Production native RGB is float32. These tests preserve that exact pixel base;
they do not treat the proposal as a final export or claim perceptual quality.
"""
import numpy as np
import pytest
import torch

from videosthatsound.gray_time_adapter import GrayTimeLayout, readout_numpy
from videosthatsound.gray_time_native_view import project_native_rgb, readout_native_rgb


def sample_rgb(frames=3):
    generator = torch.Generator().manual_seed(180)
    return .25 + .25 * torch.rand((frames, 512, 16, 3), generator=generator)


def decoder_spectrum(rgb, layout):
    """Independent area arithmetic plus the NumPy/SciPy canonical decoder."""
    values = rgb.detach().cpu().numpy().astype(np.float64)
    area_rgb = values.reshape(layout.frames, 256, 2, 8, 2, 3).mean(axis=(2, 4))
    return readout_numpy(area_rgb.mean(axis=-1), layout).astype(np.float64)


def test_explicit_zero_prefix_preserves_the_existing_default_result():
    layout = GrayTimeLayout(frames=3, width=8, fps=25)
    rgb = sample_rgb()
    target = torch.full((256, 12), .55, dtype=torch.float64)
    original, rng = rgb.clone(), torch.get_rng_state().clone()
    default, default_report = project_native_rgb(rgb, target, layout, steps=3, max_rms=.1)
    explicit, explicit_report = project_native_rgb(
        rgb, target, layout, steps=3, max_rms=.1, fixed_prefix_frames=0)
    assert torch.equal(default, explicit)
    assert default_report == explicit_report
    assert torch.equal(rgb, original)
    assert torch.equal(torch.get_rng_state(), rng)


@pytest.mark.parametrize('prefix_frames', [1, 2])
def test_only_free_suffix_changes_and_the_true_global_objective_descends(prefix_frames):
    layout = GrayTimeLayout(frames=3, width=8, fps=25)
    rgb = sample_rgb().requires_grad_()
    original, rng = rgb.detach().clone(), torch.get_rng_state().clone()
    desired_rgb = original.clone()
    desired_rgb[prefix_frames:] += .12
    target = readout_native_rgb(desired_rgb, layout).detach()
    proposal, report = project_native_rgb(
        rgb, target, layout, steps=6, max_rms=.15, regularization=0,
        fixed_prefix_frames=prefix_frames)
    assert proposal.dtype == torch.float32 and proposal.shape == rgb.shape
    assert torch.equal(proposal[:prefix_frames], original[:prefix_frames])
    assert torch.count_nonzero(proposal[prefix_frames:] - original[prefix_frames:]) > 0
    assert torch.equal(rgb.detach(), original) and rgb.grad is None
    assert torch.equal(torch.get_rng_state(), rng)
    assert 0 <= float(proposal.min()) <= float(proposal.max()) <= 1
    assert float((proposal - original).square().mean().sqrt()) <= .1500002
    assert report['steps_accepted'] > 0
    assert report['final_spectral_mse'] < report['initial_spectral_mse']
    expected_initial = np.mean((decoder_spectrum(original, layout) - target.numpy()) ** 2)
    expected_final = np.mean((decoder_spectrum(proposal, layout) - target.numpy()) ** 2)
    assert report['initial_spectral_mse'] == pytest.approx(expected_initial, abs=2e-9)
    assert report['final_spectral_mse'] == pytest.approx(expected_final, abs=2e-9)


def test_nonzero_prefix_gradient_cannot_move_fixed_pixels():
    layout = GrayTimeLayout(frames=3, width=8, fps=25)
    rgb = torch.full((3, 512, 16, 3), .3)
    target = torch.full((256, 12), .5, dtype=torch.float64)
    free, _ = project_native_rgb(rgb, target, layout, steps=2, max_rms=.1, regularization=0)
    constrained, _ = project_native_rgb(
        rgb, target, layout, steps=2, max_rms=.1, regularization=0, fixed_prefix_frames=2)
    # The unconstrained objective actively wants to change these pixels.
    assert torch.count_nonzero(free[:2] - rgb[:2]) > 0
    assert torch.equal(constrained[:2], rgb[:2])
    assert torch.count_nonzero(constrained[2:] - rgb[2:]) > 0


def test_fixed_prefix_still_influences_the_free_suffix_through_one_global_fir():
    layout = GrayTimeLayout(frames=4, width=8, fps=25)
    low = torch.full((4, 512, 16, 3), .5)
    high = low.clone()
    low[:2], high[:2] = .2, .8
    target = torch.full((256, 16), .5, dtype=torch.float64)
    # A wrongly cropped, independently decoded suffix has no error to correct.
    suffix_layout = GrayTimeLayout(frames=2, width=8, fps=25)
    assert float((readout_native_rgb(low[2:], suffix_layout) - .5).abs().max()) < 1e-12
    outputs = []
    for rgb in (low, high):
        result, report = project_native_rgb(
            rgb, target, layout, steps=1, max_rms=.04, regularization=0,
            fixed_prefix_frames=2)
        assert torch.equal(result[:2], rgb[:2])
        assert report['final_spectral_mse'] < report['initial_spectral_mse']
        outputs.append(result[2:])
    # Changing only the immutable prefix changes the free correction because
    # the FIR spans their boundary; the whole canvas remains in the objective.
    assert float(outputs[0].mean()) > .5
    assert float(outputs[1].mean()) < .5
    assert not torch.equal(outputs[0], outputs[1])


@pytest.mark.parametrize('invalid', [True, False, -1, 3, 4, .5, 1.0, None, '1', torch.tensor(1)])
def test_invalid_prefix_counts_rejected(invalid):
    layout = GrayTimeLayout(frames=3, width=8, fps=25)
    with pytest.raises(ValueError):
        project_native_rgb(sample_rgb(), torch.full((256, 12), .5), layout,
                           steps=1, fixed_prefix_frames=invalid)


def test_one_frame_video_allows_only_the_unconstrained_default():
    layout = GrayTimeLayout(frames=1, width=8, fps=25)
    rgb = sample_rgb(frames=1)
    target = torch.full((256, 4), .5)
    proposal, _ = project_native_rgb(rgb, target, layout, steps=1, fixed_prefix_frames=0)
    assert proposal.shape == rgb.shape
    with pytest.raises(ValueError):
        project_native_rgb(rgb, target, layout, steps=1, fixed_prefix_frames=1)
