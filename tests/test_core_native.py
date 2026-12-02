import json

import numpy as np
import pytest
import torch

from videosthatsound.gray_time_adapter import GrayTimeLayout, readout_numpy
from videosthatsound.gray_time_native_view import (
    native_rgb_view, native_gray_view, readout_native_rgb, project_native_rgb,
)


def test_native_area_then_gray_matches_numpy_and_canonical_decoder():
    layout = GrayTimeLayout(frames=3, width=8, fps=25)
    values = np.random.default_rng(13).random((3,512,16,3), dtype=np.float32)
    expected_rgb = values.astype(np.float64).reshape(3,256,2,8,2,3).mean(axis=(2,4))
    expected_gray = expected_rgb.mean(-1)
    rgb = torch.from_numpy(values)
    for batch in (1,2,4):
        np.testing.assert_allclose(native_rgb_view(rgb,layout,frame_batch=batch).numpy(),expected_rgb,atol=2e-16,rtol=0)
        np.testing.assert_allclose(native_gray_view(rgb,layout,frame_batch=batch).numpy(),expected_gray,atol=2e-16,rtol=0)
    actual = readout_native_rgb(rgb,layout)
    np.testing.assert_allclose(actual.numpy().astype(np.float32), readout_numpy(expected_gray,layout),atol=0,rtol=0)


def test_area_adjoint_distributes_equally_across_exact_twelve_native_values():
    layout = GrayTimeLayout(frames=1, width=8, fps=25)
    rgb = torch.full((1,512,16,3),.4,dtype=torch.float64,requires_grad=True)
    value = native_gray_view(rgb,layout)[0,37,3]
    gradient, = torch.autograd.grad(value,rgb)
    expected = torch.zeros_like(rgb); expected[0,74:76,6:8,:] = 1/12
    torch.testing.assert_close(gradient,expected,atol=0,rtol=0)


def test_full_readout_gradient_matches_native_directional_difference():
    layout = GrayTimeLayout(frames=2,width=8,fps=25)
    generator = torch.Generator().manual_seed(91)
    rgb = (.2+.6*torch.rand((2,512,16,3),generator=generator,dtype=torch.float64)).requires_grad_()
    direction = torch.randn(rgb.shape,generator=generator,dtype=torch.float64)
    target = torch.rand((256,8),generator=generator,dtype=torch.float64)
    loss = (readout_native_rgb(rgb,layout)-target).square().mean()
    gradient, = torch.autograd.grad(loss,rgb)
    epsilon = 1e-5
    plus = (readout_native_rgb(rgb.detach()+epsilon*direction,layout)-target).square().mean()
    minus = (readout_native_rgb(rgb.detach()-epsilon*direction,layout)-target).square().mean()
    torch.testing.assert_close((gradient*direction).sum(),(plus-minus)/(2*epsilon),atol=2e-12,rtol=1e-7)


def test_native_proposal_descends_with_bounds_and_no_input_or_rng_mutation():
    layout = GrayTimeLayout(frames=2,width=8,fps=25)
    rgb = torch.full((2,512,16,3),.35,dtype=torch.float32)
    rgb[...,0] = .25; rgb[...,2] = .45
    original = rgb.clone(); rng = torch.get_rng_state().clone()
    target = torch.full((256,8),.45,dtype=torch.float64)
    with torch.inference_mode():
        native_rgb_view(rgb,layout)  # Exercise inference-to-gradient transition.
        proposal, report = project_native_rgb(rgb,target,layout,steps=6,max_rms=.15)
    assert proposal.dtype == torch.float32 and proposal.shape == rgb.shape
    assert torch.equal(rgb,original) and torch.equal(torch.get_rng_state(),rng)
    assert 0 <= float(proposal.min()) <= float(proposal.max()) <= 1
    assert report['pixel_delta_rms'] <= .1500002
    assert report['final_spectral_mse'] < .1*report['initial_spectral_mse']
    actual_error = (readout_native_rgb(proposal,layout)-target).square().mean()
    assert float(actual_error) == report['final_spectral_mse']
    assert report['full_native_rgb_variable_optimized'] and not report['terminal_export_operation']
    json.dumps(report,allow_nan=False)


def test_invalid_native_geometry_and_values_rejected_without_resize_or_clamp():
    layout = GrayTimeLayout(frames=1,width=8,fps=25)
    with pytest.raises(ValueError,match='twice'):
        native_rgb_view(torch.zeros(1,256,8,3),layout)
    with pytest.raises(ValueError,match='normalized'):
        native_rgb_view(torch.full((1,512,16,3),1.01),layout)
    with pytest.raises(ValueError,match='batch'):
        native_rgb_view(torch.zeros(1,512,16,3),layout,frame_batch=5)
