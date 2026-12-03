"""CPU algebra/shape tests for the live native speech diffusion state."""
import math
from types import SimpleNamespace

import pytest
import torch

from videosthatsound.gradtts_expert import (coefficients, times_for_flow,
    clean_from_score, score_with_clean_delta, ode_step, fit_durations, GradTTSExpert)


def test_known_forward_noise_recovers_clean_mel_and_requested_correction():
    generator = torch.Generator().manual_seed(71)
    clean = torch.randn((2, 80, 12), generator=generator, dtype=torch.float64)
    mean = torch.randn(clean.shape, generator=generator, dtype=torch.float64)
    noise = torch.randn(clean.shape, generator=generator, dtype=torch.float64)
    t = torch.tensor([.2, .7], dtype=torch.float64)
    a, variance = coefficients(t[:, None, None])
    state = a*clean+(1-a)*mean+variance.sqrt()*noise
    score = -noise/variance.sqrt()
    torch.testing.assert_close(clean_from_score(state, mean, score, t), clean, atol=2e-14, rtol=2e-14)
    delta = torch.full_like(clean, .3)
    corrected = score_with_clean_delta(score, delta, t)
    torch.testing.assert_close(clean_from_score(state, mean, corrected, t), clean+delta, atol=2e-14, rtol=2e-14)


def test_flow_alignment_matches_signal_noise_ratio_and_trained_limits():
    sigma = torch.tensor([1., .999, .8, .5, .2, 0.], dtype=torch.float64)
    time = times_for_flow(sigma)
    a, _ = coefficients(time)
    expected = (1-sigma).square()/((1-sigma).square()+sigma.square())
    expected = expected.clamp_min(math.exp(-10.025))
    torch.testing.assert_close(a.square(), expected)
    assert time[0] == 1 and time[-1] == 0
    assert (time[1:] <= time[:-1]).all()


def test_ode_matches_published_deterministic_update_and_keeps_padding_zero():
    state = torch.arange(12, dtype=torch.float32).reshape(1, 3, 4)/10
    mean = torch.ones_like(state)*.3; score = state*-.2
    mask = torch.tensor([[[1., 1., 1., 0.]]])
    t = torch.tensor([.43]); dt = 1/50
    original = state.clone()
    beta = .05+(20-.05)*t.unsqueeze(-1).unsqueeze(-1)
    change = .5*(mean-state-score); change = change*beta*dt
    expected = (state-change)*mask
    assert torch.equal(ode_step(state, mean, score, t, dt, mask), expected)
    assert torch.equal(state, original)
    assert torch.count_nonzero(expected[:, :, -1]) == 0


def test_scaled_durations_use_original_forward_rule_not_a_new_aligner():
    weights = torch.tensor([[[1.2, 2.8, 4.1, 0.]]])
    mask = torch.tensor([[[1., 1., 1., 0.]]])
    durations = fit_durations(weights, mask, 20)
    expected = torch.ceil(weights)*mask*((20+.25)/10)
    assert torch.equal(durations, expected)
    assert int(durations.sum()) == 20
    assert durations[0, 0, -1] == 0


def test_seeded_initial_noise_preserves_official_noncontiguous_layout_and_caller_rng():
    mean = torch.zeros(1, 12, 80).transpose(1, 2)
    condition = SimpleNamespace(mean=mean, mask=torch.ones(1, 1, 12))
    expert = object.__new__(GradTTSExpert); expert.device = torch.device('cpu')
    before = torch.random.get_rng_state().clone()
    state, noise = expert.initial_state(condition, seed=37, temperature=1.5)
    assert torch.equal(torch.random.get_rng_state(), before)
    with torch.random.fork_rng():
        torch.manual_seed(37)
        official_noise = torch.randn_like(mean)
    assert torch.equal(noise, official_noise)
    assert torch.equal(state, (mean+official_noise/1.5)*condition.mask)


@pytest.mark.parametrize('bad', [-1., 1.01, float('nan'), float('inf')])
def test_invalid_time_fails(bad):
    with pytest.raises(ValueError): coefficients(torch.tensor(bad))


@pytest.mark.parametrize('bad', [True, 0, -1, 2.5, 2])
def test_invalid_or_too_short_target_length_fails(bad):
    with pytest.raises(ValueError): fit_durations(torch.ones(1, 1, 3), torch.ones(1, 1, 3), bad)


def test_wrong_geometry_zero_noise_correction_and_increasing_schedule_fail():
    x = torch.ones(1, 80, 4)
    with pytest.raises(ValueError): clean_from_score(x, x[:, :, :3], x, .5)
    with pytest.raises(ValueError): score_with_clean_delta(x, x, 0.)
    with pytest.raises(ValueError): times_for_flow(torch.tensor([.5, .8, 0.]))
    with pytest.raises(ValueError): ode_step(x, x, x, .5, -.1, torch.ones(1, 1, 4))
