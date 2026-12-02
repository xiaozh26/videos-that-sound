"""CPU contracts for windowed flow prediction over one unchanged Wan latent."""
from copy import deepcopy
import json

import pytest
import torch

from videosthatsound.temporal_window import (
    window_starts, validate_temporal_window, temporal_window_weights,
    fuse_window_velocities,
)
from videosthatsound import ROOT
from videosthatsound.gray_time_wan_native import validate_config


def _config(**changes):
    config = {'latent_frames': 32, 'stride': 16,
              'prompts': ['Approach.', 'Turn.', 'Continue away.']}
    config.update(changes)
    return config


def test_native_length_windows_include_both_ends_and_cover_irregular_tail():
    assert window_starts(64, 32, 16) == [0, 16, 32]
    assert window_starts(70, 32, 16) == [0, 16, 32, 38]
    assert window_starts(32, 32, 16) == [0]
    assert window_starts(8, 4, 4) == [0, 4]


@pytest.mark.parametrize('total,window,stride', [(64,32,16), (70,32,16), (17,8,5), (32,32,16)])
def test_positive_weights_form_partition_of_unity_on_every_native_time(total,window,stride):
    starts, weights = temporal_window_weights(total,window,stride,device='cpu')
    assert starts == window_starts(total,window,stride)
    assert weights.shape == (len(starts),window)
    assert weights.dtype == torch.float32 and weights.device.type == 'cpu'
    assert torch.isfinite(weights).all() and (weights > 0).all()
    coverage = torch.zeros(total,dtype=torch.float32)
    for start, weight in zip(starts,weights):
        coverage[start:start+window] += weight
    torch.testing.assert_close(coverage,torch.ones_like(coverage),atol=1e-7,rtol=0)


def test_single_window_returns_exact_prediction_once_without_rng_or_input_changes():
    generator = torch.Generator().manual_seed(72)
    latent = torch.randn((48,32,2,4),generator=generator)
    expected = torch.randn(latent.shape,generator=generator)
    initial = latent.clone(); rng = torch.get_rng_state().clone(); calls = []

    def predict(window,index):
        calls.append(index)
        assert torch.equal(window,initial)
        return expected

    actual = fuse_window_velocities(latent,predict,latent_frames=32,stride=16)
    assert calls == [0] and torch.equal(actual,expected)
    assert torch.equal(latent,initial) and torch.equal(torch.get_rng_state(),rng)


def test_identical_global_pointwise_predictions_reconstruct_across_overlap():
    latent = torch.randn((48,70,2,4),generator=torch.Generator().manual_seed(26))
    expected = .5*latent + .125
    actual = fuse_window_velocities(latent,lambda window,index: .5*window+.125,
                                   latent_frames=32,stride=16)
    assert actual.shape == latent.shape and actual.dtype == torch.float32
    torch.testing.assert_close(actual,expected,atol=3e-7,rtol=1e-6)


def test_distinct_phase_velocities_blend_with_positive_triangular_overlap():
    # Two overlapping middle positions have ratios 2:1 and 1:2. This oracle
    # does not use the helper's own returned weights to compute the answer.
    latent = torch.zeros(48,8,2,2)
    phases = [2.,6.,10.]
    actual = fuse_window_velocities(latent,lambda window,index: torch.full_like(window,phases[index]),
                                   latent_frames=4,stride=2)
    expected = torch.tensor([2.,2.,10/3,14/3,22/3,26/3,10.,10.])
    expected = expected[None,:,None,None].expand_as(actual)
    torch.testing.assert_close(actual,expected,atol=1e-6,rtol=0)


def test_every_phase_reads_original_global_latent_before_any_update():
    latent = torch.arange(48*8*2*2,dtype=torch.float32).reshape(48,8,2,2)/100
    original = latent.clone(); starts = [0,2,4]; seen = []

    def predict(window,index):
        # A large first forecast must not become the second phase's input.
        assert torch.equal(latent,original)
        assert torch.equal(window,original[:,starts[index]:starts[index]+4])
        seen.append(index)
        return torch.full_like(window,1000.+index)

    result = fuse_window_velocities(latent,predict,latent_frames=4,stride=2)
    assert seen == [0,1,2] and torch.equal(latent,original)
    assert result.shape == original.shape and result.min() >= 1000


def test_window_config_checks_phase_count_without_mutating_source():
    config = _config(); before = deepcopy(config)
    result = validate_temporal_window(config,64)
    assert config == before
    assert result['starts'] == [0,16,32]
    assert result['prompts'] == before['prompts']
    assert result['latent_frames'] == 32 and result['stride'] == 16


def test_sampler_validates_opt_in_windows_without_changing_the_audio_interval():
    config = json.loads((ROOT/'configs/tiger.json').read_text())
    config['frames'] = 253
    before = deepcopy(config)
    plain_layout, plain_audio = validate_config(config)
    config['video_temporal_window'] = _config()
    window_layout, window_audio = validate_config(config)
    assert window_layout == plain_layout and window_audio == plain_audio == 1012
    assert {key:value for key,value in config.items() if key != 'video_temporal_window'} == before
    config['video_temporal_window']['prompts'].pop()
    with pytest.raises(ValueError,match='prompt count'):
        validate_config(config)


@pytest.mark.parametrize('total,window,stride', [
    (0,4,2), (8,0,2), (8,4,0), (-1,4,2), (8,-4,2), (8,4,-2),
    (8,9,2), (8,4,5), (8,4,True), (True,1,1), (8,True,1),
    (8.,4,2), (8,4.,2), (8,4,2.),
])
def test_invalid_windows_reject_missing_coverage_and_noninteger_parameters(total,window,stride):
    with pytest.raises((TypeError,ValueError)):
        window_starts(total,window,stride)


@pytest.mark.parametrize('config', [
    None, [], {},
    {'latent_frames':32,'stride':16},
    _config(prompts=['Only one phase.']),
    _config(prompts=['First.','Second.','Third.','Extra.']),
    _config(prompts='A string is not a phase list.'),
    _config(prompts=['First.','', 'Third.']),
    _config(prompts=['First.','  ', 'Third.']),
    _config(prompts=['First.',None,'Third.']),
    _config(prompts=['First.',7,'Third.']),
    _config(unrecognized=True),
    _config(stride=33), _config(latent_frames=65),
])
def test_invalid_config_rejects_wrong_prompt_count_types_and_unknown_keys(config):
    with pytest.raises((TypeError,ValueError)):
        validate_temporal_window(config,64)


@pytest.mark.parametrize('shape', [(48,8,2), (1,48,8,2,2), (4,8,2,2),
                                  (48,0,2,2), (48,8,3,2), (48,8,2,3), (48,8,0,2)])
def test_non_native_latent_shape_fails_before_predictor(shape):
    def unexpected(window,index):pytest.fail('Invalid geometry reached the predictor')
    with pytest.raises((TypeError,ValueError)):
        fuse_window_velocities(torch.zeros(shape),unexpected,latent_frames=4,stride=2)


@pytest.mark.parametrize('value', [float('nan'),float('inf'),-float('inf')])
def test_nonfinite_latent_fails_before_predictor(value):
    latent = torch.zeros(48,8,2,2); latent[0,0,0,0] = value
    def unexpected(window,index):pytest.fail('Nonfinite input reached the predictor')
    with pytest.raises((TypeError,ValueError)):
        fuse_window_velocities(latent,unexpected,latent_frames=4,stride=2)


def test_integer_latent_is_not_silently_reinterpreted():
    with pytest.raises((TypeError,ValueError)):
        fuse_window_velocities(torch.zeros(48,8,2,2,dtype=torch.int32),
                               lambda window,index: window,latent_frames=4,stride=2)


@pytest.mark.parametrize('kind', ['wrong_time','wrong_channels','integer','nan','inf','not_tensor'])
def test_invalid_prediction_cannot_silently_broadcast_or_poison_global_velocity(kind):
    def predict(window,index):
        if kind == 'wrong_time':return window[:,:1]
        if kind == 'wrong_channels':return window[:1]
        if kind == 'integer':return window.to(torch.int32)
        if kind == 'not_tensor':return None
        result = window.clone(); result[0,0,0,0] = float(kind)
        return result
    with pytest.raises((TypeError,ValueError)):
        fuse_window_velocities(torch.zeros(48,8,2,2),predict,latent_frames=4,stride=2)
