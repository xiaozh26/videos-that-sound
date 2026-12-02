"""CPU contracts for temporary clean prefixes; no models or GPUs are loaded."""
from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from videosthatsound.temporal_window import (
    causal_window_plan, causal_window_velocities, validate_temporal_window,
)
from videosthatsound.wan_native import NativeWan22, condition_known_prefix, flow_euler_step


@pytest.mark.parametrize('total,starts,prefixes,bounds', [
    (64,[0,16,32],[0,16,16],[(0,32),(32,48),(48,64)]),
    (65,[0,16,32,33],[0,16,16,31],[(0,32),(32,48),(48,64),(64,65)]),
    (33,[0,1],[0,31],[(0,32),(32,33)]),
    (32,[0],[0],[(0,32)]),
])
def test_causal_ownership_covers_once_including_short_final_suffix(total,starts,prefixes,bounds):
    plan = causal_window_plan(total,32,16)
    assert [p['start'] for p in plan] == starts
    assert [p['known_prefix_frames'] for p in plan] == prefixes
    assert [(p['owned_start'],p['owned_stop']) for p in plan] == bounds
    coverage = torch.zeros(total,dtype=torch.int32)
    for p in plan:
        coverage[p['owned_start']:p['owned_stop']] += 1
    assert torch.equal(coverage,torch.ones_like(coverage))


def test_prefix_is_current_step_owned_clean_forecast_and_prefix_predictions_are_discarded():
    latent = torch.arange(48*9*2*4,dtype=torch.float32).reshape(48,9,2,4)/100
    original = latent.clone(); sigma = .25; seen = []
    # Irregular final window has a prefix spanning two earlier owners.
    starts = [0,2,4,5]; prefix_lengths = [0,2,2,3]
    oracle_velocity = torch.tensor([2,2,2,2,4,4,6,6,8],dtype=torch.float32)
    oracle_velocity = oracle_velocity[None,:,None,None].expand_as(latent)

    def predict(window,index,known):
        start=starts[index]; prefix=prefix_lengths[index]
        assert torch.equal(latent,original)
        assert torch.equal(window,original[:,start:start+4])
        if prefix:
            expected=original[:,start:start+prefix]-sigma*oracle_velocity[:,start:start+prefix]
            torch.testing.assert_close(known,expected,atol=0,rtol=0)
            known.fill_(1234)  # Must not change the helper's clean cache.
        else:
            assert known is None
        window.fill_(-999)  # The callback cannot corrupt the global input.
        result=torch.full_like(window,float(2+2*index))
        result[:,:prefix]=9876  # Must never become a global velocity.
        seen.append(index)
        return result

    result=causal_window_velocities(latent,predict,sigma,latent_frames=4,stride=2)
    assert seen == [0,1,2,3]
    assert torch.equal(result,oracle_velocity) and torch.equal(latent,original)


@pytest.mark.parametrize('total,window,stride',[(8,4,2),(9,4,2),(32,32,16),(65,32,16)])
def test_constant_velocity_field_is_exact_without_rng_changes(total,window,stride):
    latent=torch.randn(48,total,2,4,generator=torch.Generator().manual_seed(19))
    original=latent.clone(); rng=torch.get_rng_state().clone()
    result=causal_window_velocities(latent,lambda w,i,k: torch.full_like(w,1.75),.5,
                                    latent_frames=window,stride=stride)
    assert torch.equal(result,torch.full_like(latent,1.75))
    assert torch.equal(latent,original) and torch.equal(torch.get_rng_state(),rng)


def test_clean_context_is_recomputed_each_step_and_no_global_prefix_is_frozen():
    latent=torch.zeros(48,8,2,2)
    first=causal_window_velocities(latent,lambda w,i,k: torch.full_like(w,2),.5,latent_frames=4,stride=2)
    # The global Euler update changes every owned frame, including all overlaps.
    next_latent=flow_euler_step(latent,first,.5,.25)
    assert torch.equal(next_latent,torch.full_like(latent,-.5))
    seen=[]
    def second(window,index,known):
        if known is not None:
            assert torch.equal(known,torch.full_like(known,-1.25))
        seen.append(index)
        return torch.full_like(window,3)
    result=causal_window_velocities(next_latent,second,.25,latent_frames=4,stride=2)
    assert seen == [0,1,2] and torch.equal(result,torch.full_like(latent,3))


@pytest.mark.parametrize('prefix_frames',[1,16,31])
def test_known_prefix_uses_native_patch_token_geometry_without_mutating_inputs(prefix_frames):
    latent=torch.randn(48,32,32,56,generator=torch.Generator().manual_seed(11))
    prefix=torch.full((48,prefix_frames,32,56),.25)
    original=latent.clone(); before=prefix.clone()
    conditioned,times=condition_known_prefix(latent,500.,prefix)
    assert conditioned.data_ptr()!=latent.data_ptr()
    assert torch.equal(conditioned[:,:prefix_frames],prefix)
    assert torch.equal(conditioned[:,prefix_frames:],latent[:,prefix_frames:])
    assert times.shape == (1,14336) and times.dtype == torch.float32
    assert torch.count_nonzero(times[:,:prefix_frames*448]) == 0
    assert torch.equal(times[:,prefix_frames*448:],torch.full_like(times[:,prefix_frames*448:],500))
    assert torch.equal(latent,original) and torch.equal(prefix,before)


@pytest.mark.parametrize('with_prefix',[False,True])
def test_native_cfg_passes_share_conditioning_and_default_path_is_unchanged(monkeypatch,with_prefix):
    monkeypatch.setattr(torch,'autocast',lambda *a,**k: nullcontext())
    latent=torch.arange(48*4*2*4,dtype=torch.float32).reshape(48,4,2,4)
    original=latent.clone(); known=torch.full((48,2,2,4),.125) if with_prefix else None
    calls=[]; positive=['positive']; negative=['negative']
    def model(inputs,*,t,context,seq_len):
        calls.append((inputs[0].clone(),t.clone(),context,seq_len,inputs[0].data_ptr()))
        return [torch.full_like(inputs[0],5 if context==positive else 2)]
    instance=object.__new__(NativeWan22)
    instance.pipeline=SimpleNamespace(model=model); instance.dtype=torch.bfloat16
    result=instance.predict_velocity(latent,500,positive,negative,guidance_scale=5,known_prefix=known)
    assert torch.equal(result,torch.full_like(latent,17)) and len(calls)==2
    assert calls[0][3]==8 and calls[0][4]==calls[1][4]
    assert torch.equal(calls[0][0],calls[1][0]) and torch.equal(calls[0][1],calls[1][1])
    if with_prefix:
        assert torch.equal(calls[0][0][:,:2],known)
        assert torch.equal(calls[0][1],torch.tensor([[0.,0.,0.,0.,500.,500.,500.,500.]]))
        assert calls[0][4]!=latent.data_ptr()
    else:
        assert torch.equal(calls[0][0],latent) and calls[0][4]==latent.data_ptr()
        assert torch.equal(calls[0][1],torch.full((1,8),500.))
    assert torch.equal(latent,original)


def test_optional_mode_validation_preserves_the_omitted_default():
    config={'latent_frames':32,'stride':16,'prompts':['a','b','c']}; original=deepcopy(config)
    plain=validate_temporal_window(config,64)
    assert 'mode' not in plain and config==original
    for mode in ('blend','causal_overlap'):
        result=validate_temporal_window({**config,'mode':mode},64)
        assert result['mode']==mode and result['starts']==[0,16,32]


@pytest.mark.parametrize('mode',[None,False,True,'','causal','unknown',[],{}])
def test_unknown_modes_are_rejected(mode):
    with pytest.raises(ValueError,match='mode'):
        validate_temporal_window({'latent_frames':32,'stride':16,'prompts':['a','b','c'],'mode':mode},64)


@pytest.mark.parametrize('total,window,stride',[(8,4,4),(8,4,5),(3,4,2),(8,4,0),(8,4,True),(8,4,2.5)])
def test_causal_geometry_rejects_gaps_empty_overlap_and_invalid_parameters(total,window,stride):
    with pytest.raises(ValueError):causal_window_plan(total,window,stride)


@pytest.mark.parametrize('sigma',[0.,-1.,1.1,float('nan'),float('inf'),True,None,'0.5',torch.ones(2),torch.tensor(True)])
def test_invalid_sigma_rejected_before_prediction(sigma):
    def never(*args):pytest.fail('Invalid sigma reached the model')
    with pytest.raises(ValueError):causal_window_velocities(torch.zeros(48,8,2,2),never,sigma,latent_frames=4,stride=2)


@pytest.mark.parametrize('kind',['empty','all_known','too_long','channels','space','batch','integer','nan','device','none'])
def test_invalid_known_prefix_is_rejected(kind):
    latent=torch.zeros(48,4,2,4); prefix=torch.zeros(48,2,2,4)
    if kind=='empty':prefix=prefix[:,:0]
    elif kind=='all_known':prefix=torch.zeros_like(latent)
    elif kind=='too_long':prefix=torch.zeros(48,5,2,4)
    elif kind=='channels':prefix=prefix[:1]
    elif kind=='space':prefix=prefix[:,:,:,:2]
    elif kind=='batch':prefix=prefix[None]
    elif kind=='integer':prefix=prefix.to(torch.int32)
    elif kind=='nan':prefix[0,0,0,0]=float('nan')
    elif kind=='device':prefix=torch.empty(prefix.shape,device='meta')
    elif kind=='none':prefix=None
    with pytest.raises(ValueError):condition_known_prefix(latent,500,prefix)


@pytest.mark.parametrize('timestep',[0,-1,1001,float('nan'),float('inf'),torch.ones(2),True,torch.tensor(True)])
def test_invalid_known_prefix_time_rejected(timestep):
    with pytest.raises(ValueError):condition_known_prefix(torch.zeros(48,4,2,4),timestep,torch.zeros(48,2,2,4))


@pytest.mark.parametrize('kind',['wrong_shape','integer','nan','device','none'])
def test_invalid_causal_predictions_rejected(kind):
    def predict(window,index,known):
        if kind=='wrong_shape':return window[:,:1]
        if kind=='integer':return window.to(torch.int32)
        if kind=='device':return torch.empty(window.shape,device='meta')
        if kind=='none':return None
        return torch.full_like(window,float('nan'))
    with pytest.raises(ValueError):causal_window_velocities(torch.zeros(48,8,2,2),predict,.5,latent_frames=4,stride=2)
