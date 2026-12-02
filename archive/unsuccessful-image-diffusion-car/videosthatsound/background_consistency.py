"""Overlap consensus of current clean latent predictions outside moving objects.

The consensus is recomputed during sampling from the shared generation itself.
It is not a supplied audio target, and it is never a final pixel projection.
"""
import torch


def background_consensus(clean,foreground,stride,strength):
    if clean.ndim!=4 or foreground.shape!=(len(clean),1,*clean.shape[-2:]):raise ValueError('Expected F,C,H,W and F,1,H,W')
    if not 0<=strength<=1 or not 0<stride<clean.shape[-1]:raise ValueError('Invalid relaxation or stride')
    count,channels,height,width=clean.shape;length=width+(count-1)*stride
    background=(1-foreground.float()).clamp(0,1)
    taper=torch.hann_window(width,periodic=False,device=clean.device).clamp_min(.05)
    weights=background*taper[None,None,None]
    common=torch.zeros(channels,height,length,device=clean.device);coverage=torch.zeros(1,height,length,device=clean.device)
    for k in range(count):
        start=k*stride;common[:,:,start:start+width]+=clean[k].float()*weights[k]
        coverage[:,:,start:start+width]+=weights[k]
    common=common/coverage.clamp_min(1e-8)
    target=torch.stack([common[:,:,k*stride:k*stride+width] for k in range(count)])
    updated=clean.float()+strength*background*(target-clean.float())
    denom=(weights.sum()*channels).clamp_min(1e-8)
    before=float(((clean.float()-target).square()*weights).sum()/denom)
    after=float(((updated-target).square()*weights).sum()/denom)
    return updated.to(clean.dtype),{'target':'current generation, aligned in absolute audio time; moving foreground downweighted',
        'strength':strength,'loss_before':before,'loss_after':after,'foreground_max_update':float(((updated-clean.float())*foreground.eq(1)).abs().max())}
