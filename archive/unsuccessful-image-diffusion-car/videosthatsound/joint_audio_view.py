"""Project the current shared latent frames into an overlapping audio-time view.

This view is recomputed from the current noisy video state at every step; there
is no independent audio latent trajectory or completed target soundtrack.
"""
import torch


def project_audio_view(frames,foreground,stride,rho_foreground,rho_background):
    if frames.ndim!=4 or foreground.shape!=(len(frames),1,*frames.shape[-2:]):raise ValueError('Expected F,C,H,W and F,1,H,W')
    if not 0<stride<frames.shape[-1] or not 0<=rho_foreground<=1 or not 0<=rho_background<=1:raise ValueError('Invalid alignment or noise correlation')
    count,channels,height,width=frames.shape;length=width+(count-1)*stride
    mask=foreground.float().clamp(0,1)
    taper=torch.hann_window(width,periodic=False,device=frames.device).clamp_min(.05)
    weights=(1-mask).clamp_min(.02)*taper[None,None,None]
    rho=rho_background+(rho_foreground-rho_background)*mask
    total=torch.zeros(channels,height,length,device=frames.device)
    coverage=torch.zeros(1,height,length,device=frames.device)
    correlated=torch.zeros_like(coverage);independent=torch.zeros_like(coverage)
    for k in range(count):
        sl=slice(k*stride,k*stride+width)
        total[:,:,sl]+=frames[k].float()*weights[k];coverage[:,:,sl]+=weights[k]
        correlated[:,:,sl]+=weights[k]*rho[k].sqrt()
        independent[:,:,sl]+=weights[k].square()*(1-rho[k])
    common=total/coverage.clamp_min(1e-8)
    variance=(correlated.square()+independent)/coverage.square().clamp_min(1e-8)
    return common,variance.clamp(1e-5,1)


def audio_contexts(length,width,stride=None):
    stride=stride or width//2
    if length<width or not 0<stride<=width:raise ValueError('Invalid context')
    starts=list(range(0,length-width+1,stride))
    if starts[-1]!=length-width:starts.append(length-width)
    return [(s,s+width) for s in starts]
