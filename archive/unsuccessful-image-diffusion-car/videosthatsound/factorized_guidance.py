"""CS180-style frequency factorization of predictions DURING joint sampling.

This is a latent-space experiment, not pixel-frequency equivalence. The VAE is
nonlinear. Both branches receive the same latent, and neither is a finished
image or soundtrack. Audio-bin frequency is distinct from spatial frequency.
"""
import math
import torch
import torch.nn.functional as F


def spatial_gaussian(value,sigma):
    if sigma<=0:raise ValueError('sigma must be positive')
    shape=value.shape
    if len(shape)!=5:raise ValueError('Expected B,C,frames,H,W')
    radius=math.ceil(3*sigma)
    x=torch.arange(-radius,radius+1,device=value.device,dtype=torch.float32)
    kernel=torch.exp(-x.square()/(2*sigma*sigma));kernel/=kernel.sum()
    flat=value.float().permute(0,2,1,3,4).reshape(-1,shape[1],shape[3],shape[4])
    channels=flat.shape[1]
    horizontal=kernel[None,None,None,:].repeat(channels,1,1,1)
    vertical=kernel[None,None,:,None].repeat(channels,1,1,1)
    flat=F.conv2d(F.pad(flat,(radius,radius,0,0),mode='replicate'),horizontal,groups=channels)
    flat=F.conv2d(F.pad(flat,(0,0,radius,radius),mode='replicate'),vertical,groups=channels)
    return flat.reshape(shape[0],shape[2],shape[1],shape[3],shape[4]).permute(0,2,1,3,4)


def compose_bands(video,audio,low_audio_weight,high_audio_weight,sigma=1.5):
    if video.shape!=audio.shape or not 0<=low_audio_weight<=1 or not 0<=high_audio_weight<=1:
        raise ValueError('Matching predictions and weights in [0,1] required')
    vl=spatial_gaussian(video,sigma);al=spatial_gaussian(audio,sigma)
    low=(1-low_audio_weight)*vl+low_audio_weight*al
    high=(1-high_audio_weight)*(video.float()-vl)+high_audio_weight*(audio.float()-al)
    return (low+high).to(video.dtype)
