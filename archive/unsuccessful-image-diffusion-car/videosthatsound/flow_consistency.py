"""Separate visual-motion and audio-time consistency inside joint denoising.

Optical flow comes from the current video-prior clean estimate, never from a
finished external video. Forward/backward agreement masks occlusions. Visual
structure is compared after Gaussian filtering; audio windows use their own
absolute-time alignment. These constraints are deliberately not interchangeable.
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from .overlap import consensus


def motion_targets(images,reference):
    """Warp adjacent current predictions into each frame, rejecting occlusions."""
    pixels=images.detach().float().cpu().numpy();refs=reference.detach().float().cpu().numpy()
    n,h,w=pixels.shape;small_w=min(w,192);small_h=round(h*small_w/w)
    scaled=np.clip(refs*255,0,255).astype(np.uint8)
    small=[cv2.resize(x,(small_w,small_h),interpolation=cv2.INTER_AREA) for x in scaled]
    sums=np.zeros_like(pixels);weights=np.zeros_like(pixels)
    x,y=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
    accepted=[]
    for k in range(n-1):
        forward=cv2.calcOpticalFlowFarneback(small[k],small[k+1],None,.5,3,21,4,7,1.5,0)
        backward=cv2.calcOpticalFlowFarneback(small[k+1],small[k],None,.5,3,21,4,7,1.5,0)
        flows=[]
        for f in [forward,backward]:
            full=cv2.resize(f,(w,h));full[...,0]*=w/small_w;full[...,1]*=h/small_h;flows.append(full)
        for a,b,f,back in [(k,k+1,flows[0],flows[1]),(k+1,k,flows[1],flows[0])]:
            mx=x+f[...,0];my=y+f[...,1]
            reverse=cv2.remap(back,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
            error=np.linalg.norm(f+reverse,axis=-1)
            valid=(mx>=0)&(mx<w-1)&(my>=0)&(my<h-1)&(error<1.+.05*np.linalg.norm(f,axis=-1))
            warped=cv2.remap(pixels[b],mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
            sums[a]+=warped*valid;weights[a]+=valid;accepted.append(float(valid.mean()))
    target=np.where(weights>0,sums/np.maximum(weights,1),pixels)
    return torch.from_numpy(target).to(images.device),torch.from_numpy((weights>0).astype(np.float32)).to(images.device),float(np.mean(accepted))


def blur(image,sigma=3.):
    radius=round(3*sigma);x=torch.arange(-radius,radius+1,device=image.device,dtype=image.dtype)
    kernel=torch.exp(-x.square()/(2*sigma*sigma));kernel/=kernel.sum()
    value=F.conv2d(F.pad(image[None,None],(radius,radius,0,0),mode='replicate'),kernel[None,None,None,:])
    return F.conv2d(F.pad(value,(0,0,radius,radius),mode='replicate'),kernel[None,None,:,None])[0,0]


def structure_error(image,target,mask):
    a=blur(image);b=blur(target);delta=a-b
    dx=(delta[:,1:]-delta[:,:-1]).square()*mask[:,1:]*mask[:,:-1]
    dy=(delta[1:]-delta[:-1]).square()*mask[1:]*mask[:-1]
    return dx.mean()+dy.mean()+.01*(delta.square()*mask).mean()


@torch.inference_mode(False)
@torch.enable_grad()
def guide_two_coordinates(vae,clean,video_clean,stride=16,visible_width=480,step_rms=.01,visual_weight=.5):
    def decode(z):return (vae.decode(z/vae.config.scaling_factor).sample/2+.5).clamp(0,1).mean(1)[0,:,:visible_width]
    with torch.no_grad():
        pixels=torch.stack([decode(z[None].detach().float()) for z in clean])
        refs=torch.stack([decode(z[None].detach().float()) for z in video_clean])
        visual,masks,valid=motion_targets(pixels,refs)
        shared,_=consensus(pixels,stride)
        acoustic=torch.stack([shared[:,k*stride:k*stride+visible_width] for k in range(len(clean))])
    updates=[];records=[]
    for z,vt,mask,at in zip(clean,visual,masks,acoustic):
        latent=z[None].detach().float().clone().requires_grad_(True)
        vt,mask,at=[v.detach().clone() for v in [vt,mask,at]]
        rendered=decode(latent)
        v0=structure_error(rendered,vt,mask);a0=(rendered-at).square().mean()
        vs=max(float(v0.detach()),1e-6);acs=max(float(a0.detach()),1e-5)
        def objective(image):return visual_weight*structure_error(image,vt,mask)/vs+(1-visual_weight)*(image-at).square().mean()/acs
        loss=visual_weight*v0/vs+(1-visual_weight)*a0/acs
        gradient,=torch.autograd.grad(loss,latent)
        direction=gradient/gradient.square().mean().sqrt().clamp_min(1e-12)
        chosen=latent.detach();before=float(loss);after=before;amount=0.
        with torch.no_grad():
            if torch.isfinite(direction).all():
                for retry in range(4):
                    scale=step_rms/2**retry;trial=latent.detach()-scale*direction
                    value=float(objective(decode(trial)))
                    if value<=before:chosen=trial;after=value;amount=scale;break
        updates.append(chosen[0]);records.append({'before':before,'after':after,'accepted_step_rms':amount})
    return torch.stack(updates),{'method':'Gaussian structure + occlusion-masked optical-flow alignment + audio-time overlap',
        'target_source':'current shared denoising estimates only','flow_valid_fraction':valid,'visual_weight':visual_weight,
        'mean_loss_before':float(np.mean([r['before'] for r in records])),
        'mean_loss_after':float(np.mean([r['after'] for r in records])),'frames':records}
