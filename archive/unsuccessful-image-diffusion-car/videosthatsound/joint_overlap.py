"""Small decoder-gradient steps toward agreement between generated audio windows.

The target is recomputed from the current shared generation; no target sound is
provided. This is guidance during denoising, not a final image/audio composite.
"""
import torch
from .overlap import consensus


@torch.inference_mode(False)
@torch.enable_grad()
def guide_generated_overlap(vae,clean,stride=16,visible_width=480,step_rms=.01):
    def decode(latent):
        return (vae.decode(latent/vae.config.scaling_factor).sample/2+.5).clamp(0,1).mean(1)[0,:,:visible_width]
    # Save only detached references; decoder backprop runs one frame at a time.
    with torch.no_grad():
        pixels=torch.stack([decode(f[None].detach().float()) for f in clean])
        common,_=consensus(pixels,stride)
        targets=torch.stack([common[:,i*stride:i*stride+visible_width] for i in range(len(clean))])
    updated=[];before=[];after=[];accepted=[]
    for frame,target in zip(clean,targets):
        z=frame[None].detach().float().clone().requires_grad_(True)
        target=target.detach().clone()
        loss=(decode(z)-target).square().mean()
        gradient,=torch.autograd.grad(loss,z)
        norm=gradient.square().mean().sqrt().clamp_min(1e-12)
        direction=gradient/norm
        start=float(loss.detach());chosen=z.detach();end=start;amount=0.
        if torch.isfinite(direction).all():
            with torch.no_grad():
                for trial in range(4):
                    size=step_rms/(2**trial)
                    candidate=z.detach()-size*direction
                    score=float((decode(candidate)-target).square().mean())
                    if score<=start:
                        chosen=candidate;end=score;amount=size;break
        updated.append(chosen[0]);before.append(start);after.append(end);accepted.append(amount)
    return torch.stack(updated),{'mean_loss_before':sum(before)/len(before),'mean_loss_after':sum(after)/len(after),
        'per_frame_loss_before':before,'per_frame_loss_after':after,'accepted_step_rms':accepted,
        'target':'consensus of this denoising step\u2019s generated clean-frame estimates; no external audio'}
