"""Current two-expert coupling helpers, without historical sampling paths."""
import math
import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image, ImageDraw

from .models import Branch, load_scheduler, model_path
from .wan_native import NativeWan22

def clean_from_epsilon(z,epsilon,alpha):
    alpha=torch.as_tensor(alpha,device=z.device,dtype=torch.float32)
    if not 0<float(alpha)<=1:raise ValueError('Invalid cumulative alpha')
    return (z.float()-(1-alpha).sqrt()*epsilon.float())/alpha.sqrt()


def bounded_delta(delta,cap):
    if not math.isfinite(cap) or cap<=0:raise ValueError('Positive RMS cap required')
    rms=delta.float().square().mean().sqrt()
    return delta*torch.clamp(cap/rms.clamp_min(1e-20),max=1),float(rms)


def contact(path,rgb,caption):
    rgb=np.asarray(rgb);n=min(8,len(rgb));idx=np.linspace(0,len(rgb)-1,n).round().astype(int)
    h,w=rgb.shape[1:3];sheet=Image.new('RGB',(w*2,math.ceil(n/2)*(h+24)),'#11161d');d=ImageDraw.Draw(sheet)
    for j,k in enumerate(idx):
        x=j%2*w;y=j//2*(h+24);d.text((x+6,y+4),f'{caption} | frame {k}',fill='white')
        sheet.paste(Image.fromarray(np.rint(np.clip(rgb[k],0,1)*255).astype(np.uint8)),(x,y+24))
    sheet.save(path,quality=95)

def rms(value):
    return float(value.float().square().mean().sqrt())


def transport_metrics(before, requested, realized):
    wanted, actual = requested-before, realized-before
    denom = wanted.float().norm()*actual.float().norm()
    return {"requested_rms": rms(wanted), "realized_rms": rms(actual),
        "direction_cosine": float((wanted.float()*actual.float()).sum()/denom) if denom > 0 else None,
        "residual_rms": rms(wanted-actual),
        "scope": "Corrected clean forecast through native decoder, before DDIM step; not final quality"}


def epsilon_with_clean_delta(epsilon, alpha, delta):
    """x0'=x0+delta implies epsilon'=epsilon-sqrt(alpha/(1-alpha))*delta."""
    if epsilon.shape != delta.shape:
        raise ValueError("Clean correction must match its own epsilon coordinates")
    a = torch.as_tensor(alpha, device=epsilon.device, dtype=torch.float32)
    if not 0 < float(a) < 1:
        raise ValueError("Clean correction requires strictly positive finite noise")
    return (epsilon.float()-torch.sqrt(a/(1-a))*delta.float()).to(epsilon)

def flow_equivalent_alpha(sigma):
    """Match noise/clean ratio, NOT raw flow timestep or latent coordinates."""
    s=float(sigma)
    if not math.isfinite(s) or not 0<=s<=1:raise ValueError('Invalid flow sigma')
    return (1-s)**2/((1-s)**2+s*s)


def shifted_flow_schedule(steps,shift,device='cpu'):
    if type(steps)!=int or steps<1 or not math.isfinite(shift) or shift<=0:
        raise ValueError('Invalid flow schedule')
    unshifted=torch.linspace(1,0,steps+1,device=device,dtype=torch.float32)
    return shift*unshifted/(1+(shift-1)*unshifted)

def audio_times_for_flow(sigmas,alphas):
    """Match native audio noise/clean ratios; hold audio before trained range."""
    result=[];low=float(alphas.min())
    for sigma in sigmas[:-1]:
        equivalent=flow_equivalent_alpha(sigma)
        result.append(None if equivalent<low else int((alphas-equivalent).abs().argmin()))
    valid=[x for x in result if x is not None]
    if not valid or any(a<b for a,b in zip(valid,valid[1:])):raise ValueError('Audio time alignment must be nonincreasing')
    return result


def ddim_arbitrary_step(clean,epsilon,alpha_next):
    """Deterministic DDIM for nonuniform matched times, without stale history."""
    alpha=torch.as_tensor(alpha_next,device=clean.device,dtype=torch.float32)
    if not 0<float(alpha)<=1 or clean.shape!=epsilon.shape:raise ValueError('Invalid DDIM endpoint')
    return alpha.sqrt()*clean.float()+(1-alpha).sqrt()*epsilon.float()

class _BoundedGroupProjection(torch.autograd.Function):
    """Exact KKT form plus its almost-everywhere analytical Jacobian."""
    @staticmethod
    def forward(ctx, groups, means):
        value, target = groups.double(), means.double()
        n = value.shape[-1]
        if bool(((value >= 0) & (value <= 1)).all()):
            delta = target * n - value.sum(-1)
            increasing = delta >= 0
            capacity = torch.where(increasing[:, None], 1-value, value)
            ordered = capacity.sort(dim=-1).values
            prefix = torch.cat([torch.zeros_like(ordered[:, :1]), ordered.cumsum(-1)[:, :-1]], -1)
            denominators = torch.arange(n, 0, -1, device=value.device, dtype=value.dtype)
            threshold = ((delta.abs()[:, None] - prefix) / denominators).amax(-1).clamp_min(0)
            shift = torch.where(increasing, threshold, -threshold)
        else:
            # General clean predictions outside gamut: same Euclidean KKT solution,
            # bracketed monotonically. Never silently clamp first and solve a different problem.
            low, high = -value.amax(-1), 1-value.amin(-1)
            for _ in range(60):
                middle = (low + high) * .5
                below = (value + middle[:, None]).clamp(0, 1).mean(-1) < target
                low = torch.where(below, middle, low)
                high = torch.where(below, high, middle)
            shift = (low + high) * .5
        projected = (value + shift[:, None]).clamp(0, 1)
        projected = torch.where(target[:, None] == 0, torch.zeros_like(projected), projected)
        projected = torch.where(target[:, None] == 1, torch.ones_like(projected), projected)
        free = (projected > 0) & (projected < 1)
        ctx.save_for_backward(free)
        ctx.input_dtypes = (groups.dtype, means.dtype)
        ctx.n = n
        if (projected.mean(-1) - target).abs().max() > 2e-12:
            raise ArithmeticError('Bounded area-mean projection did not converge to its constraint')
        return projected

    @staticmethod
    def backward(ctx, grad_output):
        (free,) = ctx.saved_tensors
        count = free.sum(-1)
        total = (grad_output * free).sum(-1)
        average = total / count.clamp_min(1)
        grad_value = free * (grad_output - average[:, None])
        grad_target = torch.where(count > 0, average * ctx.n, torch.zeros_like(average))
        return grad_value.to(ctx.input_dtypes[0]), grad_target.to(ctx.input_dtypes[1])

def project_audio_rgb(rgb, target):
    """Bounded RGB correction for the current audio forecast, never final frames.

    Each pixel's three channels are projected to the requested arithmetic mean.
    This is the exact one-pixel special case used by the released generator.
    """
    if rgb.ndim != 4 or rgb.shape[-1] != 3 or target.shape != rgb.shape[:-1]:
        raise ValueError("Audio proposal shapes must be NHWC RGB and NHW means")
    if not rgb.is_floating_point() or not torch.isfinite(rgb).all():
        raise ValueError("Require finite floating audio RGB")
    target = target.to(device=rgb.device, dtype=torch.float64)
    if not torch.isfinite(target).all() or target.min() < 0 or target.max() > 1:
        raise ValueError("Require normalized target means")
    return _BoundedGroupProjection.apply(rgb.reshape(-1,3),target.reshape(-1)).reshape(rgb.shape)


class CoupledWan:
    """Two frozen pretrained models, each retaining its native latent geometry."""
    def __init__(self, audio_enabled=True):
        self.video = NativeWan22(device_id=0)
        self.device = self.video.device
        self.audio = Branch('auffusion',self.device) if audio_enabled else None
        self.audio_vae = (AutoencoderKL.from_pretrained(model_path('auffusion'),subfolder='vae',
            torch_dtype=torch.float32,local_files_only=True).to(self.device).eval().requires_grad_(False)
            if audio_enabled else None)
        self.audio_schedule = load_scheduler() if audio_enabled else None

    def decode_video(self, z):
        return self.video.decode_video(z).permute(1,2,3,0).float().add(1).div(2)

    def encode_video(self, rgb):
        return self.video.encode_video(rgb.float().mul(2).sub(1).permute(3,0,1,2).contiguous())

    def decode_audio(self, code):
        raw = self.audio_vae.decode(code.float()/float(self.audio_vae.config.scaling_factor)).sample
        return (raw.permute(0,2,3,1)/2+.5).clamp(0,1)

    def encode_audio(self, rgb):
        raw = rgb.permute(0,3,1,2).float()*2-1
        return self.audio_vae.encode(raw).latent_dist.mean*float(self.audio_vae.config.scaling_factor)
