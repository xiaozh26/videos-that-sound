"""Pinned native Wan2.2 TI2V control and explicit differentiable interfaces.

No audio generation, spectrum insertion or final-image modification lives here.
Wan's 48-channel video coordinates must never be mixed directly with Auffusion's
4-channel SD coordinates. Flow outputs here are velocities, not DDPM epsilon.
"""
from copy import deepcopy
import importlib
import importlib.machinery
import json
from pathlib import Path
import subprocess
import sys
import types

import torch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'third_party/Wan2.2'
SOURCE_REVISION = '1ea34ff48f87168174e12956e200b1d908b1c5ff'
WEIGHT_REVISION = '921dbaf3f1674a56f47e83fb80a34bac8a8f203e'


def official_components():
    revision = subprocess.check_output(['git','-C',str(SOURCE),'rev-parse','HEAD'],text=True).strip()
    if revision != SOURCE_REVISION:
        raise RuntimeError('Unexpected official Wan source revision')
    # The upstream package eagerly imports unrelated Animate/S2V programs and
    # their optional dependencies. Expose the package path, then import only the
    # native TI2V module; the pinned TI2V/model/VAE code itself stays unchanged.
    if 'wan' not in sys.modules:
        package = types.ModuleType('wan')
        package.__path__ = [str(SOURCE/'wan')]
        package.__package__ = 'wan'
        package.__spec__ = importlib.machinery.ModuleSpec('wan',loader=None,is_package=True)
        sys.modules['wan'] = package
    elif list(getattr(sys.modules['wan'],'__path__',[])) != [str(SOURCE/'wan')]:
        raise RuntimeError('Another wan package already occupies the import name')
    cls = importlib.import_module('wan.textimage2video').WanTI2V
    config = deepcopy(importlib.import_module('wan.configs.wan_ti2v_5B').ti2v_5B)
    return cls, config


def flow_clean_from_velocity(noisy, velocity, sigma):
    """For z_sigma=(1-sigma)*z0+sigma*noise and v=noise-z0."""
    if noisy.shape != velocity.shape or not 0 <= float(sigma) <= 1:
        raise ValueError('Invalid flow state/velocity/sigma')
    return noisy - sigma * velocity


def flow_velocity_from_clean(noisy, clean, sigma):
    if noisy.shape != clean.shape or not 0 < float(sigma) <= 1:
        raise ValueError('Clean-to-velocity conversion requires sigma>0')
    return (noisy-clean)/sigma


def flow_euler_step(noisy, velocity, sigma, sigma_next):
    """Stateless step, suitable after changing a clean forecast in joint work."""
    if noisy.shape != velocity.shape or not 0 <= float(sigma_next) <= float(sigma) <= 1:
        raise ValueError('Invalid descending flow schedule')
    return noisy + (sigma_next-sigma)*velocity


def condition_known_prefix(latent, timestep, known_prefix):
    """Clone a native window and mark its clean temporal prefix with t=0.

This follows TI2V token geometry, but more than one known latent temporal slice
is an experimental extension. It never changes the supplied global/noisy state.
"""
    if (not isinstance(latent, torch.Tensor) or latent.ndim != 4 or latent.shape[0] != 48
            or any(size < 1 for size in latent.shape[1:]) or latent.shape[2] % 2 or latent.shape[3] % 2
            or not latent.is_floating_point() or not bool(torch.isfinite(latent).all())):
        raise ValueError('Known-prefix input requires finite native 48-channel CTHW geometry')
    if (not isinstance(known_prefix, torch.Tensor) or known_prefix.ndim != 4
            or known_prefix.shape[0] != 48 or known_prefix.shape[2:] != latent.shape[2:]
            or not 0 < known_prefix.shape[1] < latent.shape[1]
            or known_prefix.device != latent.device or not known_prefix.is_floating_point()
            or not bool(torch.isfinite(known_prefix).all())):
        raise ValueError('Known prefix must be a finite, same-device native prefix leaving a nonempty noisy suffix')
    if isinstance(timestep, bool) or isinstance(timestep, torch.Tensor) and timestep.dtype == torch.bool:
        raise ValueError('Known-prefix conditioning requires a numeric flow timestep, not bool')
    time = torch.as_tensor(timestep, device=latent.device, dtype=torch.float32)
    if time.numel() != 1 or not bool(torch.isfinite(time).all()) or not 0 < float(time) <= 1000:
        raise ValueError('Known-prefix conditioning requires one finite timestep in (0,1000]')
    conditioned = latent.clone()
    conditioned[:, :known_prefix.shape[1]] = known_prefix.to(dtype=latent.dtype)
    if not bool(torch.isfinite(conditioned).all()):
        raise ValueError('Known prefix cannot be represented in the window dtype')
    spatial_tokens = latent.shape[2] * latent.shape[3] // 4
    seq_len = latent.shape[1] * spatial_tokens
    # Clone the expanded scalar before assigning zero to selected patch tokens.
    token_times = time.reshape(1, 1).expand(1, seq_len).clone()
    token_times[:, :known_prefix.shape[1] * spatial_tokens] = 0
    return conditioned, token_times


class NativeWan22:
    def __init__(self, model_dir=None, *, device_id=0, t5_cpu=False):
        model_dir=Path(model_dir or ROOT/'models/wan22_ti2v5b').resolve()
        manifest=json.loads((model_dir/'provenance.json').read_text())
        if manifest.get('repo')!='Wan-AI/Wan2.2-TI2V-5B' or manifest.get('revision')!=WEIGHT_REVISION:
            raise ValueError('Require verified pinned official Wan weights')
        for name,record in manifest['files'].items():
            if (model_dir/name).stat().st_size!=record['bytes']:
                raise ValueError('Wan weight file size changed after download verification')
        cls, config = official_components()
        self.pipeline = cls(config, str(model_dir),
                            device_id=device_id, t5_cpu=t5_cpu,
                            init_on_cpu=True, convert_model_dtype=True)
        self.device = self.pipeline.device
        self.dtype = self.pipeline.param_dtype

    def text_context(self, prompt, negative_prompt=None, *, offload=True):
        p=self.pipeline
        device=torch.device('cpu') if p.t5_cpu else self.device
        p.text_encoder.model.to(device)
        with torch.no_grad():
            positive=p.text_encoder([prompt],device)
            negative=p.text_encoder([negative_prompt or p.sample_neg_prompt],device)
        if offload and device.type=='cuda':p.text_encoder.model.cpu()
        return [x.to(self.device) for x in positive],[x.to(self.device) for x in negative]

    def prepare_denoiser(self):
        self.pipeline.model.to(self.device)

    def predict_velocity(self, latent, timestep, positive, negative=None, *, guidance_scale=5., known_prefix=None):
        """Differentiable frozen T2V DiT call; CTHW, 48 channels, t=sigma*1000.

        Caller controls torch.no_grad/enable_grad. No offload or random draw is
        hidden here. Call prepare_denoiser() once before a sampling loop.
        Optional known_prefix is temporary clean native context with token time
        zero. The caller must discard its predicted velocities; this function
        does not freeze any coordinates of the global solver state.
        """
        if latent.ndim!=4 or latent.shape[0]!=48 or latent.shape[-1]%2 or latent.shape[-2]%2:
            raise ValueError('Expected48-channel CTHW latent with even spatial shape')
        seq_len=latent.shape[1]*latent.shape[2]*latent.shape[3]//4
        if known_prefix is None:
            time=torch.as_tensor(timestep,device=latent.device,dtype=torch.float32)
            if time.numel()!=1:raise ValueError('Expected a single flow timestep')
            time=time.reshape(1,1).expand(1,seq_len)
        else:
            latent, time = condition_known_prefix(latent, timestep, known_prefix)
        with torch.autocast('cuda',dtype=self.dtype):
            conditional=self.pipeline.model([latent],t=time,context=positive,seq_len=seq_len)[0]
            if negative is None:return conditional
            unconditional=self.pipeline.model([latent],t=time,context=negative,seq_len=seq_len)[0]
            return unconditional+guidance_scale*(conditional-unconditional)

    def encode_video(self, video):
        """Differentiable original VAE mean encode: [-1,1] CTHW→48-channel CTHW.

        Uses upstream 48-channel mean/std normalization, NOT SD's 0.18215.
        """
        if video.ndim!=4 or video.shape[0]!=3 or (video.shape[1]-1)%4:
            raise ValueError('Expected RGB CTHW video with4n+1frames')
        if video.shape[-2]%16 or video.shape[-1]%16:
            raise ValueError('WanVAE video spatial dimensions must be multiples16')
        if not torch.isfinite(video).all() or video.min() < -1 or video.max() > 1:
            raise ValueError('WanVAE input must be finite in[-1,1]; no hidden resize/clamp')
        return self.pipeline.vae.encode([video])[0]

    def decode_video(self, latent, *, clamp=True):
        """Differentiable original VAE decode. clamp=True matches native output."""
        if clamp:return self.pipeline.vae.decode([latent])[0]
        vae=self.pipeline.vae
        return vae.model.decode(latent.unsqueeze(0),vae.scale).float().squeeze(0)



    def metadata(self):
        return {'source_revision':SOURCE_REVISION,'weight_revision':WEIGHT_REVISION,
                'backbone':'Official Wan2.2-TI2V-5B','vae_channels':48,
                'vae_stride_time_height_width':[4,16,16],'patch_size':[1,2,2],
                'prediction':'flow velocity; z0=z_sigma-sigma*velocity',
                'vae_normalization':'upstream48-channel mean and inverse std',
                'video_model_weights_trainable':False,'audio_model_loaded':False,
                'package_import':'nativeTI2V only; skips eager optional S2V/Animate imports',
                'gradient_interface':'encode_video/decode_video/predict_velocity retain input autograd; native_video is upstream no-grad control'}
