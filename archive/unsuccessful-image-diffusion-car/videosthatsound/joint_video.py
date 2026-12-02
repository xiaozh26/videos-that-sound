"""Joint AnimateDiff/Auffusion denoising of one video-spectrogram latent sequence.

No completed visual proposal, external spectrogram, or reference waveform enters
this sampler. By default both frozen denoisers see the same evolving latent.
The optional projected-audio ablation uses an explicitly recorded view transform.
"""
import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import time

import numpy as np
from PIL import Image,ImageDraw
import torch
from diffusers import MotionAdapter,UNetMotionModel,DDIMScheduler,UNet2DConditionModel,ControlNetModel
from transformers import CLIPTextModel
from tqdm import tqdm

from . import ROOT
from .models import Branch,load_vae,load_vocoder,load_scheduler,compatibility_report
from .sample_image import save_gray,source_digest
from .interpolate_motion import interpolate
from .overlap import Timeline,temporal_metrics
from .representation import image_to_logmel
from .video_audio import save_audio
from .joint_overlap import guide_generated_overlap
from .factorized_guidance import compose_bands,spatial_gaussian
from .flow_consistency import guide_two_coordinates
from .background_consistency import background_consensus
from .prompt_schedule import schedule_weights,attach_frame_text_hooks
from .joint_audio_view import project_audio_view,audio_contexts
from .motion_ablation import attach_temporal_bypass
from .sample_video import corrected_ddim_step

SOURCE_SHA256_AT_IMPORT=source_digest()


def compose_noise(video,audio,audio_weight):
    if video.shape!=audio.shape or not 0<=audio_weight<=1:
        raise ValueError('Require matching predictions and weight in [0,1]')
    return (1-audio_weight)*video+audio_weight*audio


def matched_timestep(alpha,reference_alphas):
    """Nearest reference noise level in log-SNR, not nominal timestep number."""
    logits=torch.logit(reference_alphas.double().clamp(1e-9,1-1e-9))
    target=torch.logit(torch.as_tensor(alpha,dtype=torch.float64).clamp(1e-9,1-1e-9))
    return int((logits-target.to(logits.device)).abs().argmin())


def context_windows(frames,size=25,overlap=5):
    if not 2<=size<=32 or not 0<=overlap<size:raise ValueError('Invalid motion context')
    if frames<=size:return [(0,frames)]
    starts=list(range(0,frames-size+1,size-overlap))
    if starts[-1]!=frames-size:starts.append(frames-size)
    return [(start,start+size) for start in starts]


class JointVideoSampler:
    def __init__(self,video_device='cuda:0',audio_device='cuda:1',decode_device='cuda:2',image_model='sd15',audio_motion=False,depth_control=False,controlnet_model='controlnet_depth'):
        torch.set_num_threads(4)
        self.video_device=torch.device(video_device)
        self.audio_device=torch.device(audio_device)
        self.decode_device=torch.device(decode_device)
        self.image=Branch('sd15','cpu')
        self.image_model=image_model
        if image_model=='realistic_vision':
            self.image.unet=UNet2DConditionModel.from_pretrained(ROOT/'models/realistic_vision',subfolder='unet',torch_dtype=torch.float16,local_files_only=True)
            self.image.text_encoder=CLIPTextModel.from_pretrained(ROOT/'models/realistic_vision/text_encoder',torch_dtype=torch.float16,local_files_only=True)
        elif image_model!='sd15':raise ValueError('Unknown image backbone')
        adapter=MotionAdapter.from_pretrained(ROOT/'models/animatediff',
            torch_dtype=torch.float16,local_files_only=True)
        motion=UNetMotionModel.from_unet2d(self.image.unet,motion_adapter=adapter)
        del self.image.unet,adapter
        gc.collect()
        self.motion=motion.to(self.video_device,dtype=torch.float16).eval().requires_grad_(False)
        self._frame_text_context=None
        self._frame_text_hooks=attach_frame_text_hooks(self.motion,lambda:self._frame_text_context)
        self.disable_temporal_prior=False
        self._temporal_bypass_hooks=attach_temporal_bypass(self.motion,lambda:self.disable_temporal_prior)
        self.frame_image_embeddings=None;self.frame_audio_embeddings=None
        # Sequential CFG bounds memory; token-by-token FFN chunking is extremely
        # slow here and is unnecessary for the 256x512 pilot.
        self.image.device=self.video_device
        self.image.text_encoder.to(self.video_device)
        self.audio=Branch('auffusion',self.audio_device)
        self.controlnet=None
        if depth_control:
            location=ROOT/'models'/controlnet_model
            if not location.resolve().is_relative_to(ROOT/'models'):raise ValueError('Control model must be local')
            variant='fp16' if (location/'diffusion_pytorch_model.fp16.safetensors').exists() else None
            self.controlnet=ControlNetModel.from_pretrained(location,
                variant=variant,torch_dtype=torch.float16,local_files_only=True).to(self.audio_device).eval().requires_grad_(False)
            self.controlnet_manifest=json.loads((location/'manifest.json').read_text())
        self.audio_motion=audio_motion
        if audio_motion:
            self.audio.unet.to('cpu')
            temporal=MotionAdapter.from_pretrained(ROOT/'models/animatediff',torch_dtype=torch.float16,local_files_only=True)
            self.audio.unet=UNetMotionModel.from_unet2d(self.audio.unet,motion_adapter=temporal).to(self.audio_device).eval().requires_grad_(False)
            del temporal
        self.vaes=load_vae(self.decode_device)
        self.compatibility=compatibility_report(self.vaes)
        self.vocoder=load_vocoder(self.decode_device)
        self.model_manifest=json.loads((ROOT/'models/animatediff/manifest.json').read_text())

    @torch.inference_mode()
    def video_prediction(self,z,t,embedding,guidance):
        # Sequential CFG keeps temporal attention inside the 11 GB GPU budget.
        prediction=torch.zeros_like(z,dtype=torch.float32)
        coverage=torch.zeros(z.shape[2],device=z.device)
        for start,stop in context_windows(z.shape[2]):
            block=z[:,:,start:stop]
            predictions=[]
            for branch,emb in enumerate([embedding[:1],embedding[1:]]):
                frame_text=self.frame_image_embeddings[start:stop,branch] if self.frame_image_embeddings is not None else None
                extra={}
                if self.controlnet is not None:
                    # Geometry is a condition on the SAME evolving latent. It
                    # supplies no finished image, spectrogram, or sound track.
                    flat=block[0].permute(1,0,2,3)
                    down_parts=[];mid_parts=[]
                    depth=self.control_frames[start:stop]
                    for offset in range(0,len(flat),4):
                        sample=flat[offset:offset+4].to(self.audio_device)
                        down,mid=self.controlnet(sample,t.to(self.audio_device),
                            encoder_hidden_states=(frame_text[offset:offset+len(sample)] if frame_text is not None else emb.expand(len(sample),-1,-1)).to(self.audio_device),
                            controlnet_cond=depth[offset:offset+4].to(self.audio_device),
                            conditioning_scale=self.control_scale,return_dict=False)
                        down_parts.append([v.to(self.video_device) for v in down]);mid_parts.append(mid.to(self.video_device))
                    extra={'down_block_additional_residuals':tuple(torch.cat([p[i] for p in down_parts]) for i in range(len(down_parts[0]))),
                           'mid_block_additional_residual':torch.cat(mid_parts)}
                    if getattr(self,'control_residual_mask',None) is not None:
                        from .control_regions import mask_control_residuals
                        down,mid=mask_control_residuals(extra['down_block_additional_residuals'],
                            extra['mid_block_additional_residual'],self.control_residual_mask[start:stop])
                        extra={'down_block_additional_residuals':down,'mid_block_additional_residual':mid}
                self._frame_text_context=frame_text
                try:predictions.append(self.motion(block,t,encoder_hidden_states=emb,**extra).sample)
                finally:self._frame_text_context=None
                del extra
            uncond,cond=predictions
            weights=torch.hann_window(stop-start,periodic=False,device=z.device).clamp_min(.01)
            prediction[:,:,start:stop]+=(uncond+guidance*(cond-uncond)).float()*weights[None,None,:,None,None]
            coverage[start:stop]+=weights
        return (prediction/coverage[None,None,:,None,None]).to(z.dtype)

    @torch.inference_mode()
    def audio_prediction(self,z,t,embedding,guidance):
        if self.audio_motion:
            sample=z.to(self.audio_device)
            uncond=self.audio.unet(sample,t.to(self.audio_device),encoder_hidden_states=embedding[:1]).sample
            cond=self.audio.unet(sample,t.to(self.audio_device),encoder_hidden_states=embedding[1:]).sample
            return (uncond+guidance*(cond-uncond)).to(self.video_device)
        frames=z[0].permute(1,0,2,3)
        values=[]
        # Each audio denoiser receives the SAME noisy latent as its video frame.
        block_size=2 if getattr(self,'audio_depth_control',False) else 4
        for index,block in enumerate(frames.split(block_size)):
            block=block.to(self.audio_device)
            offset=index*block_size
            frame_text=(self.frame_audio_embeddings[offset:offset+len(block)].permute(1,0,2,3).reshape(2*len(block),*embedding.shape[1:])
                if self.frame_audio_embeddings is not None else embedding.repeat_interleave(len(block),dim=0))
            extra={}
            if getattr(self,'audio_depth_control',False):
                offset=index*block_size;depth=self.control_frames[offset:offset+len(block)].to(self.audio_device)
                down,mid=self.controlnet(torch.cat([block,block]),t.to(self.audio_device),
                    encoder_hidden_states=self.control_image_embedding.to(self.audio_device).repeat_interleave(len(block),dim=0),
                    controlnet_cond=torch.cat([depth,depth]),conditioning_scale=self.audio_control_scale,return_dict=False)
                extra={'down_block_additional_residuals':down,'mid_block_additional_residual':mid}
            uncond,cond=self.audio.unet(torch.cat([block,block]),t.to(self.audio_device),
                encoder_hidden_states=frame_text,**extra).sample.chunk(2)
            values.append((uncond+guidance*(cond-uncond)).to(self.video_device))
        return torch.cat(values).permute(1,0,2,3)[None]

    @torch.inference_mode()
    def projected_audio_prediction(self,z,alpha,audio_schedule,embedding,guidance,mask,cfg):
        settings=cfg['spatial_shared_noise'];stride=cfg.get('stride',16)//8
        common,variance=project_audio_view(z[0].permute(1,0,2,3),mask[0].permute(1,0,2,3),stride,
            settings.get('foreground_fraction',.1),settings.get('background_fraction',.9))
        alpha=alpha.float().to(self.audio_device);common=common.to(self.audio_device);variance=variance.to(self.audio_device)
        clean_sum=torch.zeros_like(common);coverage=torch.zeros_like(variance)
        width=z.shape[-1];taper=torch.hann_window(width,periodic=False,device=self.audio_device).clamp_min(.05)
        levels=[]
        for start,stop in audio_contexts(common.shape[-1],width):
            # One scalar noise level per model context. Spatial variation is
            # bounded by strongly correlated background noise, but remains an approximation.
            q=variance[:,:,start:stop].mean()
            scale=(alpha+(1-alpha)*q).sqrt();effective_alpha=alpha/scale.square()
            input_latent=(common[:,:,start:stop]/scale)[None].half()
            timestep=matched_timestep(effective_alpha,audio_schedule.alphas_cumprod)
            frame_index=min(z.shape[2]-1,round(start/stride))
            text=self.frame_audio_embeddings[frame_index] if self.frame_audio_embeddings is not None else embedding
            uncond,cond=self.audio.unet(torch.cat([input_latent,input_latent]),torch.tensor(timestep,device=self.audio_device),
                encoder_hidden_states=text).sample.chunk(2)
            epsilon=uncond+guidance*(cond-uncond)
            clean=(input_latent.float()-(1-effective_alpha).sqrt()*epsilon.float())/effective_alpha.sqrt()
            clean_sum[:,:,start:stop]+=clean[0]*taper[None,None];coverage[:,:,start:stop]+=taper[None,None]
            levels.append(float(q))
        clean=clean_sum/coverage
        windows=torch.stack([clean[:,:,k*stride:k*stride+width] for k in range(z.shape[2])],dim=1)[None].to(z.device)
        result=(z.float()-alpha.sqrt().to(z.device)*windows)/(1-alpha).sqrt().clamp_min(1e-5).to(z.device)
        return result.to(z.dtype),{'view':'overlap projection of the current shared noisy frames','noise_variance_min_context':min(levels),
            'noise_variance_max_context':max(levels),'noise_level_note':'context-average projected noise variance; not an exact spatially varying noise model',
            'audio_context_count':len(levels),'independent_audio_trajectory':False}

    @torch.inference_mode()
    def generate(self,cfg,prompt,seed,out):
        if out.exists():raise FileExistsError(out)
        out.mkdir(parents=True)
        frames=cfg['frames'];height=cfg.get('height',256);width=cfg.get('width',512)
        self.disable_temporal_prior=bool(cfg.get('disable_temporal_prior',False))
        if self.controlnet is not None:
            control=ROOT/prompt['depth_control']
            data=np.load(control/'control.npy')
            if data.shape!=(frames,height,width):raise ValueError('Geometry controls must match native diffusion frames')
            if not np.isfinite(data).all() or data.min()<0 or data.max()>1:raise ValueError('Invalid depth conditioning')
            self.control_frames=torch.from_numpy(data).half()[:,None].repeat(1,3,1,1)
            self.control_scale=cfg.get('control_strength',1.)
        spatial_weights=None
        self.control_residual_mask=None
        if cfg.get('spatial_audio_guidance'):
            if self.controlnet is None:raise ValueError('Spatial guidance requires geometry foreground masks')
            mask=torch.from_numpy(np.load(control/'foreground.npy')).float()[:,None]
            if mask.shape!=(frames,1,height,width):raise ValueError('Foreground mask shape mismatch')
            mask=torch.nn.functional.interpolate(mask,size=(height//8,width//8),mode='area').permute(1,0,2,3)[None].to(self.video_device)
            settings=cfg['spatial_audio_guidance']
            dilation=settings.get('mask_dilation',0)
            if not isinstance(dilation,int) or dilation<0:raise ValueError('Mask dilation must be a nonnegative integer')
            if dilation:
                flat=mask[0].permute(1,0,2,3)
                flat=torch.nn.functional.max_pool2d(flat,2*dilation+1,stride=1,padding=dilation)
                mask=flat.permute(1,0,2,3)[None]
            fg=settings['foreground_audio_weight'];bg=settings['background_audio_weight']
            if not 0<fg<1 or not 0<bg<1:raise ValueError('Both priors must remain active everywhere')
            mask=spatial_gaussian(mask,settings.get('mask_sigma',1.)).clamp(0,1)
            spatial_weights=bg+(fg-bg)*mask
        if cfg.get('control_foreground_only',False):
            if spatial_weights is None:raise ValueError('Regional ControlNet requires the authored spatial-guidance mask')
            self.control_residual_mask=mask[0].permute(1,0,2,3).cpu().contiguous()
        if cfg.get('projected_audio_view'):
            if spatial_weights is None or not cfg.get('spatial_shared_noise') or cfg.get('static_shared_noise_fraction'):
                raise ValueError('Projected audio view requires geometry and aligned shared noise')
            if cfg['spatial_shared_noise'].get('background_fraction',.9)<.8:raise ValueError('Use strongly correlated background noise for the projected-view approximation')
        if height!=256 or width%64 or not 2<=frames<=125:
            raise ValueError('Require 256-high spectrogram, 64-aligned width, and 2–125 motion frames')
        factor=cfg.get('interpolation',4);stride=cfg.get('stride',16)
        if stride%factor:raise ValueError('Interpolation must divide native stride')
        scheduler=load_scheduler()
        audio_schedule=load_scheduler()
        if cfg.get('scheduler_beta_schedule'):
            scheduler=DDIMScheduler.from_config(scheduler.config,beta_schedule=cfg['scheduler_beta_schedule'])
        scheduler.set_timesteps(cfg['steps'])
        motion_schedule=DDIMScheduler.from_config(scheduler.config,beta_schedule='linear')
        initial=torch.randn((1,4,frames,height//8,width//8),
            generator=torch.Generator('cpu').manual_seed(seed),dtype=torch.float16)
        initial_noise_source=None
        if cfg.get('initial_noise_file'):
            noise_path=(ROOT/cfg['initial_noise_file']).resolve()
            if not noise_path.is_relative_to(ROOT):raise ValueError('Initial-noise file must stay inside project')
            supplied=np.load(noise_path,allow_pickle=False)
            if supplied.shape!=tuple(initial.shape) or not np.isfinite(supplied).all():
                raise ValueError('Initial-noise dimensions or values are invalid')
            initial=torch.from_numpy(supplied.copy()).to(dtype=torch.float16)
            initial_noise_source={'path':str(noise_path.relative_to(ROOT)),
                'sha256':hashlib.sha256(noise_path.read_bytes()).hexdigest(),
                'role':'explicit Gaussian starting noise for paired ablations; no image or audio target'}
        if cfg.get('static_shared_noise_fraction',0):
            rho=cfg['static_shared_noise_fraction']
            if not 0<=rho<=1 or cfg.get('spatial_shared_noise'):raise ValueError('Use one noise-correlation experiment at a time')
            common=torch.randn((1,4,1,height//8,width//8),generator=torch.Generator('cpu').manual_seed(seed+300000),dtype=torch.float16)
            initial=((1-rho)**.5*initial+rho**.5*common).half()
        if cfg.get('spatial_shared_noise'):
            if spatial_weights is None:raise ValueError('Spatial shared noise requires geometry-derived region weights')
            settings=cfg['spatial_shared_noise'];fg=settings.get('foreground_fraction',.1);bg=settings.get('background_fraction',.9)
            if not 0<=fg<=1 or not 0<=bg<=1:raise ValueError('Noise correlation fractions must be in [0,1]')
            latent_stride=cfg.get('stride',16)//8
            if cfg.get('stride',16)%8:raise ValueError('Aligned noise needs an eight-pixel-aligned native audio stride')
            common=torch.randn((1,4,height//8,width//8+(frames-1)*latent_stride),
                generator=torch.Generator('cpu').manual_seed(seed+200000),dtype=torch.float16)
            aligned=torch.stack([common[0,:,:,k*latent_stride:k*latent_stride+width//8] for k in range(frames)],dim=1)[None]
            rho=(bg+(fg-bg)*mask).cpu()
            # Each scalar keeps unit Gaussian variance. Only temporal
            # covariance changes; foreground is free to follow 3D motion.
            initial=((1-rho).sqrt()*initial+rho.sqrt()*aligned).half()
        z=initial.to(self.video_device)
        start_step=0
        anchor_source=prompt.get('joint_anchor')
        if anchor_source:
            anchor=ROOT/anchor_source
            anchor_record=json.loads((anchor/'manifest.json').read_text())
            if anchor_record['mode']!='joint':raise ValueError('Motion refinement requires a jointly generated image/spectrogram anchor')
            clean=torch.from_numpy(np.load(anchor/'latent.npy')).to(self.video_device)
            if clean.shape!=(1,4,height//8,width//8):raise ValueError('Anchor latent dimensions differ')
            clean=clean[:,:,None].expand(-1,-1,frames,-1,-1).clone()
            strength=cfg.get('denoise_strength',.45)
            if not 0<strength<=1:raise ValueError('Denoise strength must be in (0,1]')
            start_step=int(cfg['steps']*(1-strength))
            rho=cfg.get('shared_noise_fraction',0.)
            if not 0<=rho<=1:raise ValueError('Shared noise fraction must be in [0,1]')
            if rho:
                shared=torch.randn((1,4,1,height//8,width//8),generator=torch.Generator('cpu').manual_seed(seed+100000),dtype=torch.float16).to(self.video_device)
                z=(1-rho)**.5*z+rho**.5*shared
            np.save(out/'anchor_perturbation_noise.npy',z.cpu().numpy())
            z=scheduler.add_noise(clean,z,scheduler.timesteps[start_step].reshape(1))
        sequence_source=None
        if cfg.get('joint_sequence_init'):
            if anchor_source:raise ValueError('Choose image anchor or joint sequence initialization')
            settings=cfg['joint_sequence_init'];source=(ROOT/settings['source']).resolve()
            if not source.is_relative_to(ROOT):raise ValueError('Joint source must stay inside project')
            original=json.loads((source/'manifest.json').read_text())
            if not original.get('joint_video_audio_diffusion') or original.get('external_audio_target') is not None:
                raise ValueError('Refinement requires a joint source without an external audio target')
            values=np.load(source/'latents.npy',allow_pickle=False)
            start=settings.get('frame_start',0);values=values[:,:,start:start+frames]
            if values.shape!=tuple(z.shape):raise ValueError('Joint source latent shape differs')
            strength=settings.get('strength',.35)
            if not 0<strength<=1:raise ValueError('Invalid sequence denoising strength')
            start_step=min(cfg['steps']-1,int(cfg['steps']*(1-strength)))
            clean=torch.from_numpy(values.copy()).to(z)
            z=scheduler.add_noise(clean,z,scheduler.timesteps[start_step].reshape(1))
            sequence_source={'path':str(source.relative_to(ROOT)),'frame_start':start,'strength':strength,
                'source_manifest_sha256':hashlib.sha256((source/'manifest.json').read_bytes()).hexdigest(),
                'source_latents_sha256':hashlib.sha256((source/'latents.npy').read_bytes()).hexdigest(),
                'waveform_loaded':False}
        np.save(out/'denoising_initial_latent.npy',z.cpu().numpy())
        np.save(out/'initial_noise.npy',initial.numpy())
        image_embed=self.image.embeddings(prompt['image'],cfg.get('image_negative',''))
        audio_embed=self.audio.embeddings(prompt['audio'],cfg.get('audio_negative',''))
        self.frame_image_embeddings=None;self.frame_audio_embeddings=None
        if prompt.get('schedule'):
            if self.audio_motion or cfg.get('audio_depth_control'):raise ValueError('Scheduled text currently supports the standard 2D audio branch')
            weights=schedule_weights(prompt['schedule'],frames,stride*.01,cfg.get('prompt_transition_seconds',.64))
            images=torch.stack([self.image.embeddings(e['image'],cfg.get('image_negative','')) for e in prompt['schedule']])
            sounds=torch.stack([self.audio.embeddings(e['audio'],cfg.get('audio_negative','')) for e in prompt['schedule']])
            self.frame_image_embeddings=torch.einsum('fs,sbtd->fbtd',weights.to(images),images)
            self.frame_audio_embeddings=torch.einsum('fs,sbtd->fbtd',weights.to(sounds),sounds)
            np.save(out/'prompt_weights.npy',weights.numpy())
        self.audio_depth_control=bool(cfg.get('audio_depth_control',False))
        semantic=cfg.get('semantic_audio_guidance')
        if semantic:
            if semantic.get('playback_objective') and cfg.get('audio_reconstruction')!='local_waveform_overlap_add':
                raise ValueError('Playback semantic guidance must match the selected local waveform decoder')
            from .semantic_audio_guidance import SemanticAudioGuide
            if not hasattr(self,'semantic_guide'):
                with torch.inference_mode(False):self.semantic_guide=SemanticAudioGuide()
            events=prompt.get('schedule',[{'start_seconds':0,'audio':prompt['audio']}])
            semantic_captions=[[e for e in events if e['start_seconds']<=k*stride*.01][-1]['audio'] for k in range(frames)]
        if self.audio_depth_control:
            if self.controlnet is None or self.audio_motion:raise ValueError('Audio depth conditioning requires the 2D audio branch and a depth ControlNet')
            self.control_image_embedding=image_embed
            self.audio_control_scale=cfg.get('audio_control_strength',.3)
        for device in {self.video_device,self.audio_device,self.decode_device}:
            torch.cuda.reset_peak_memory_stats(device)
        canvas_settings=cfg.get('shared_spectrum')
        if canvas_settings:
            if not cfg.get('preserve_rgb') or cfg.get('audio_reconstruction')!='shared_spectrogram_single_vocoder':
                raise ValueError('Shared spectrum requires RGB export and the strict single-vocoder decoder')
            if any(cfg.get(k) for k in ['joint_chroma_projection','semantic_audio_guidance','two_coordinate_guidance','overlap_step_rms','background_consistency']):
                raise ValueError('Keep the hard shared-canvas experiment separate from other projections')
        shared_rgb=None;shared_canvas=None
        started=time.perf_counter();trace=[]
        for i in tqdm(range(start_step,len(scheduler.timesteps)),desc=f"joint/{prompt['name']}/{seed}"):
            t=scheduler.timesteps[i]
            # Shared schedule and VAE verified at initialization, as in Stage 1.
            weight=1. if i<cfg.get('audio_warmup_steps',0) else cfg['audio_weight']
            audio_t=matched_timestep(scheduler.alphas_cumprod[t],audio_schedule.alphas_cumprod)
            projected_audio_log=None
            if cfg.get('projected_audio_view') and weight:
                av,projected_audio_log=self.projected_audio_prediction(z,scheduler.alphas_cumprod[t],audio_schedule,audio_embed,cfg['audio_guidance'],mask,cfg)
            else:av=self.audio_prediction(z,torch.tensor(audio_t,device=self.audio_device),audio_embed,cfg['audio_guidance']) if weight else torch.zeros_like(z)
            audio_consistency_log=None
            acoustic=cfg.get('audio_clean_consensus')
            if acoustic and weight and i>=int(acoustic.get('start_fraction',0)*cfg['steps']):
                if spatial_weights is None or stride%8:raise ValueError('Audio clean consensus needs geometry masks and aligned stride')
                alpha=scheduler.alphas_cumprod[t].to(z.device).float()
                clean_audio=((z.float()-(1-alpha).sqrt()*av.float())/alpha.sqrt())[0].permute(1,0,2,3)
                coherent,audio_consistency_log=background_consensus(clean_audio,mask[0].permute(1,0,2,3),stride//8,acoustic.get('strength',1.))
                coherent=coherent.permute(1,0,2,3)[None]
                av=((z.float()-alpha.sqrt()*coherent)/(1-alpha).sqrt().clamp_min(1e-5)).to(z.dtype)
            video_t=matched_timestep(scheduler.alphas_cumprod[t],motion_schedule.alphas_cumprod) if cfg.get('match_motion_noise_schedule',False) else int(t)
            vv=self.video_prediction(z,torch.tensor(video_t,device=self.video_device),image_embed,cfg['image_guidance']) if weight<1 else torch.zeros_like(z)
            bands=cfg.get('frequency_guidance')
            epsilon=compose_bands(vv,av,bands['low_audio_weight'],bands['high_audio_weight'],bands.get('sigma',1.5)) if bands and 0<weight<1 else compose_noise(vv,av,weight)
            if spatial_weights is not None and 0<weight<1:
                if bands:raise ValueError('Test spatial and frequency guidance separately before combining')
                epsilon=((1-spatial_weights)*vv+spatial_weights*av).to(z.dtype)
            pre_step_z=z
            step=scheduler.step(epsilon,t,z,eta=0)
            background_log=None
            bg_settings=cfg.get('background_consistency')
            if bg_settings and i>=int(bg_settings.get('start_fraction',.2)*cfg['steps']) and i%bg_settings.get('every',5)==0:
                if spatial_weights is None or stride%8:raise ValueError('Background consensus requires a spatial mask and aligned stride')
                clean=step.pred_original_sample[0].permute(1,0,2,3).float()
                improved,background_log=background_consensus(clean,mask[0].permute(1,0,2,3),stride//8,bg_settings.get('strength',.25))
                previous_t=int(t)-scheduler.config.num_train_timesteps//scheduler.num_inference_steps
                alpha_previous=scheduler.alphas_cumprod[previous_t] if previous_t>=0 else scheduler.final_alpha_cumprod
                delta=(improved-clean).permute(1,0,2,3)[None]
                step.prev_sample=(step.prev_sample.float()+alpha_previous.sqrt().to(z.device)*delta).to(z.dtype)
            video_clean=None
            if cfg.get('two_coordinate_guidance') and i>=int(.65*cfg['steps']) and i%cfg.get('consistency_every',10)==0:
                alpha=scheduler.alphas_cumprod[t].to(z.device)
                video_clean=((z.float()-(1-alpha).sqrt()*vv.float())/alpha.sqrt())[0].permute(1,0,2,3).to(self.decode_device)
            z=step.prev_sample
            chroma_log=None
            chroma=cfg.get('joint_chroma_projection')
            if chroma and i in chroma.get('steps',[50,55,60,65,70,74]):
                if not 0<weight<1:raise ValueError('Joint chroma projection requires both active priors')
                from .joint_chroma import project_joint_chroma
                alpha=scheduler.alphas_cumprod[t].float().to(self.video_device)
                # Derive both estimates from the SAME pre-step noisy state.
                visual_estimate=(pre_step_z.float()-(1-alpha).sqrt()*vv.float())/alpha.sqrt()
                clean=step.pred_original_sample[0].permute(1,0,2,3).float().to(self.decode_device)
                improved,chroma_log=project_joint_chroma(self.vaes['auffusion'],clean,
                    visual_estimate[0].permute(1,0,2,3).to(self.decode_device),chroma.get('strength',1.))
                previous_t=int(t)-scheduler.config.num_train_timesteps//scheduler.num_inference_steps
                alpha_previous=scheduler.alphas_cumprod[previous_t] if previous_t>=0 else scheduler.final_alpha_cumprod
                projected=improved.permute(1,0,2,3)[None].to(self.video_device)
                z=corrected_ddim_step(z,step.pred_original_sample,projected,alpha_previous,chroma.get('max_rms',.12))
            semantic_log=None
            if semantic and i in semantic.get('steps',[50,55,60,65,70,74]):
                clean=step.pred_original_sample[0].permute(1,0,2,3).float().to(self.decode_device)
                guide=self.semantic_guide.guide_sequence if semantic.get('playback_objective') else self.semantic_guide.guide
                extra={'stride':stride,'crossfade_seconds':cfg.get('crossfade_seconds',1.28)} if semantic.get('playback_objective') else {}
                improved,semantic_log=guide(self.vaes['auffusion'],self.vocoder,clean,semantic_captions,
                    mask=mask[0].permute(1,0,2,3) if spatial_weights is not None else None,
                    visible_width=width-cfg.get('crop_right',32),playback_column=cfg.get('playback_column'),
                    duration=semantic.get('duration',1.28),step_rms=semantic.get('step_rms',.04),**extra)
                previous_t=int(t)-scheduler.config.num_train_timesteps//scheduler.num_inference_steps
                alpha_previous=scheduler.alphas_cumprod[previous_t] if previous_t>=0 else scheduler.final_alpha_cumprod
                projected=improved.permute(1,0,2,3)[None].to(self.video_device)
                z=corrected_ddim_step(z,step.pred_original_sample,projected,alpha_previous,semantic.get('step_rms',.04))
            overlap_log=None
            if video_clean is not None:
                clean=step.pred_original_sample[0].permute(1,0,2,3).float().to(self.decode_device)
                improved,overlap_log=guide_two_coordinates(self.vaes['auffusion'],clean,video_clean,
                    stride=cfg.get('stride',16),visible_width=width-cfg.get('crop_right',32),
                    step_rms=cfg.get('consistency_step_rms',.01),visual_weight=cfg.get('consistency_visual_weight',.5))
                previous_t=int(t)-scheduler.config.num_train_timesteps//scheduler.num_inference_steps
                alpha_previous=scheduler.alphas_cumprod[previous_t] if previous_t>=0 else scheduler.final_alpha_cumprod
                projected=improved.permute(1,0,2,3)[None].to(self.video_device)
                z=corrected_ddim_step(z,step.pred_original_sample,projected,alpha_previous,cfg.get('consistency_step_rms',.01))
            if cfg.get('overlap_step_rms',0)>0 and i>=int(.6*cfg['steps']) and i%cfg.get('overlap_every',5)==0:
                clean=step.pred_original_sample[0].permute(1,0,2,3).float().to(self.decode_device)
                improved,overlap_log=guide_generated_overlap(self.vaes['auffusion'],clean,
                    stride=cfg.get('stride',16),visible_width=width-cfg.get('crop_right',32),step_rms=cfg['overlap_step_rms'])
                previous_t=int(t)-scheduler.config.num_train_timesteps//scheduler.num_inference_steps
                alpha_previous=scheduler.alphas_cumprod[previous_t] if previous_t>=0 else scheduler.final_alpha_cumprod
                projected=improved.permute(1,0,2,3)[None].to(self.video_device)
                z=corrected_ddim_step(z,step.pred_original_sample,projected,alpha_previous,cfg['overlap_step_rms'])
            canvas_log=None
            if canvas_settings and (i==len(scheduler.timesteps)-1 or
                    i>=int(canvas_settings.get('start_fraction',.4)*cfg['steps']) and
                    (i%canvas_settings.get('every',3)==0 or i>=cfg['steps']-canvas_settings.get('last_every_step',5))):
                from .spectral_canvas import constrain_clean_sequence
                clean=step.pred_original_sample[0].permute(1,0,2,3).float().to(self.decode_device)
                canvas_refiner=None
                canvas_prior=canvas_settings.get('global_audio_prior')
                if canvas_prior:
                    from .shared_canvas_prior import refine_audio_canvas
                    canvas_refiner=lambda common:refine_audio_canvas(common,self.vaes['auffusion'],self.audio,audio_embed,
                        audio_t,scheduler.alphas_cumprod[t],seed+900000,
                        canvas_prior.get('guidance',cfg['audio_guidance']),canvas_prior.get('blend',.5))
                improved,shared_rgb,shared_canvas,canvas_log=constrain_clean_sequence(
                    self.vaes['auffusion'],clean,stride,canvas_settings.get('chroma_strength',1.),
                    canvas_settings.get('preserve_display_contrast',False),canvas_refiner)
                previous_t=int(t)-scheduler.config.num_train_timesteps//scheduler.num_inference_steps
                alpha_previous=scheduler.alphas_cumprod[previous_t] if previous_t>=0 else scheduler.final_alpha_cumprod
                delta=improved.permute(1,0,2,3)[None].to(self.video_device).float()-step.pred_original_sample.float()
                uncapped_rms=float(delta.square().mean().sqrt())
                cap=canvas_settings.get('feedback_max_rms')
                if cap is not None:
                    if not 0<cap<=2:raise ValueError('Invalid shared-canvas latent feedback cap')
                    delta*=min(1.,cap/max(uncapped_rms,1e-12))
                z=(step.prev_sample.float()+alpha_previous.sqrt().to(delta.device)*delta).to(z.dtype)
                canvas_log['terminal_pixel_state']=i==len(scheduler.timesteps)-1
                canvas_log['uncapped_feedback_latent_rms']=uncapped_rms
                canvas_log['applied_feedback_latent_rms']=float(delta.square().mean().sqrt())
                canvas_log['feedback_cap']=cap
            if not torch.isfinite(z).all():raise FloatingPointError(f'Nonfinite joint latent at step {i}')
            trace.append({'step':i,'timestep':int(t),'audio_timestep':audio_t,'video_timestep':video_t,'audio_weight':weight,
                'video_prediction_rms':float(vv.float().square().mean().sqrt()),
                'audio_prediction_rms':float(av.float().square().mean().sqrt()),
                'audio_effect_on_combined_prediction_rms':float((epsilon-vv).float().square().mean().sqrt()),
                'same_latent_input':not bool(cfg.get('projected_audio_view')),'shared_evolving_latent_state':True})
            if bands:trace[-1]['frequency_guidance']=bands
            if spatial_weights is not None and 0<weight<1:trace[-1]['spatial_audio_guidance']={**cfg['spatial_audio_guidance'],
                'min_weight':float(spatial_weights.min()),'max_weight':float(spatial_weights.max()),'mean_weight':float(spatial_weights.mean())}
            if background_log:trace[-1]['background_consistency']=background_log
            if audio_consistency_log:trace[-1]['audio_clean_consensus']=audio_consistency_log
            if projected_audio_log:trace[-1]['projected_audio_view']=projected_audio_log
            if overlap_log:trace[-1]['overlap_guidance']=overlap_log
            if semantic_log:trace[-1]['semantic_audio_guidance']=semantic_log
            if chroma_log:trace[-1]['joint_chroma_projection']=chroma_log
            if canvas_log:trace[-1]['shared_spectrum_constraint']=canvas_log
            if canvas_log and canvas_log.get('shared_canvas_audio_prior'):
                trace[-1]['same_latent_input']=False
                trace[-1]['main_video_audio_predictions_share_latent']=True
                trace[-1]['additional_audio_view']='current generated pixel consensus, encoded and re-noised at the same noise level'
        np.save(out/'latents.npy',z.cpu().numpy())
        raw=[]
        vae=self.vaes['auffusion']
        if canvas_settings:
            if shared_rgb is None or not trace[-1].get('shared_spectrum_constraint',{}).get('terminal_pixel_state'):
                raise RuntimeError('Missing terminal constrained generation state')
            raw=shared_rgb[:,:,:width-cfg.get('crop_right',32)]
        else:
            for latent in z[0].permute(1,0,2,3):
                rgb=(vae.decode(latent[None].float().to(self.decode_device)/vae.config.scaling_factor).sample/2+.5).clamp(0,1)[0]
                raw.append(rgb.cpu().permute(1,2,0).numpy())
            raw=np.stack(raw)[:,:,:width-cfg.get('crop_right',32)]
        # Interpolation uses the jointly generated frames themselves. There is no
        # audio-target projection before or after interpolation.
        preserve_rgb=bool(cfg.get('preserve_rgb',False))
        shared_audit=None
        if canvas_settings:
            from .spectral_canvas import render_shared_frames
            from .shared_spectrum import stitch_rgb_spectrogram
            canonical,canvas_sums=render_shared_frames(shared_rgb,shared_canvas,factor,stride,
                width-cfg.get('crop_right',32),canvas_settings.get('precision_bits',8),
                canvas_settings.get('preserve_display_contrast',False))
            verified,shared_audit=stitch_rgb_spectrogram(canonical,stride//factor,cfg.get('playback_column'))
            if not np.array_equal(verified,canvas_sums):raise ArithmeticError('Export differs from generated shared canvas')
            interpolated=canonical.astype(np.float32)/65535.
            gray=torch.from_numpy(canonical.sum(-1,dtype=np.uint32).astype(np.float32)/196605.)
            np.save(out/'generated_shared_channel_sum.npy',canvas_sums)
            raw=interpolated[::factor]
        else:
            interpolated=interpolate(raw,factor).clip(0,1)
            gray=torch.from_numpy(interpolated.mean(-1)).clamp(0,1)
        np.save(out/'native_rgb.npy',raw)
        if not preserve_rgb:del interpolated
        timeline=Timeline(len(gray),gray.shape[-1],stride//factor,cfg.get('playback_column'))
        for d in ['frames','display']:(out/d).mkdir()
        lo,hi=(float(interpolated.min()),float(interpolated.max())) if preserve_rgb else (float(gray.min()),float(gray.max()))
        if canvas_settings:lo,hi=0.,1.
        for k,frame in enumerate(gray):
            if preserve_rgb:
                from .color_frames import save_rgb16
                save_rgb16(out/f'frames/{k:04d}.png',interpolated[k])
                display=np.clip((interpolated[k]-lo)/max(hi-lo,1e-8),0,1)
                Image.fromarray(np.rint(display*255).astype(np.uint8),'RGB').save(out/f'display/{k:04d}.png')
            else:
                save_gray(out/f'frames/{k:04d}.png',frame.numpy(),bits=16)
                save_gray(out/f'display/{k:04d}.png',(frame.numpy()-lo)/max(hi-lo,1e-8))
        np.save(out/'frames_float.npy',gray.numpy())
        timing=timeline.metadata()
        timing['canonical_pixel_format']='rgb16' if preserve_rgb else 'gray16'
        timing['audio_color_reduction']='arithmetic_mean_of_normalized_RGB_channels' if preserve_rgb else 'grayscale_intensity'
        if cfg.get('audio_reconstruction')=='local_waveform_overlap_add':
            timing['audio_reconstruction']={'method':'local_waveform_overlap_add','frame_subsample':factor,
                'crossfade_seconds':cfg.get('crossfade_seconds',1.28),'peak_limit':.95}
            if cfg.get('level_calibration'):
                timing['audio_reconstruction']['level_calibration']=cfg['level_calibration']
        if canvas_settings:
            timing['audio_reconstruction']={'method':'shared_spectrogram_single_vocoder','all_frames_required':True,'peak_limit':.95,
                'overlap_policy':'reject disagreements; never average or blend conflicting frame spectra'}
            timing['canonical_effective_precision_bits']=canvas_settings.get('precision_bits',8)
            timing['shared_spectrum']=True
            if cfg.get('level_calibration'):timing['audio_reconstruction']['level_calibration']=cfg['level_calibration']
        (out/'timeline.json').write_text(json.dumps(timing,indent=2)+'\n')
        audio_metrics=save_audio(out,self.vocoder,str(self.decode_device))
        sheet=Image.new('RGB',(gray.shape[-1]*2,840),'#eee');draw=ImageDraw.Draw(sheet)
        for j,k in enumerate(np.linspace(0,len(gray)-1,6,dtype=int)):
            x=j%2*gray.shape[-1];y=j//2*280
            sheet.paste(Image.open(out/f'display/{k:04d}.png'),(x,y+24))
            draw.text((x+8,y+5),f'{k/float(timeline.fps):.2f}s / frame {k}',fill='black')
        sheet.save(out/'contact-sheet.jpg',quality=95)
        is_joint=0<cfg['audio_weight']<1
        record={'stage':2,'mode':'joint_video_audio' if is_joint else ('video_control' if cfg['audio_weight']==0 else 'audio_control'),'method':'shared-state video/audio denoising with projected audio-time view' if cfg.get('projected_audio_view') else 'shared-latent video/audio noise composition',
            'joint_video_audio_diffusion':is_joint,'recoverability_enforced_by_construction':False,
            'external_audio_target':None,'post_generation_spectral_projection':False,
            'created_utc':datetime.now(timezone.utc).isoformat(),'prompt':prompt,'seed':seed,'config':cfg,
            'timeline':timing,'diffusion_frames':frames,'interpolated_or_held_frames':len(gray)-frames,
            'sampling_trace':trace,'compatibility':self.compatibility,'motion_adapter':self.model_manifest,
            'image_backbone':self.image_model,
            'geometry_condition':prompt.get('depth_control'),
            'geometry_control_sha256':hashlib.sha256((control/'control.npy').read_bytes()).hexdigest() if self.controlnet is not None else None,
            'geometry_foreground_sha256':hashlib.sha256((control/'foreground.npy').read_bytes()).hexdigest() if spatial_weights is not None else None,
            'controlnet_model':self.controlnet_manifest if self.controlnet is not None else None,
            'audio_prior_adapter':getattr(self,'audio_prior_adapter',None),
            'geometry_condition_role':'depth only; no rendered appearance or audio is composited' if self.controlnet is not None else None,
            'language_conditioning':'per-frame timed text in spatial cross-attention and audio denoising; unchanged temporal attention' if prompt.get('schedule') else 'one image caption and one audio caption for the sequence',
            'motion_adapter_weight_file':'diffusion_pytorch_model.safetensors',
            'temporal_denoising_contexts':context_windows(frames),
            'learned_temporal_prior_enabled':not self.disable_temporal_prior,
            'long_sequence_method':'overlapping motion-context predictions on one evolving latent sequence' if frames>25 else None,
            'joint_anchor':anchor_source,'joint_sequence_source':sequence_source,'denoising_start_step':start_step,
            'initial_noise_sha256':hashlib.sha256(initial.numpy().tobytes()).hexdigest(),
            'initial_noise_source':initial_noise_source,
            'audio_metrics':audio_metrics,'temporal_metrics':temporal_metrics(gray,torch.stack([image_to_logmel(f) for f in gray]),timeline.stride),
            'display_range':{'min':lo,'max':hi,'fixed_across_all_frames':True,'common_RGB_channel_range':preserve_rgb},
            'canonical_color':{'preserve_rgb':preserve_rgb,'source':'jointly decoded and interpolated RGB; no posthoc colorization' if preserve_rgb else 'mean of jointly decoded RGB','png_bit_depth':16,'audio_reduction':timing['audio_color_reduction']},
            'visible_physical_gpus':os.environ['CUDA_VISIBLE_DEVICES'],
            'generation_seconds':time.perf_counter()-started,
            'peak_vram_mib':{str(d):torch.cuda.max_memory_allocated(d)/2**20 for d in {self.video_device,self.audio_device,self.decode_device}},
            'source_sha256':SOURCE_SHA256_AT_IMPORT,
            'limitations':['Experimental motion/audio score composition; quality must be evaluated.',
                'Overlapping windows need not encode identical audio; final consensus is measured.',
                'Interpolation is post-generation motion smoothing, not extra diffusion frames.']}
        if canvas_settings:
            record.update(method='joint denoising with a hard shared spectral canvas and frame-specific chroma',
                shared_spectrum_constraint=shared_audit,
                spectral_overlap_enforced_by_construction=True,
                latent_role='approximate VAE feedback state; final frames come from the terminal constrained pixel state',
                interpolation_role='optical-flow chroma interpolation with means read from the generated shared canvas',
                interpolation_flow_guide='encoded weighted RGB contrast' if canvas_settings.get('preserve_display_contrast') else 'arithmetic RGB mean',
                canonical_color={'preserve_rgb':True,'source':'in-loop shared mean and moving chroma; no external sound or image target',
                    'png_bit_depth':16,'effective_precision_bits':canvas_settings.get('precision_bits',8),
                    'audio_reduction':'exact integer RGB sum divided once by196605'},
                limitations=['Exact shared decoder input does not imply perfect neural-vocoder inversion or recognizable engine sound.',
                    'Full-frame overlap forces grayscale scrolling; independently moving appearance is restricted to chroma.',
                    'VAE feedback is approximate; its residual is recorded at every projection.',
                    'The ordinary MP4 is a compressed viewing copy; exact pixel recovery requires a verified lossless source.'])
        (out/'manifest.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
        print('Completed',out,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--scenes',nargs='+')
    args=p.parse_args()
    physical=os.environ.get('CUDA_VISIBLE_DEVICES','')
    if re.fullmatch(r'(?:[0-9]+|GPU-[a-fA-F0-9-]+|MIG-[a-zA-Z0-9/-]+)', physical) is None:
        p.error('Set CUDA_VISIBLE_DEVICES to one available authorized GPU index or UUID')
    if not args.out.resolve().is_relative_to(ROOT):p.error('Output must stay inside project')
    cfg=json.loads(args.config.read_text())
    options={'image_model':cfg.get('image_model','sd15'),'audio_motion':cfg.get('audio_motion',False),'depth_control':cfg.get('depth_control',False),'controlnet_model':cfg.get('controlnet_model','controlnet_depth')}
    sampler=JointVideoSampler('cuda:0','cuda:0','cuda:0',**options)
    if cfg.get('audio_lora'):
        if cfg.get('audio_motion'):raise ValueError('The audio adapter was trained for the 2D Auffusion branch')
        from .audio_lora import load_audio_lora
        adapter_path=(ROOT/cfg['audio_lora']).resolve()
        if not adapter_path.is_relative_to(ROOT):raise ValueError('Audio adapter must stay inside project')
        sampler.audio_prior_adapter={
            'path':str(adapter_path.relative_to(ROOT)),
            'scale':cfg.get('audio_lora_scale',1.),
            'checkpoint_sha256':hashlib.sha256((adapter_path/'adapter.safetensors').read_bytes()).hexdigest(),
            'record':load_audio_lora(sampler.audio.unet,adapter_path,scale=cfg.get('audio_lora_scale',1.),trainable=False)}
    for prompt in cfg['prompts']:
        if args.scenes and prompt['name'] not in args.scenes:continue
        for seed in cfg['seeds']:
            out=args.out/prompt['name']/f'seed_{seed}'
            if (out/'manifest.json').exists():continue
            sampler.generate(cfg,prompt,seed,out)


if __name__=='__main__':main()
