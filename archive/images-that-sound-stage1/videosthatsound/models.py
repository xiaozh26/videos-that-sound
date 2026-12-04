"""Local pinned checkpoints; no implicit downloads or model training."""
import json
from pathlib import Path

import torch
from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer

from . import ROOT
from .representation import HOP, N_MELS, SAMPLE_RATE
from .vendor_hifigan import Generator, get_config


def model_path(name):
    path = ROOT / "models" / name
    if not (path / "manifest.json").exists():
        raise FileNotFoundError(f"Missing verified {name} checkpoint. Run scripts/download_models.py")
    return path


class Branch:
    def __init__(self, name, device):
        self.device = torch.device(device)
        path = model_path(name)
        extra = {"variant": "fp16", "use_safetensors": True} if name == "sd15" else {"use_safetensors": False}
        self.unet = UNet2DConditionModel.from_pretrained(
            path, subfolder="unet", torch_dtype=torch.float16, local_files_only=True, **extra,
        ).to(device).eval().requires_grad_(False)
        self.tokenizer = CLIPTokenizer.from_pretrained(path / "tokenizer", local_files_only=True)
        self.text_encoder = CLIPTextModel.from_pretrained(
            path / "text_encoder", torch_dtype=torch.float16, local_files_only=True,
        ).to(device).eval().requires_grad_(False)
        self.cache = {}

    @torch.inference_mode()
    def embeddings(self, prompt, negative=""):
        key = (prompt, negative)
        if key not in self.cache:
            tokens = self.tokenizer([negative, prompt], padding="max_length",
                                    max_length=77, truncation=True, return_tensors="pt")
            self.cache[key] = self.text_encoder(tokens.input_ids.to(self.device))[0]
        return self.cache[key]

    @torch.inference_mode()
    def predict(self, latents, timestep, embeddings, guidance):
        inputs = torch.cat([latents.to(self.device)] * 2)
        uncond, cond = self.unet(inputs, timestep.to(self.device), encoder_hidden_states=embeddings).sample.chunk(2)
        return uncond + guidance * (cond - uncond)


def load_vae(device="cuda:0"):
    # Keep each checkpoint's own decoder, even if compatibility testing establishes
    # equality. This preserves reference behavior if a future revision differs.
    result = {}
    for name in ("sd15", "auffusion"):
        result[name] = AutoencoderKL.from_pretrained(
            model_path(name), subfolder="vae", torch_dtype=torch.float32,
            local_files_only=True, use_safetensors=(name == "sd15"),
        ).to(device).eval().requires_grad_(False)
    return result


def load_vocoder(device="cuda:0"):
    path = model_path("auffusion") / "vocoder"
    config = get_config(path / "config.json")
    if (config.num_mels, config.hop_size, config.sampling_rate) != (N_MELS, HOP, SAMPLE_RATE):
        raise ValueError("Vocoder configuration does not match the representation")
    vocoder = Generator(config)
    weights = torch.load(path / "vocoder.pt", map_location="cpu", weights_only=True)
    vocoder.load_state_dict(weights["generator"], strict=True)
    vocoder.eval().remove_weight_norm()
    return vocoder.to(device=device, dtype=torch.float32).requires_grad_(False)


def load_scheduler():
    return DDIMScheduler.from_pretrained(model_path("sd15"), subfolder="scheduler", local_files_only=True)


def compatibility_report(vaes):
    paths = {name: model_path(name) for name in ("sd15", "auffusion")}
    schedulers = {name: DDIMScheduler.from_pretrained(path, subfolder="scheduler", local_files_only=True)
                  for name, path in paths.items()}
    schedule_equal = torch.equal(schedulers["sd15"].alphas_cumprod, schedulers["auffusion"].alphas_cumprod)
    states = {name: vae.state_dict() for name, vae in vaes.items()}
    weights_equal = states["sd15"].keys() == states["auffusion"].keys() and all(
        torch.equal(value, states["auffusion"][key]) for key, value in states["sd15"].items())
    scales = {name: float(vae.config.scaling_factor) for name, vae in vaes.items()}
    report = {"noise_schedules_equal": schedule_equal, "vae_weights_equal": weights_equal,
              "vae_scaling_factors": scales,
              "prediction_types": {n: s.config.prediction_type for n, s in schedulers.items()}}
    if not schedule_equal or len(set(scales.values())) != 1 or any(
        s.config.prediction_type != "epsilon" for s in schedulers.values()
    ):
        raise ValueError(f"Incompatible diffusion representations: {report}")
    if not weights_equal:
        raise ValueError(f"Shared latent space assumption failed: VAE weights differ: {report}")
    return report
