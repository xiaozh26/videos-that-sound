"""Pinned Auffusion and HiFiGAN loading; pretrained weights stay frozen."""
import json
import torch
from diffusers import DDIMScheduler, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer
from . import ROOT
from .representation import HOP, N_MELS, SAMPLE_RATE
from .vendor_hifigan import Generator, get_config

def model_path(name):
    path = ROOT / "models" / name
    if not (path / "manifest.json").exists():
        raise FileNotFoundError(f"Missing verified {name} checkpoint. Run the checkpoint download script")
    return path


class Branch:
    def __init__(self, name, device):
        if name != 'auffusion':
            raise ValueError('This release uses the pinned Auffusion audio branch')
        self.device = torch.device(device)
        path = model_path(name)
        self.unet = UNet2DConditionModel.from_pretrained(
            path, subfolder="unet", torch_dtype=torch.float16, local_files_only=True, use_safetensors=False,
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
    """The exact small DDIM schedule configuration used for these demos.

    The arrays also match the pinned Auffusion checkpoint's schedule. Keeping
    this configuration avoids downloading unrelated Stable Diffusion weights.
    """
    return DDIMScheduler.from_config(json.loads((ROOT/'configs/audio_scheduler.json').read_text()))
