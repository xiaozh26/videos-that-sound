"""Generate Stage 1 samples and controls. Run with python -m videosthatsound.sample_image."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image
import soundfile as sf
import torch
from tqdm import tqdm

from . import ROOT
from .models import Branch, compatibility_report, load_scheduler, load_vae, load_vocoder, model_path
from .representation import HOP, SAMPLE_RATE, audio_stats, image_to_logmel, logmel_to_image, waveform_to_logmel


def save_gray(path, values, bits=8):
    values = np.clip(np.asarray(values), 0, 1)
    scale, dtype = (65535, np.uint16) if bits == 16 else (255, np.uint8)
    Image.fromarray(np.rint(values * scale).astype(dtype)).save(path)


def spectral_metrics(target, measured):
    if target.shape != measured.shape:
        raise ValueError(f"Spectrogram shape mismatch: {target.shape} vs {measured.shape}")
    # Separate edge effects caused by finite-context STFT/vocoding.
    a, b = target[:, 8:-8].double().flatten(), measured[:, 8:-8].double().flatten()
    correlation = torch.corrcoef(torch.stack([a, b]))[0, 1]
    return {"logmel_mae": float((target - measured).abs().mean()),
            "logmel_mae_interior": float((a - b).abs().mean()),
            "logmel_correlation_interior": float(correlation) if torch.isfinite(correlation) else None}


def source_digest():
    h = hashlib.sha256()
    for path in sorted((ROOT / "videosthatsound").glob("*.py")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def validate_config(cfg):
    if cfg["height"] != 256 or cfg["width"] % 8 or cfg["width"] < 64:
        raise ValueError("Require height 256 and width >=64 divisible by 8")
    if not (0 <= cfg["audio_weight"] <= 1):
        raise ValueError("audio_weight must be in [0,1]")
    if not (0 <= cfg["image_start_step"] < cfg["steps"] <= 1000):
        raise ValueError("Require 0 <= image_start_step < steps <= 1000")
    if not 0 <= cfg["crop_right"] < cfg["width"] - 32:
        raise ValueError("Invalid crop_right")


class ImageSampler:
    def __init__(self, image_device="cuda:0", audio_device=None):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required for generation; CPU representation tests are available separately")
        torch.set_num_threads(4)
        self.image_device = torch.device(image_device)
        self.audio_device = torch.device(audio_device or image_device)
        self.image = Branch("sd15", self.image_device)
        self.audio = Branch("auffusion", self.audio_device)
        self.vaes = load_vae(self.image_device)
        self.vocoder = load_vocoder(self.audio_device)
        self.compatibility = compatibility_report(self.vaes)
        print("Compatibility:", json.dumps(self.compatibility), flush=True)

    @torch.inference_mode()
    def generate(self, cfg, prompt, seed, mode):
        validate_config(cfg)
        scheduler = load_scheduler()
        scheduler.set_timesteps(cfg["steps"])
        # Reference creates fp16 noise on CPU and then copies to CUDA.
        generator = torch.Generator(device="cpu").manual_seed(seed)
        latents = torch.randn((1, 4, cfg["height"] // 8, cfg["width"] // 8),
                              generator=generator, dtype=torch.float16).to(self.image_device)
        initial = latents.cpu().numpy()
        image_embed = self.image.embeddings(prompt["image"], cfg["image_negative"])
        audio_embed = self.audio.embeddings(prompt["audio"], cfg["audio_negative"])
        for i, timestep in enumerate(tqdm(scheduler.timesteps, desc=f"{prompt['name']}/{mode}/{seed}")):
            iv = av = None
            if mode == "image" or (mode == "joint" and i >= cfg["image_start_step"]):
                iv = self.image.predict(latents, timestep, image_embed, cfg["image_guidance"])
            if mode in ("audio", "joint"):
                av = self.audio.predict(latents, timestep, audio_embed, cfg["audio_guidance"]).to(self.image_device)
            if iv is not None and av is not None:
                noise = (1 - cfg["audio_weight"]) * iv + cfg["audio_weight"] * av
            else:
                noise = iv if iv is not None else av
            latents = scheduler.step(noise, timestep, latents, eta=0).prev_sample
            if not torch.isfinite(latents).all():
                raise FloatingPointError(f"Non-finite latents at step {i}")
        decoded = {}
        for name, vae in self.vaes.items():
            decoded[name] = (vae.decode(latents.float() / vae.config.scaling_factor).sample / 2 + 0.5).clamp(0, 1)[0]
        image = decoded["sd15"].float().cpu()
        spec_image = decoded["auffusion"].float().cpu()
        mel = image_to_logmel(spec_image)
        waveform = self.vocoder(mel[None].to(self.audio_device)).flatten().float().cpu().numpy()
        if len(waveform) != cfg["width"] * HOP:
            raise ValueError(f"Unexpected vocoder length {len(waveform)}")
        return image, spec_image, mel, waveform, latents.cpu().numpy(), initial

    def save(self, cfg, prompt, seed, mode, output):
        output.mkdir(parents=True, exist_ok=False)
        devices = set((self.image_device, self.audio_device))
        for d in devices:
            torch.cuda.synchronize(d)
            torch.cuda.reset_peak_memory_stats(d)
        started = time.perf_counter()
        image, spec_image, full_mel, full_wave, latents, initial = self.generate(cfg, prompt, seed, mode)
        for d in devices:
            torch.cuda.synchronize(d)
        elapsed = time.perf_counter() - started
        crop = cfg["crop_right"]
        stop = cfg["width"] - crop
        waveform = full_wave[:stop * HOP]
        mel = full_mel[:, :stop]
        gray = spec_image.mean(0)[:, :stop]
        np.save(output / "rgb_full.npy", image.numpy())
        np.save(output / "spectrogram_full.npy", full_mel.numpy())
        np.save(output / "spectrogram.npy", mel.numpy())
        np.save(output / "latent.npy", latents)
        np.save(output / "initial_noise.npy", initial)
        sf.write(output / "audio_float.wav", waveform, SAMPLE_RATE, subtype="FLOAT")
        sf.write(output / "audio.wav", waveform, SAMPLE_RATE, subtype="PCM_16")
        Image.fromarray(np.rint(image[:, :, :stop].permute(1, 2, 0).numpy() * 255).astype(np.uint8)).save(output / "image.png")
        save_gray(output / "spectrogram.png", gray.numpy(), bits=16)
        save_gray(output / "spectrogram_full.png", spec_image.mean(0).numpy(), bits=16)
        # Display-only contrast adjustment matches the role of upstream spec_colormap.
        lo, hi = float(gray.min()), float(gray.max())
        save_gray(output / "preview.png", (gray.numpy() - lo) / max(hi - lo, 1e-8))
        measured = waveform_to_logmel(torch.from_numpy(waveform))
        np.save(output / "reconstructed_spectrogram.npy", measured.numpy())
        save_gray(output / "reconstructed.png", logmel_to_image(measured, clamp=True).numpy())
        metrics = {**audio_stats(waveform), **spectral_metrics(mel, measured),
                   "generation_seconds": elapsed,
                   "peak_vram_mib": {str(d): torch.cuda.max_memory_allocated(d) / 2**20 for d in devices},
                   "image_audio_decoder_max_abs_difference": float((image - spec_image).abs().max())}
        manifests = {name: json.loads((model_path(name) / "manifest.json").read_text())
                     for name in ("sd15", "auffusion")}
        record = {
            "stage": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
            "prompt": prompt, "seed": seed, "mode": mode, "config": cfg,
            "metrics": metrics, "compatibility": self.compatibility,
            "audio_prior_adapter": getattr(self, "audio_prior_adapter", None),
            "models": {name: {k: v for k, v in manifest.items() if k != "files"} for name, manifest in manifests.items()},
            "source_sha256": source_digest(), "upstream_revision": "f74f0dafcfcd5359730f44877e629b8c9bea8d73",
            "runtime": {"torch": torch.__version__, "cuda": torch.version.cuda,
                        "visible_physical_gpus": os.environ.get("CUDA_VISIBLE_DEVICES"),
                        "devices": {str(d): torch.cuda.get_device_name(d) for d in devices},
                        "denoisers_dtype": "float16", "vae_vocoder_dtype": "float32"},
            "representation": {"full_columns": cfg["width"], "saved_columns": stop,
                               "hop_samples": HOP, "sample_rate": SAMPLE_RATE,
                               "normalization": "fixed natural log magnitude [log(1e-5),log(200)]",
                               "spectrogram_png": "16-bit grayscale, high frequencies at top",
                               "preview_png": "contrast adjusted for display only; do not decode"},
            "human_review": {"visual_recognizable": None, "audio_recognizable": None,
                             "notes": "Awaiting user listening and visual review"},
        }
        # Manifest is the completion marker; a failed run keeps its partial directory.
        pending = output / "manifest.pending.json"
        pending.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        pending.replace(output / "manifest.json")
        print(json.dumps({"saved": str(output), **metrics}), flush=True)
        return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/stage1.json")
    parser.add_argument("--prompts", nargs="+", help="Names from config")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--mode", choices=["joint", "audio", "image", "all"], default="joint")
    parser.add_argument("--device", default="cuda:0", help="Index within CUDA_VISIBLE_DEVICES")
    parser.add_argument("--audio-device", default=None)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/stage1")
    parser.add_argument("--steps", type=int, help="Override for smoke tests; scales warm start proportionally")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if args.steps:
        cfg["image_start_step"] = int(args.steps * cfg["image_start_step"] / cfg["steps"])
        cfg["steps"] = args.steps
    validate_config(cfg)
    prompts = [p for p in cfg["prompts"] if not args.prompts or p["name"] in args.prompts]
    if not prompts or (args.prompts and set(args.prompts) - {p["name"] for p in prompts}):
        parser.error("Unknown prompt name")
    seeds = args.seeds or cfg["seeds"]
    output = args.out.resolve()
    if not output.is_relative_to(ROOT):
        parser.error("Outputs must stay inside this legacy archive directory")
    modes = ["audio", "image", "joint"] if args.mode == "all" else [args.mode]
    jobs = []
    for p in prompts:
        for mode in modes:
            for seed in seeds:
                dest = output / p["name"] / mode / f"seed_{seed}"
                if (dest / "manifest.json").exists():
                    old = json.loads((dest / "manifest.json").read_text())
                    if old["config"] != cfg or old["prompt"] != p:
                        raise ValueError(f"Existing sample uses different config: {dest}; select a new --out")
                    print(f"Skipping completed sample: {dest}", flush=True)
                elif dest.exists():
                    raise ValueError(f"Partial sample directory exists: {dest}; inspect/move before retrying")
                else:
                    jobs.append((p, seed, mode, dest))
    if not jobs:
        return
    sampler = ImageSampler(args.device, args.audio_device)
    if cfg.get('audio_lora'):
        from .audio_lora import load_audio_lora
        adapter_path=(ROOT/cfg['audio_lora']).resolve()
        if not adapter_path.is_relative_to(ROOT):raise ValueError('Audio adapter must stay inside project')
        sampler.audio_prior_adapter={
            'path':str(adapter_path.relative_to(ROOT)),
            'scale':cfg.get('audio_lora_scale',1.),
            'checkpoint_sha256':hashlib.sha256((adapter_path/'adapter.safetensors').read_bytes()).hexdigest(),
            'record':load_audio_lora(sampler.audio.unet,adapter_path,scale=cfg.get('audio_lora_scale',1.),trainable=False)}
    for prompt, seed, mode, dest in jobs:
        sampler.save(cfg, prompt, seed, mode, dest)


if __name__ == "__main__":
    main()
