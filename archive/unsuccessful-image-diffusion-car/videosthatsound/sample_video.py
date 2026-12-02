"""Stage 2: causal visual-spectrogram sequences with explicit overlapping audio time."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

from . import ROOT
from .models import load_scheduler
from .overlap import Timeline, temporal_metrics
from .representation import image_to_logmel
from .sample_image import ImageSampler, save_gray, source_digest
from .video_audio import save_audio

MODES = ("independent", "correlated", "warmstart", "temporal", "anchored", "frozen", "scroll")


def transport_latent(latent, shift, visible_width):
    """Shift valid content in audio time; do not wrap or drag the padded tail inward."""
    if shift <= 0 or shift >= visible_width:
        raise ValueError("Invalid latent shift")
    result = latent.clone()
    result[..., :visible_width - shift] = latent[..., shift:visible_width]
    return result


def corrected_ddim_step(previous_sample, original_sample, projected_sample, alpha_previous, max_rms):
    """Keep DDIM's estimated noise direction while replacing its clean-sample term."""
    delta = projected_sample.float() - original_sample.float()
    rms = delta.square().mean().sqrt()
    delta *= min(1.0, max_rms / max(float(rms), 1e-8))
    return (previous_sample.float() + alpha_previous.sqrt().to(delta.device) * delta).to(previous_sample.dtype)


@torch.inference_mode(False)
@torch.enable_grad()
def gradient_projection(vae, clean, target, strength, step_rms):
    """Decoder-gradient guidance; no VAE re-encoding and no model-weight updates.

    A bounded line search prevents an update from increasing the decoded overlap
    objective. All U-Net predictions are detached; only the small clean latent
    receives gradients through the frozen decoder.
    """
    latent = clean.detach().float().clone().requires_grad_(True)
    target = target.detach().float().clone().mean(1)
    width = target.shape[-1]
    decoded = (vae.decode(latent / vae.config.scaling_factor).sample / 2 + .5).clamp(0, 1)
    loss = (decoded[..., :width].mean(1) - target).square().mean()
    grad, = torch.autograd.grad(loss, latent)
    grad_rms = grad.square().mean().sqrt()
    before = float(loss.detach())
    if not torch.isfinite(grad).all() or float(grad_rms) < 1e-12:
        return clean, {"loss_before": before, "loss_after": before, "accepted_step_rms": 0.0}
    direction = grad / grad_rms
    with torch.no_grad():
        for attempt in range(4):
            amount = step_rms * strength / (2 ** attempt)
            candidate = latent.detach() - amount * direction
            rendered = (vae.decode(candidate / vae.config.scaling_factor).sample / 2 + .5).clamp(0, 1)
            after = float((rendered[..., :width].mean(1) - target).square().mean())
            if after <= before:
                return candidate, {"loss_before": before, "loss_after": after, "accepted_step_rms": amount}
    return clean, {"loss_before": before, "loss_after": before, "accepted_step_rms": 0.0}


class VideoSampler:
    def __init__(self, device):
        self.base = ImageSampler(device)
        self.device = torch.device(device)
        self.vae = self.base.vaes["auffusion"]
        self.anchors = {}

    @torch.inference_mode()
    def anchor(self, image_cfg, prompt, seed, anchor_root="outputs/stage1"):
        key = (prompt["name"], seed, anchor_root)
        if key not in self.anchors:
            path = ROOT / anchor_root / prompt["name"] / "joint" / f"seed_{seed}"
            if not path.resolve().is_relative_to(ROOT):
                raise ValueError("Anchor path must stay inside project")
            if (path / "manifest.json").exists():
                record = json.loads((path / "manifest.json").read_text())
                for name in ("height", "width", "steps", "image_guidance", "audio_guidance", "image_start_step", "audio_weight"):
                    if record["config"][name] != image_cfg[name]:
                        raise ValueError(f"Stage 1 anchor differs on {name}")
                if record["prompt"] != prompt:
                    raise ValueError("Stage 1 anchor prompt mismatch")
                latent = torch.from_numpy(np.load(path / "latent.npy")).to(self.device)
                rgb = torch.from_numpy(np.load(path / "rgb_full.npy")).to(self.device)
                origin = str(path.relative_to(ROOT))
            else:
                rgb, _, _, _, latent, _ = self.base.generate(image_cfg, prompt, seed, "joint")
                latent = torch.from_numpy(latent).to(self.device)
                rgb = rgb.to(self.device)
                origin = "generated fresh with Stage 1 sampler"
            self.anchors[key] = latent, rgb, origin
        return self.anchors[key]

    @torch.inference_mode()
    def next_frame(self, cfg, image_cfg, prompt, mode, previous_latent, previous_rgb, noise,
                   reference_latent=None, reference_rgb=None, frame_index=1):
        scheduler = load_scheduler()
        scheduler.set_timesteps(image_cfg["steps"])
        warm = mode in ("warmstart", "temporal", "anchored")
        start = int(image_cfg["steps"] * (1 - cfg["denoise_strength"])) if warm else 0
        if warm:
            visible = (image_cfg["width"] - image_cfg["crop_right"]) // 8
            clean = (transport_latent(reference_latent, frame_index * cfg["stride"] // 8, visible)
                     if mode == "anchored" else transport_latent(previous_latent, cfg["stride"] // 8, visible))
            latents = scheduler.add_noise(clean, noise, scheduler.timesteps[start].reshape(1))
        else:
            latents = noise.clone()
        image_embed = self.base.image.embeddings(prompt["image"], image_cfg["image_negative"])
        audio_embed = self.base.audio.embeddings(prompt["audio"], image_cfg["audio_negative"])
        projection_log = []
        for i in range(start, image_cfg["steps"]):
            t = scheduler.timesteps[i]
            av = self.base.audio.predict(latents, t, audio_embed, image_cfg["audio_guidance"])
            if i >= image_cfg["image_start_step"]:
                iv = self.base.image.predict(latents, t, image_embed, image_cfg["image_guidance"])
                eps = (1 - image_cfg["audio_weight"]) * iv + image_cfg["audio_weight"] * av
            else:
                eps = av
            step = scheduler.step(eps, t, latents, eta=0)
            latents = step.prev_sample
            if (mode in ("temporal", "anchored") and cfg["overlap_strength"] > 0
                    and i >= int(cfg["projection_start_fraction"] * image_cfg["steps"])
                    and (i + 1) % cfg["projection_every"] == 0):
                end = image_cfg["width"] - image_cfg["crop_right"]
                overlap = end - cfg["stride"]
                target = previous_rgb[:, :, cfg["stride"]:end][None]
                if mode == "anchored":
                    target = target.clone()
                    offset = frame_index * cfg["stride"]
                    anchor_width = max(0, min(overlap, end - offset))
                    target[..., :anchor_width] = torch.lerp(target[..., :anchor_width],
                        reference_rgb[None, :, :, offset:offset + anchor_width], cfg.get("anchor_retention", .75))
                    encoded, log = gradient_projection(self.vae, step.pred_original_sample, target,
                                                       cfg["overlap_strength"], cfg.get("gradient_step_rms", .05))
                else:
                    rgb = (self.vae.decode(step.pred_original_sample.float() / self.vae.config.scaling_factor).sample / 2 + .5).clamp(0, 1)
                    before = float((rgb[..., :overlap].mean(1) - target.mean(1)).abs().mean())
                    projected = rgb.clone()
                    projected[..., :overlap] = torch.lerp(rgb[..., :overlap], target, cfg["overlap_strength"])
                    encoded = self.vae.encode(projected * 2 - 1).latent_dist.mode() * self.vae.config.scaling_factor
                    log = {"overlap_pixel_error_before_projection": before}
                previous_t = int(t) - scheduler.config.num_train_timesteps // scheduler.num_inference_steps
                alpha_previous = scheduler.alphas_cumprod[previous_t] if previous_t >= 0 else scheduler.final_alpha_cumprod
                latents = corrected_ddim_step(latents, step.pred_original_sample, encoded, alpha_previous, cfg["projection_max_latent_rms"])
                projection_log.append({"step": i, **log})
            if not torch.isfinite(latents).all():
                raise FloatingPointError(f"Nonfinite latent at step {i}")
        rgb = (self.vae.decode(latents.float() / self.vae.config.scaling_factor).sample[0] / 2 + .5).clamp(0, 1)
        return latents, rgb, projection_log, image_cfg["steps"] - start

    @torch.inference_mode()
    def generate(self, cfg, image_cfg, prompt, seed, mode, output):
        output.mkdir(parents=True, exist_ok=False)
        timeline = Timeline(cfg["frames"], image_cfg["width"] - image_cfg["crop_right"], cfg["stride"])
        anchor_latent, anchor, origin = self.anchor(image_cfg, prompt, seed, cfg.get("anchor_root", "outputs/stage1"))
        if cfg.get("mirror_anchor", False):
            # Orient the craft toward the leftward acoustic-time motion. Preserve
            # the right padding instead of flipping it into the visible image.
            anchor_latent, anchor = anchor_latent.clone(), anchor.clone()
            visible = timeline.width // 8
            anchor_latent[..., :visible] = anchor_latent[..., :visible].flip(-1)
            anchor[..., :timeline.width] = anchor[..., :timeline.width].flip(-1)
            origin += " [visible image/latent mirrored horizontally; right padding preserved]"
        previous = anchor_latent.clone()
        rgb_previous = anchor.clone()
        shape = previous.shape
        shared = torch.randn(shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float16)
        images, latents_saved, traces = [anchor[:, :, :timeline.width].mean(0).cpu()], [previous.cpu().numpy()], []
        torch.cuda.reset_peak_memory_stats(self.device)
        torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        for k in range(1, timeline.frames):
            individual = torch.randn(shape, generator=torch.Generator().manual_seed(seed + k), dtype=torch.float16)
            if mode in ("warmstart", "temporal", "anchored"):
                shift = cfg["stride"] // 8
                fill = torch.randn((*shape[:-1], shift), generator=torch.Generator().manual_seed(seed + 1000000 + k), dtype=torch.float16)
                shared = torch.cat((shared[..., shift:], fill), dim=-1)
            noise = individual if mode == "independent" else math.sqrt(cfg["rho"]) * shared + math.sqrt(1 - cfg["rho"]) * individual
            if mode == "frozen":
                rgb = anchor
                trace, steps = [], 0
            elif mode == "scroll":
                # Explicit diagnostic baseline: edge-padded pan of the first image,
                # no generative motion. This is never labeled as the temporal method.
                shift = k * cfg["stride"]
                source = anchor[:, :, :timeline.width]
                indices = (torch.arange(timeline.width, device=self.device) + shift).clamp_max(timeline.width - 1)
                rgb = source[:, :, indices]
                trace, steps = [], 0
            else:
                previous, rgb, trace, steps = self.next_frame(cfg, image_cfg, prompt, mode, previous, rgb_previous,
                                                           noise.to(self.device), anchor_latent, anchor, k)
            rgb_previous = rgb
            images.append(rgb[:, :, :timeline.width].mean(0).cpu())
            latents_saved.append(previous.cpu().numpy())
            traces.append({"frame": k, "denoising_steps": steps, "projections": trace})
            print(f"{prompt['name']} {mode} {k + 1}/{timeline.frames}", flush=True)
        torch.cuda.synchronize(self.device)
        generation_seconds = time.perf_counter() - started
        images = torch.stack(images)
        if not torch.isfinite(images).all():
            raise FloatingPointError("Nonfinite generated pixels")
        mels = torch.stack([image_to_logmel(im) for im in images])
        for directory in ("frames", "display"):
            (output / directory).mkdir()
        lo, hi = float(images.min()), float(images.max())
        for k, frame in enumerate(images):
            save_gray(output / "frames" / f"{k:04d}.png", frame.numpy(), bits=16)
            save_gray(output / "display" / f"{k:04d}.png", (frame.numpy() - lo) / max(hi - lo, 1e-8))
        np.save(output / "frames_float.npy", images.numpy())
        np.save(output / "latents.npy", np.concatenate(latents_saved))
        (output / "timeline.json").write_text(json.dumps(timeline.metadata(), indent=2) + "\n")
        audio_metrics = save_audio(output, self.base.vocoder, self.device)
        indices = sorted(set(np.linspace(0, timeline.frames - 1, min(6, timeline.frames), dtype=int).tolist()))
        sheet = Image.new("RGB", (496 * min(3, len(indices)), 152 * math.ceil(len(indices) / 3)), "#f5f2eb")
        drawing = ImageDraw.Draw(sheet)
        for j, k in enumerate(indices):
            x, y = (j % 3) * 496, (j // 3) * 152
            with Image.open(output / "display" / f"{k:04d}.png") as im:
                sheet.paste(im.convert("RGB").resize((496, 128)), (x, y + 24))
            drawing.text((x + 8, y + 5), f"frame {k} / {k / float(timeline.fps):.2f}s", fill="#232722")
        sheet.save(output / "contact-sheet.jpg", quality=94)
        record = {"stage": 2, "mode": mode, "seed": seed, "prompt": prompt,
                  "created_utc": datetime.now(timezone.utc).isoformat(), "config": cfg,
                  "image_config": image_cfg, "timeline": timeline.metadata(), "anchor": origin,
                  "display_range": {"min": lo, "max": hi, "fixed_across_all_frames": True},
                  "temporal_metrics": temporal_metrics(images, mels, timeline.stride),
                  "audio_metrics": audio_metrics, "generation_seconds_excluding_anchor": generation_seconds,
                  "peak_vram_mib": torch.cuda.max_memory_allocated(self.device) / 2**20,
                  "visible_physical_gpus": os.environ.get("CUDA_VISIBLE_DEVICES"),
                  "source_sha256": source_digest(), "compatibility": self.base.compatibility,
                  "sampling_trace": traces,
                  "limitations": ["No learned video motion prior; this is a causal image-diffusion extension.",
                                  "Strong overlap agreement favors horizontal translation; scrolling/frozen controls quantify this.",
                                  "Short soundtrack is a centered crop of longer acoustic contexts; no speed change.",
                                  "Human audio and motion-quality judgments remain pending."],
                  "models": {n: {k: json.loads((ROOT / 'models' / n / 'manifest.json').read_text())[k] for k in ('repo', 'revision')}
                             for n in ('sd15', 'auffusion')}}
        pending = output / "manifest.pending.json"
        pending.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        pending.replace(output / "manifest.json")
        print(json.dumps({"saved": str(output), **record["temporal_metrics"]}), flush=True)
        return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/stage2.json")
    parser.add_argument("--scenes", nargs="+")
    parser.add_argument("--frames", type=int)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=["temporal"])
    parser.add_argument("--strengths", nargs="+", type=float)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/stage2")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    image_cfg = json.loads((ROOT / "configs/stage1.json").read_text())
    if args.frames is not None:
        cfg["frames"] = args.frames
    if cfg["stride"] % 8 or not 0 <= cfg["rho"] <= 1 or not 0 < cfg["denoise_strength"] <= 1:
        parser.error("Need stride divisible by 8, rho in [0,1], strength in (0,1]")
    Timeline(cfg["frames"], image_cfg["width"] - image_cfg["crop_right"], cfg["stride"])
    if not args.out.resolve().is_relative_to(ROOT):
        parser.error("Outputs must stay inside the project")
    scenes = [s for s in cfg["scenes"] if not args.scenes or s["name"] in args.scenes]
    if not scenes or (args.scenes and set(args.scenes) - {s["name"] for s in scenes}):
        parser.error("Unknown scene")
    jobs = []
    for scene in scenes:
        if not re.fullmatch(r"[a-z0-9_-]+", scene["name"]):
            parser.error("Invalid scene name")
        prompt = ({k: scene[k] for k in ("name", "image", "audio")} if "image" in scene and "audio" in scene
                  else next(p for p in image_cfg["prompts"] if p["name"] == scene["name"]))
        for mode in args.modes:
            for strength in (args.strengths or [cfg["overlap_strength"]]) if mode in ("temporal", "anchored") else [0]:
                if not 0 <= strength <= 1:
                    parser.error("Overlap strengths must be in [0,1]")
                resolved = {**cfg, "overlap_strength": strength, "mirror_anchor": scene.get("mirror", False)}
                variant = f"{mode}_s{round(strength * 100):03d}" if mode in ("temporal", "anchored") else mode
                destination = args.out / f"{scene['name']}_seed{scene['seed']}" / variant
                if (destination / "manifest.json").exists():
                    old = json.loads((destination / "manifest.json").read_text())
                    prior_config = {**old["config"], "mirror_anchor": old["config"].get("mirror_anchor", False)}
                    if prior_config != resolved or old["image_config"] != image_cfg:
                        raise ValueError(f"Configuration differs from existing output: {destination}")
                    print(f"Skipping completed sequence {destination}", flush=True)
                elif destination.exists():
                    raise ValueError(f"Partial sequence exists; inspect/archive before retry: {destination}")
                else:
                    jobs.append((resolved, prompt, scene["seed"], mode, destination))
    if jobs:
        sampler = VideoSampler(args.device)
        for resolved, prompt, seed, mode, destination in jobs:
            sampler.generate(resolved, image_cfg, prompt, seed, mode, destination)


if __name__ == "__main__":
    main()
