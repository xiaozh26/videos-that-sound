# Three more five-second scenes

These examples use the same joint grayscale generation and frame-only soundtrack decoder as the original tiger, train, dog and wave clips. They explore a moving racing car, a distant castle with firing ramparts and a moving camera, and birds moving and singing in a forest.

Each run generates 125 native frames, then drops the opening frame and freshly decodes the retained 124 grayscale frames. The viewing copy lasts 4.96 seconds at 25 fps. Its sound is computed from the saved 16-bit grayscale PNGs; the internal audio diffusion state is guidance during generation, not a separately attached soundtrack.

## Reproduce a scene

Set up the pinned environment and model weights using the main README. From the repository root, run one scene at a time on a free GPU:

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python vts.py generate \
  --config configs/new_short/racing-car-v1.json \
  --out outputs/my-racing-car

CUDA_VISIBLE_DEVICES=0 .venv/bin/python vts.py generate \
  --config configs/new_short/castle-exterior-v4.json \
  --out outputs/my-castle-cannon

CUDA_VISIBLE_DEVICES=0 .venv/bin/python vts.py generate \
  --config configs/new_short/forest-birds-v1.json \
  --out outputs/my-forest-birds
```

All three examples use 50 denoising steps and the existing pretrained models. No extra checkpoint or training dataset is required. The visual and audio prompts, random seeds and feedback settings are recorded in the configs. Generation produces `native/` with its latent and provenance, and `result/` with canonical grayscale frames, timeline, reconstructed WAVs, MP4 and lossless MKV. Use a new output path for every run.

The car and birds use the original feedback settings. The castle starts feedback at 40% of the sampling schedule instead of 50%, and increases the pixel-proposal RMS cap from 0.25 to 0.35 and the native video-feedback cap from 0.5 to 0.65. Its wooded background and pale foreground were chosen after a bright-sky version lost cannon identity and a night version became unreadable. A repeated-cannon prompt provides sound activity through more of the clip. These are generation-time changes; the grayscale readout and original vocoder stay the same.

To decode a finished scene again without a GPU:

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python vts.py decode \
  --sequence outputs/my-racing-car/result \
  --out outputs/my-racing-car-redecoded
```

Independent native-latent and frame/audio/container checks use the same scripts documented in the [longer-demo guide](ten-second-demos.md). The short native sampler uses `scripts/verify_wan_native_latent.py` rather than the continuation checker.

## Review limits separately from reconstruction

A passing pixel or audio reconstruction check establishes that the soundtrack came from the generated frames. It does not guarantee that a cannon boom happens at the exact muzzle-flash instant, that an engine has the desired timbre, or that each bird remains anatomically correct. Prompts describe the intended action; the packaged manifest records what the selected outputs actually show and where they fall short.

The MP4s are lossy viewing copies. Reconstruct exact sound from the canonical frames and timeline created by the generation commands, not by extracting compressed MP4 pixels. Fixed seeds help repeat an experiment within the tested environment; they do not promise identical output on every GPU or library version.
