# A simple spectrum-overlay baseline

This comparison asks a fairly direct question: what if we generate the picture and sound separately, paste the sound's spectrum into the picture, and then decode that picture?

The three published clips do exactly that. Wan generates the moving train, Auffusion generates a spectrum independently, and a fixed pixel blend combines them after generation. We save the blended grayscale frames and run the normal frame decoder on those saved pixels. The soundtrack in each published overlay clip really comes from its blended frames.

The [gallery](../../demos/baselines/index.html) shows all three preset spectrum weights: 25%, 50%, and 75%, alongside the existing joint train. The [comparison explanation](../../docs/overlay-vs-joint.md) discusses the results and limitations. This is an experimental baseline, not a separately trained model.

## Decode a published clip without generating anything

Run these commands from the repository root. A CPU is enough. The helper downloads the pinned HiFiGAN weights and lossless archive when they are missing; no GitHub login is needed for public release assets.

```bash
bash scripts/setup.sh --cpu
.venv/bin/python scripts/baselines/decode_demo.py 025
```

Use `050` or `075` for the other blends. The output is `outputs/baselines/decoded-025/`, including `video.mp4`, `audio.wav`, extracted `frames/`, and `verification.json`. The helper checks the release file hashes, extracts only the video stream, reconstructs the audio from PNGs, and only then reads the archive's audio stream for comparison. Pixels must match exactly. Small CPU-kernel waveform differences are reported separately with a maximum-error tolerance of `1e-5`.

For an archive you already downloaded:

```bash
.venv/bin/python scripts/baselines/decode_demo.py 050 \
  --local-archive outputs/train-overlay-050-exact.mkv \
  --out outputs/baselines/my-050-recovery
```

The pinned sizes, URLs, pixel hashes, and waveform hashes are in [canonical-assets.json](../../demos/baselines/canonical-assets.json). Release assets are also listed in [canonical-SHA256SUMS](../../demos/baselines/canonical-SHA256SUMS). The MP4 files in Git are viewing copies; use the lossless archive for exact pixel recovery.

## Regenerate the comparison

Use the main project's GPU environment and pretrained models. These scripts do not train new weights. Choose a free GPU you are authorized to use; the example selects GPU 1. The machine running the original experiment used GPU 1, but the portable script accepts any single GPU index or UUID.

```bash
bash scripts/setup.sh --gpu
.venv/bin/python vts.py download-models
CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/baselines/generate_independent_train.py
```

This runs the published train configuration with one change: `coupling_enabled=false`. The video and audio states advance independently, with no cross-model feedback. A read-only wrapper saves the final audio latent and decoded spectrum while returning the original tensor unchanged. It checks that there was exactly one final audio capture and that all 50 sampling steps had feedback disabled.

Next, prepare the existing joint train from its pinned lossless release, then compose the baseline on CPU:

```bash
.venv/bin/python scripts/baselines/decode_demo.py joint-train
.venv/bin/python scripts/baselines/compose_train.py
.venv/bin/python scripts/baselines/build_review.py \
  --sequence outputs/baselines/train-comparison-v1
```

Open `outputs/baselines/train-comparison-v1/index.html`. It shows only the joint clip and the three frame-decoded overlays. No outer project directory, original experiment cache, or private file is required.

The compositor also accepts explicit paths for a new run and a clean generated joint result:

```bash
.venv/bin/python scripts/baselines/compose_train.py \
  --source outputs/baselines/train-independent-v1/native \
  --joint outputs/baselines/joint-train \
  --out outputs/baselines/my-comparison
```

Outputs are never silently overwritten. Pick a new name when repeating a run. The independent configuration can be checked without loading models:

```bash
.venv/bin/python scripts/baselines/generate_independent_train.py --validate-only
```

## What happens to the pixels

Each clip keeps native frames 1–124: 124 frames at 25 fps, or 4.96 seconds. The independent spectrum contributes columns 4–499 for that same interval.

Our decoder first averages each local 2×2 pixel area, so a physical 512×896 frame becomes 256×448. At 25 fps, each frame represents four 10 ms spectrum columns. The compositor uses a single global linear interpolation to expand those spectrum samples onto the dense pixel-time grid, with each source column centered every 112 effective image columns. It then repeats pixels 2×2 to recover the physical frame size.

The blend is simply:

```text
frame = (1 - alpha) * grayscale(independent_video) + alpha * expanded_spectrum
```

We round that result to 16-bit grayscale PNGs. The normal decoder reopens the saved PNGs, applies the same 2×2 area mean, global FIR/downsampling by 112, original log-mel mapping, and HiFiGAN. There is no optimizer, VAE pass, or learned compositor after the blend. HiFiGAN is the same explicitly declared audio decoder used by the main project.

The compositor checks the pixel arithmetic, equal grayscale channels, fresh PNG-only audio recovery, lossless pixels/audio, and timestamps. It also creates an alpha-0 pixel-readout control and alpha-1 spectrum-only calibration. Those are diagnostics, not extra natural-scene demos. A separately labeled external-track mux is available only with `--include-external-track-diagnostic`; it is excluded from the focused gallery and is not one of the published baseline videos.

## How to read the results

More spectrum weight generally preserves more of the independent spectrum while washing out more picture detail. The joint train also has visible bands and brightness changes. The independent spectrum is a transport reference, not perceptual ground truth; image error and audio similarity do not prove a universal winner or precise wheel/chuff synchronization.

The original comparison used exactly matching video/audio noise arrays and matching pre-feedback checkpoints. A fresh run checks those recorded initial-noise hashes. When using the canonical joint archive, the original generation arrays are not reloaded: the pinned pixel archive and recorded source evidence provide the comparison reference. The independent source did not receive an extra VAE replay; its capture/config/inactive trace hashes are recorded separately from the exact overlay reconstruction checks.

## Source provenance and small CPU checks

The runnable scripts in this directory are portable adaptations. [original-sources](original-sources/) preserves the exact capture/composer scripts used for the published experiment; those snapshots depend on its historical directory layout and are not the teammate entry points. [portability.json](portability.json) records the original and portable hashes and the adaptations. [provenance.json](../../demos/baselines/provenance.json) preserves the original experiment report, including historical relative output paths and diagnostic conditions whose media are not shipped in Git.

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q scripts/baselines/tests
```

These small tests cover interpolation alignment and a mocked final-audio capture contract without running diffusion. The published archives were also extracted and decoded on CPU for all three alphas; the results are recorded in [validation.json](validation.json).
