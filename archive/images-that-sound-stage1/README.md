# Our first step: Images That Sound, before video

This is the small static-image baseline we made at the start of the project. We wanted to check that we could generate a recognizable picture whose grayscale pixels also describe a sound, following [Images That Sound](https://ificl.github.io/images-that-sound/).

There is no animation in these examples. Each MP4 holds one image on screen while its sound plays. We kept them because they show where the video project started, before motion and overlapping audio windows became a problem.

## Original results

These are the six surviving joint-generation examples, all using seed 1234. Their images, audio, previews and generation records are copied unchanged from the original runs. They are a retained set, not the complete original seed sweep or a new ranking of the best outputs.

| Scene | Preview with sound | Canonical spectrum | Original record |
|---|---|---|---|
| Castle towers and bells | [Play](results/bells/preview.mp4) | [16-bit PNG](results/bells/spectrogram.png) | [Manifest](results/bells/manifest.json) |
| Train | [Play](results/train/preview.mp4) | [16-bit PNG](results/train/spectrogram.png) | [Manifest](results/train/manifest.json) |
| Rain on a window | [Play](results/rain/preview.mp4) | [16-bit PNG](results/rain/spectrogram.png) | [Manifest](results/rain/manifest.json) |
| Campfire | [Play](results/fire/preview.mp4) | [16-bit PNG](results/fire/spectrogram.png) | [Manifest](results/fire/manifest.json) |
| Garden and birds | [Play](results/garden/preview.mp4) | [16-bit PNG](results/garden/spectrogram.png) | [Manifest](results/garden/manifest.json) |
| Ocean waves | [Play](results/ocean/preview.mp4) | [16-bit PNG](results/ocean/spectrogram.png) | [Manifest](results/ocean/manifest.json) |

[![The original train image](results/train/image.png)](results/train/preview.mp4)

Each preview lasts 9.92 seconds. `image.png` is the display image; `spectrogram.png` preserves the grayscale values at 16-bit precision for decoding. Use the latter when reconstructing sound. Some examples are more abstract or noisier than others, so this archive should not be read as a claim that all six sound convincing.

## How we generated the image and sound together

We used pretrained Stable Diffusion 1.5 for the picture and Auffusion for the audio. We did not train either model. Their VAE weights and diffusion noise schedules match, which lets both denoisers work on the same latent image—the noisy internal representation that eventually becomes pixels.

The first 10 of 100 steps use the audio model alone. For the remaining steps, both models inspect the same evolving latent. We average their noise predictions with equal weights and make one update. This gives the image prompt and audio prompt a say in the same result. It does not generate a finished picture and then put a separately generated spectrum on top.

At the end, the shared VAE turns the latent into an image. Its grayscale brightness becomes log-mel magnitude: high frequencies are at the top, time runs left to right, and brighter pixels mean more energy. The brightness-to-log-mel mapping is fixed between `log(1e-5)` and `log(200)`. HiFi-GAN converts that spectrogram into a 16 kHz waveform.

One column represents 160 audio samples, or 0.01 seconds. The full image has 1,024 columns, so it describes 10.24 seconds. The original exporter decoded that full context, then removed the final 32 columns and their corresponding 0.32 seconds for the displayed result. That leaves 992 columns and 9.92 seconds.

This is the direct image-as-spectrogram representation. It does **not** average each image row across its width, as the later frame-column video experiment does. Averaging RGB channels to obtain grayscale is a separate, much simpler operation.

## Decode a saved PNG on CPU

Use this folder as a separate project. Python 3.11 is required. The environment and caches stay inside this archive, so they do not replace the current video environment.

```bash
cd archive/images-that-sound-stage1
bash scripts/setup.sh cpu
source scripts/env.sh
.venv/bin/python scripts/download_models.py --vocoder-only
.venv/bin/python scripts/decode_png.py \
  --input results/train/spectrogram.png \
  --output outputs/train-from-png.wav \
  --reference results/train/audio.wav
```

The decoder downloads about 55 MB of pinned weights. It reads the PNG, applies the fixed grayscale mapping and runs the vocoder on CPU. The optional reference WAV is read only after synthesis to measure the difference; it is never used to create the new audio. No prompt, saved latent or source waveform is needed for decoding.

One detail matters for these old files: the full 1,024-column PNG was removed during an earlier cleanup. Only the cropped 992-column PNG survives. The vocoder uses neighboring columns, so decoding this shorter PNG changes the sound near the right edge compared with decoding the full image and trimming afterward. The original audio is also stored as 16-bit PCM. The new waveform is therefore a reconstruction, not an exact recovery of the historical WAV. We measured this for all six examples in [validation.json](metadata/validation.json), including a separate comparison of the final 250 ms.

The decoder accepts only canonical 16-bit grayscale PNGs. An MP4 frame, an 8-bit display image, or a contrast-adjusted screenshot is not an interchangeable input. Existing output files are never overwritten.

## Generate a new example

For generation, install the CUDA environment and fetch both pretrained models:

```bash
cd archive/images-that-sound-stage1
bash scripts/setup.sh cuda
source scripts/env.sh
.venv/bin/python scripts/download_models.py
bash scripts/reproduce.sh 1 train 1234 outputs/train-new
```

The `1` explicitly selects an authorized GPU. Choose the index or UUID you are allowed to use; the script never chooses a second GPU. This example produces the train image and waveform under `outputs/train-new/train/joint/seed_1234/`. Use `all` instead of `train` to run all six prompts. Run `bash scripts/reproduce.sh --help` for the argument order. FFmpeg is only needed if you want to turn a new still image and WAV into a viewing MP4 yourself; generation and PNG decoding do not require it.

The pinned generation files total about 6.87 GB, with additional space needed for Python packages and outputs. Model repositories, revisions and individual file hashes are in [configs/models.json](configs/models.json). The downloader checks file hashes and does not bundle weights in Git. A decoder-only download is recorded separately and cannot be mistaken for a complete generation checkpoint.

New runs keep `spectrogram_full.png`. To preserve its right context when reconstructing a cropped 9.92-second waveform, use that full PNG and trim **after** vocoding:

```bash
.venv/bin/python scripts/decode_png.py \
  --input outputs/train-new/train/joint/seed_1234/spectrogram_full.png \
  --crop-right 32 --output outputs/train-new-from-full-png.wav
```

The code exposes image-only and audio-only controls through `python -m videosthatsound.sample_image --help`. This archive deliberately does not support the later audio-adapter experiments.

## What is preserved, and what was checked

The original media and manifests are unchanged. The code is the implementation preserved later in the project, not an exact snapshot of the whole code directory at the time these six files were generated. The original manifests retain their historical source digest; we do not replace it with a new one or claim that a fresh run will reproduce those files byte for byte.

The new setup, download and reproduction scripts make this preserved method easier to run. We also require an explicit GPU selection, remove the unsupported optional adapter path, and provide a standalone CPU decoder. None of those packaging changes alters the Stage 1 denoising equations or grayscale mapping. [archive-provenance.json](metadata/archive-provenance.json) records every copied result and the preserved or adapted source files.

Packaging checks cover source and media hashes, PNG geometry, model/config agreement, isolated imports, CLI/shell syntax and fresh CPU decoding of all six saved PNGs. We used the already cached, hash-checked vocoder for that test. We did not download weights, retrain anything or rerun image generation when preparing this archive. A fresh environment installation and a fresh GPU reproduction have not been tested as part of this packaging pass.

The next archived step is the [image-diffusion car experiment](../unsuccessful-image-diffusion-car/README.md). It adds motion, but its separate overlapping-window audio decodes do not agree on one spectrum. The [iteration notes](../../docs/iterations.md) explain how that led to the current video representation.

The vendored HiFi-GAN code comes from Images That Sound and retains its [MIT license](third_party/LICENSE.images-that-sound). The SD1.5 and Auffusion weights keep their upstream terms; their pinned README files are included in the download list. There is no newly trained checkpoint in this archive.
