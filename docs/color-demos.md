# The same demos, in their original generated colors

Our video model was already generating RGB frames. We had been exporting those frames in grayscale to make the sound representation easier to inspect. These versions keep the color that was present in the original joint generation, including the background. The pose changes, camera motion, prompts and seeds are unchanged.

This is an export and decoding change, not a newly trained model or a fresh diffusion run. There is no separate colorization model. Existing spectral bands and brightness changes remain visible.

## Watch the color versions

| Tiger | Steam train |
| --- | --- |
| [![Tiger](../demos/color/tiger-poster.jpg)](../demos/color/tiger.mp4) | [![Steam train](../demos/color/train-poster.jpg)](../demos/color/train.mp4) |

Each clip keeps the exact frame interval of its grayscale counterpart. The [manifest](../demos/color/manifest.json) contains the original visual/audio prompts, seeds, duration, source indices and observed limitations. The [verification records](../demos/color/verification/) and [generation provenance](../demos/color/provenance/) are kept separately.

## Why the sound stays the same

The sound decoder uses the arithmetic mean of the red, green and blue channels. A pixel can change color while keeping this mean fixed. For example, `(0.6, 0.3, 0.3)` and `(0.4, 0.4, 0.4)` both have a mean of `0.4`.

Our native RGB output already has the correct mean. The small problem is file rounding: rounding three color channels independently can give a slightly different result from rounding their average. We therefore choose the nearest bounded RGB16 values whose sum is exactly three times the saved gray16 value:

```text
R + G + B = 3 × original_gray
```

This changes the model's native colors by at most about 1.5 steps out of 65,535 per channel. It leaves every reconstructed grayscale pixel unchanged. It does not impose a new spectrum on a finished video; the grayscale constraint was already part of that video's original joint generation.

After saving the color PNGs, we reopen them and compute their RGB mean. The environmental-sound branch then uses the same 2×2 area average, whole-sequence time filter, log-mel mapping and HiFi-GAN as before. The complete soundtrack is synthesized again from the new color files. Only afterward do we open the old audio to compare it.

The original strict grayscale decoder is unchanged. The color reader is separate and explicitly uses arithmetic RGB mean, rather than weighted television luminance or an image editor's default grayscale conversion.

## Reconstruct a soundtrack

From the repository root, with Python 3.11 and FFmpeg available:

```bash
bash scripts/setup.sh --cpu
.venv/bin/python scripts/color/decode_demo.py --demo tiger
```

The command downloads the hash-checked lossless color video and its fixed timeline, extracts its RGB16 video pixels, and reconstructs audio on CPU. It ignores the archive's audio stream during synthesis. The saved audio stream is a reference for a later verification step only.

The [asset manifest](../demos/color/canonical-assets.json) lists the available names, file hashes and expected waveform hashes. Lossless files are attached to [release v0.3.0-color](https://github.com/xiaozh26/videos-that-sound/releases/tag/v0.3.0-color). The [color code guide](../scripts/color/README.md) also explains how to export a new generation's native RGB or decode a local lossless file.

## What the checks establish

Every published variant passes independent checks of frame order, source identity, arithmetic grayscale recovery, spectrogram values, freshly reconstructed sound, and lossless video/audio readback. The comparison is against its matching grayscale version. Exact numerical equality is measured in the pinned environment; other CPU kernels can introduce small floating-point differences.

MP4 uses lossy video and AAC compression. Its pixels are not interchangeable with the canonical RGB16 frames. Use the verified lossless MKV for exact reconstruction.

Color does not improve an existing sound, repair anatomy, or establish better synchronization. The train's colors are fairly muted, and its gravel and smoke have a slight purple cast. The tiger has orange fur and green surroundings, with the same horizontal bands as before. The original grayscale demos and their limitations remain available.
