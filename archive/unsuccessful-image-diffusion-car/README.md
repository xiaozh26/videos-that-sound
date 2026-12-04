# An earlier car experiment — unsuccessful

This is an archive of an approach we tried before the current model. The car moves, and its frames were used to make the sound, but the overlapping frame spectra did not agree. We kept the example because it explains an important mistake in our first attempt to extend Images That Sound to video.

It follows our [first static Images That Sound reproduction](../images-that-sound-stage1/README.md). The [full iteration story](../../docs/iterations.md) explains how this attempt led to the current native-video model and a different time representation.

[![Earlier image-diffusion car](demo/car-poster.jpg)](demo/car.mp4)

[Watch the original uploaded car clip](demo/car.mp4) · [Recovered generation record](metadata/pilot-manifest.json) · [Identification evidence](metadata/temporal-fingerprint.json)

The clip is 10.24 seconds long, at 480 × 256 and 25 fps. The car's body, roof and wheels change during the shot. It is an unsuccessful previous attempt, not one of the current demos.

## Which experiment is this?

The uploaded clip strongly matches our first grayscale car pilot, seed 8201. Comparing the 255 consecutive frame-difference measurements in the uploaded MP4 with the recovered pilot record gives a correlation of 0.9956. The later hardtop revision scores 0.8895. The visible change from a modern coupe into an older convertible-like car also matches our original review.

This is strong identification evidence, but it is not an exact file-hash match to the original export. We retained the uploaded MP4 exactly as supplied. Its SHA256 is `08b8cc8500a760dad00a9b50ab9ad1f88b951bc33664f19734eeeb23b623dd7c`.

The original manifests and timelines were recovered from a metadata archive and are included unchanged. The old canonical PNGs and standalone waveform files were removed during an earlier disk cleanup. We also no longer have the exact historical snapshot of the entire code directory. The Python modules here are the preserved implementation available now, with their individual hashes recorded in [archive-provenance.json](metadata/archive-provenance.json). New setup and runner scripts make that implementation easier to use. We do **not** claim that a fresh run will reproduce the uploaded MP4 byte for byte.

## How we generated it

We started with an SD1.5-compatible image diffusion model, Realistic Vision, and added a pretrained AnimateDiff motion adapter. The adapter lets the denoiser consider neighboring frames together. An authored 3D car path provided depth maps to a depth ControlNet, giving the car an approach, turn and pass to follow. Those depth maps contained geometry only; we did not composite their rendered appearance into the result.

At each denoising step, the visual branch and the Auffusion audio branch read the same evolving latent sequence. We combined their noise predictions before updating it. The foreground mask gave the car more visual guidance and the background more audio guidance. The image and audio models used compatible VAE weights, checked by the loader. All model weights stayed frozen; there is no independently trained car checkpoint in this archive.

The pilot generated 64 native frames with 75 denoising steps. AnimateDiff used overlapping temporal contexts within that sequence. After decoding, OpenCV's DIS optical flow filled in three frames between each pair, bringing the display rate from 6.25 fps to 25 fps. The final native frame was held for its last display interval. Those extra frames are interpolated images, not additional diffusion samples.

## How the old decoder worked, and why we moved on

Each 256-row grayscale image was interpreted as a log-mel spectrogram: high frequencies at the top, time running left to right, and brighter pixels corresponding to stronger magnitudes. The code flips the vertical axis and maps intensity linearly from `log(1e-5)` to `log(200)`. The 480 visible columns represent 4.8 seconds at 100 spectrogram columns per second. Auffusion's pretrained HiFi-GAN vocoder converts that representation into 16 kHz audio.

The problem is that the video advances much faster than those 4.8-second windows. Native frames are 0.16 seconds apart, so neighboring windows should agree over most of their width. They did not. The pilot's recorded aligned log-mel overlap error is about **0.788 natural-log units**, measured over the 256 displayed frames with a four-column offset. Exact agreement would give zero.

Our workaround was to decode the native frames separately, align their waveforms on the video timeline, and blend short portions around column 384. Each blend used a 0.64-second Hann window, normalized by the square root of the summed squared weights, followed by a peak-limiting gain. The intermediate optical-flow frames were skipped for the selected soundtrack.

That makes a continuous waveform from frame-derived sound, but it does not make the frames agree on one spectrum. Simply stitching their non-overlapping columns and running the original vocoder would not give this selected soundtrack. The blending also does not prove that the engine sounds convincing or that its changes match the car's movement. Together with the changing car identity, this is why we consider the approach unsuccessful.

The archived records do not indicate an externally supplied soundtrack or a spectrum pasted onto a finished video. The failure was the inconsistent time representation and the waveform-blending workaround.

## Try the preserved method

Use this folder as its own project. It has its own environment, caches, models and outputs, separate from the current model. You need Python 3.11, FFmpeg and a CUDA-capable NVIDIA GPU. The pinned weights total about 14.1 GB; allow additional space for the environment, caches and generated frames. No model weights are stored in Git.

```bash
cd archive/unsuccessful-image-diffusion-car
bash scripts/setup.sh
source scripts/env.sh
.venv/bin/python scripts/download_models.py
bash scripts/reproduce.sh pilot 0
```

The first command installs the older pinned environment: PyTorch 2.4.1 with CUDA 12.1, Diffusers 0.30.3 and Transformers 4.44.2. The download command fetches only files listed in [configs/models.json](configs/models.json), at fixed revisions, and checks their SHA256 hashes. It downloads the full AnimateDiff checkpoint used by the experiment; an incompatible historical fp16 variant is excluded.

The runner regenerates the 64 depth maps and foreground masks on CPU and checks both arrays against their original hashes. This avoids putting the roughly 64 MiB of raw conditioning arrays in Git. It then generates a fresh sequence and encodes its frame-derived soundtrack into a viewing MP4:

```text
outputs/pilot-reproduction/racing_car/seed_8201/video.mp4
```

Archive packaging checks confirmed that the sampler imports from this isolated directory and that CPU guide regeneration matches both original hashes. The [validation record](metadata/validation.json) states the scope of these checks. We did not download checkpoints or rerun diffusion when preparing this archive.

Use `hardtop` instead of `pilot` to try the documented later refinement. The second argument is required: choose one available GPU that you are authorized to use, by index or UUID. The `0` above is an example, not a required device. A third argument chooses another output directory. Use a new directory for each attempt.

To independently recover the old-style soundtrack from a **new run's canonical PNGs and timeline**:

```bash
source scripts/env.sh
CUDA_VISIBLE_DEVICES=-1 .venv/bin/python scripts/decode_frames.py \
  --sequence outputs/pilot-reproduction/racing_car/seed_8201 \
  --output outputs/pilot-redecoded.wav
```

This command needs the generated `frames/` directory and the downloaded vocoder. The supplied MP4 is a lossy viewing copy and is not a replacement for those canonical pixels. We have not independently reconstructed its historical soundtrack from the remaining files.

## What is included

| Path | Contents |
|---|---|
| `demo/car.mp4` | The exact user-supplied historical clip |
| `configs/pilot.json`, `configs/hardtop.json` | Configurations recovered from the original manifests |
| `configs/models.json` | Five pinned pretrained model repositories and file hashes |
| `videosthatsound/` | The minimal preserved code and its import dependencies |
| `scripts/` | Isolated setup, download, guide generation, generation and decode entry points |
| `metadata/` | Recovered records, visual review, identification evidence and archive provenance |

The underlying models are SD1.5, Realistic Vision V5.1, AnimateDiff v1.5-2, Auffusion full-no-adapter and the SD depth ControlNet. Their weights remain subject to their original model terms; the downloader retains their pinned README files. The vendored HiFi-GAN implementation comes from Images That Sound and retains its [MIT license](third_party/LICENSE.images-that-sound). The original project was the starting point for this experiment, not a claim that our video extension has the same decoding guarantee.
