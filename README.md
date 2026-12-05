# Videos That Sound

Our CS180 project explores a simple idea: can a moving video also carry its own sound in the brightness of its frames?

We started from [Images That Sound](https://ificl.github.io/images-that-sound/), where an image also works as a spectrogram. We wanted to bring that idea to video while keeping recognizable subjects, real motion, and a continuous soundtrack. This repo keeps both the current demos and our earlier attempts, so you can see what changed along the way.

Both current branches use pretrained **Wan2.2-TI2V-5B** for video. The environmental-sound branch uses **Auffusion** and its original **HiFi-GAN** decoder. The speech branch uses **Grad-TTS** and its matching speech **HiFi-GAN**, with an adapted grayscale readout. Grad-TTS speaks supplied text; it does not replace the environmental-sound model. We keep the model weights frozen and change how the models interact during generation. The working model is this inference pipeline, its configs, and pinned pretrained weights, rather than a separately trained project checkpoint. The baseline weights are in `models.lock.json`; the optional speech setup is pinned in `scripts/setup_speech.py`.

## How the project changed

Getting a moving picture was only part of the problem. We also had to make video time and spectrogram time agree. Our [iteration story](docs/iterations.md) explains the changes, the failed attempts, and the differences from the original paper.

| Version | What we tried | What we learned |
| --- | --- | --- |
| [Starting point: static Images That Sound reproduction](archive/images-that-sound-stage1/README.md) | SD1.5 and Auffusion update one shared latent. The resulting grayscale image is a spectrogram. | A picture can carry recognizable sound, but this does not generate motion. Six original image/audio results and the preserved sampler are included. |
| [Early image-based car video](archive/unsuccessful-image-diffusion-car/README.md) | Add AnimateDiff and depth guidance to an image backbone, while still combining visual and audio denoising predictions. | The car moves, but its shape drifts and overlapping frame spectra disagree. Crossfading separately decoded audio hides some seams without fixing that inconsistency. We mark this attempt unsuccessful. |
| [Current native-video method](docs/iterations.md#3-a-video-model-and-a-new-time-representation) | Wan and Auffusion keep their own latents and exchange spectral feedback during denoising. The frame sequence contributes to one shared audio timeline. | A video model supplies motion; a revised grayscale readout makes it possible to reconstruct the complete soundtrack in one pass. This changes both the sampler and the original paper's pixel-to-time rule. |

| Where we started | Our early attempt at motion |
| --- | --- |
| [![Original static train image](archive/images-that-sound-stage1/results/train/image.png)](archive/images-that-sound-stage1/results/train/preview.mp4) | [![Early image-diffusion car experiment](archive/unsuccessful-image-diffusion-car/demo/car-poster.jpg)](archive/unsuccessful-image-diffusion-car/demo/car.mp4) |
| **[Play the static train with sound](archive/images-that-sound-stage1/results/train/preview.mp4)** — a still image, not an animated video. | **[Play the unsuccessful car attempt](archive/unsuccessful-image-diffusion-car/demo/car.mp4)** — generated motion, but inconsistent spectral overlap. |

Both archives have their own code, configs, model-download instructions, and preservation notes. They are separate from the current pipeline. The [six retained early samples](archive/images-that-sound-stage1/README.md#original-results) include bells, birds, a train, waves, fire, and rain. Some original intermediates were lost during disk cleanup; the archive explains what can be rerun and what cannot be recovered exactly.

## Color versions, with the same frame-decoded sound

The video model had already generated RGB frames; our original demos exported them in grayscale. We now also keep those original colors in the subject and background. The motion, prompts and seeds stay the same. This is a different export of the same joint generation, with a separate color-frame reader.

| Tiger | Steam train |
| --- | --- |
| [![Tiger in its original generated colors](demos/color/tiger-poster.jpg)](demos/color/tiger.mp4) | [![Steam train in its original generated colors](demos/color/train-poster.jpg)](demos/color/train.mp4) |

The [complete color gallery](docs/color-demos.md) includes all ten environmental-sound short demos and both professor speech demos, with prompts, verification records and reconstruction commands. We constrain 16-bit color rounding so that each pixel's arithmetic RGB mean exactly equals its original grayscale value. The soundtrack is then synthesized again from the saved color frames. For all 12 color versions, the recovered spectrum and waveform match the corresponding grayscale version exactly in our tested environment. The MP4s are viewing copies; exact reconstruction uses the lossless release assets.

```bash
bash scripts/setup.sh --cpu
.venv/bin/python scripts/color/decode_demo.py --demo tiger
```

## English speech from a reference image

[![Professor speaking with a grayscale-frame soundtrack](demos/speech/professor-best-project-poster.png)](demos/speech/professor-best-project.mp4)

**[Play the professor demo](demos/speech/professor-best-project.mp4)** — 4.96 seconds. The requested line is: “This is the best project I have ever seen. They should all get an A plus in the class.” A supplied image conditions the appearance, and the generated grayscale frames carry the speech. This is a synthetic project demo with a generic pretrained male voice, not an actual quotation, recording, or voice clone of the person in the image.

The video and speech states denoise together. The final soundtrack is reconstructed from saved grayscale PNGs, without reading the sentence, reference photo or internal speech state during decoding. This longer line fits close to the speech model's natural five-second duration. The words “A plus” remain slightly soft, and visible bands, brightness changes and hand blur remain. Exact lip synchronization is not enforced. The [previous project intro](demos/speech/professor-male.mp4) is also preserved.

The [speech guide](docs/speech-demo.md) explains the changed readout and gives generation and verification commands. For a CPU-only frame-decoding demo:

```bash
bash scripts/setup.sh --cpu
.venv/bin/python scripts/decode_speech_demo.py --demo professor-best-project
```

This downloads the pinned speech assets and lossless demo, extracts the video pixels, reconstructs the sound, and only then opens the archived waveform for comparison. It writes `outputs/professor-best-project-decoded/redecoded.mp4` and a verification report. The exact archive is attached to [release v0.2.3-demos](https://github.com/xiaozh26/videos-that-sound/releases/tag/v0.2.3-demos).

## Watch how we generate the video and decode its sound

[![Animated walkthrough of joint video generation and sound reconstructed from grayscale frames](demos/decode-preview.gif)](demos/decode-explainer.mp4)

**[Play the full explanation video with sound](demos/decode-explainer.mp4)** — 78 seconds, English, no voiceover. This walkthrough covers the environmental-sound branch. The animated preview above is silent. Follow the actual train run from text prompts and starting noise through joint denoising, spectral feedback, and saved grayscale frames. Then see how those frames become the soundtrack, including pixel averaging, filtering, the 112-column calculation, and the complete spectrogram playing with a moving cursor. The speech branch's additional frequency and time adaptation is described in the [speech guide](docs/speech-demo.md).

## Watch the results

These four original demos are 4.96 seconds at 25 fps. Click a preview to open its MP4.

| Tiger | Train |
| --- | --- |
| [![Tiger roaring](demos/tiger-poster.jpg)](demos/tiger.mp4) | [![Steam train approaching](demos/train-poster.jpg)](demos/train.mp4) |
| A tiger changes its head and jaw pose while growling. | A steam locomotive approaches the camera. |

| Dog | Wave |
| --- | --- |
| [![Dog running](demos/dog-poster.jpg)](demos/dog.mp4) | [![Ocean wave breaking](demos/wave-poster.jpg)](demos/wave.mp4) |
| A dog runs toward the camera with barking sounds. | A wave builds and breaks. Its audio is the weakest of these examples and still sounds fairly noise-like. |

The MP4s are convenient viewing copies. For exact reconstruction, use the lossless files attached to [release v0.1.0](https://github.com/xiaozh26/videos-that-sound/releases/tag/v0.1.0). The decoder command below downloads those files for you.

### Six more short scenes

These use the same joint generation and grayscale-frame decoder, with new prompts and seeds. The car, castle, birds and bear last 4.96 seconds; the airplane and pig last 4.92 seconds.

| Racing car | Castle and cannon |
| --- | --- |
| [![Racing car approaching and passing](demos/new-short/racing-car-poster.png)](demos/new-short/racing-car.mp4) | [![Distant castle with cannon smoke](demos/new-short/castle-cannon-poster.png)](demos/new-short/castle-cannon.mp4) |
| An approach and close pass. | An exterior camera glide and rampart smoke. |

| Forest birds | Brown bear |
| --- | --- |
| [![Birds opening their beaks and wings](demos/new-short/forest-birds-poster.png)](demos/new-short/forest-birds.mp4) | [![Brown bear turning its head and opening its jaw](demos/new-short/brown-bear-poster.png)](demos/new-short/brown-bear.mp4) |
| Head, beak and wing movement. | A head turn and widening jaw with a growling soundtrack. |

| Airplane | Pig |
| --- | --- |
| [![Airplane approaching a coastal runway](demos/new-short/airplane-short-poster.png)](demos/new-short/airplane-short.mp4) | [![Pig turning its head and sniffing](demos/new-short/pig-poster.png)](demos/new-short/pig.mp4) |
| A landing-style approach with visible size and perspective changes. | Head turns, sniffing and small posture adjustments. |

The castle is a compact fortress, and the opening cannon sound does not have a clear matched visible flash. Fast bird movements sometimes blur or reach the frame edge; the car's close pass also crops its rear. The bear's mouth stays partly open at the end, and its growl is not unambiguously bear-specific. Spectral bands and brightness changes remain visible.

The airplane approaches with its landing gear down; it does not complete the requested bank or flyby. Its opening is small and dark, and the sound is more generically engine-like in parts. The pig mostly sniffs in place rather than walking forward, with cropped opening hooves and pronounced brightness pulses. Automatic audio checks support pig sounds more consistently than jet sounds; they do not establish precise synchronization.

The [generation guide](docs/new-short-demos.md) gives the commands for all six, including lossless frame-only decoding for the airplane, pig and bear. Their [manifest](demos/new-short/manifest.json) records the actual prompts, seeds, hashes, and observed limitations; [verification results](demos/new-short/verification.json) record the separate source and soundtrack checks. The airplane and pig each pass the original native-source check and all nine checks on their published frames, sound and lossless container. The bear also passes all nine PNG/audio/container checks, but its independent final-latent-to-RGB replay has a small unresolved numerical mismatch, so that source check is **not a pass**. The guide gives the measured errors and retries.

These are lossy viewing copies. Generate the canonical PNGs with the supplied configs to repeat the exact-pixel decoding checks. A successful reconstruction check does not establish realistic sound or precise event synchronization.

### A direct-overlay baseline, still decoded from frames

We also tried the obvious shortcut: generate a train video and a train spectrogram independently, paste the spectrum onto the finished video, then decode sound from the resulting grayscale frames. These are deliberately **post-generation overlays**, separate from our joint method. Each plays its own freshly frame-decoded soundtrack.

| 25% spectrum | 50% spectrum | 75% spectrum |
| --- | --- | --- |
| [![25 percent train overlay](demos/baselines/train-overlay-025-poster.png)](demos/baselines/train-overlay-025.mp4) | [![50 percent train overlay](demos/baselines/train-overlay-050-poster.png)](demos/baselines/train-overlay-050.mp4) | [![75 percent train overlay](demos/baselines/train-overlay-075-poster.png)](demos/baselines/train-overlay-075.mp4) |

Compare them with the [unchanged jointly generated train](demos/train.mp4). The prompts, seeds, initial noise, duration and frame decoder match; the independent run disables all feedback during denoising. Every preset blend strength is included.

The difficulty is that the decoder reads ordinary scene brightness as sound information too. A weak overlay keeps the scene visible but distorts the spectrum. A strong overlay preserves more of the spectrum while washing out the train's contrast. Our joint method gives both models time to adjust during generation, instead of combining two finished results. In this example it preserves stronger train-sound evidence than these three blends, but that does not make it universally better than independent sound generation.

Read [why direct overlays struggle, and how joint generation differs](docs/overlay-vs-joint.md) for the same-time visual comparison, the pixel-mixing explanation, measured results and limitations. The [baseline guide](scripts/baselines/README.md) gives generation and CPU reconstruction commands and exact prompts. The [local comparison page](demos/baselines/index.html) shows all four frame-decoded videos together. Lossless overlays and their timelines are attached to [release v0.2.3-demos](https://github.com/xiaozh26/videos-that-sound/releases/tag/v0.2.3-demos).

### Longer demos

These three clips are **9.92 seconds at 25 fps**. They extend a jointly generated opening with an image-conditioned video continuation. Sound is reconstructed once from the complete retained grayscale frame sequence.

| Jet flyby | Elephant approach and call | Speedboat close pass |
| --- | --- | --- |
| [![Jet flyby](demos/ten-second/airplane-poster.png)](demos/ten-second/airplane.mp4) | [![Elephant approaching and raising its trunk](demos/ten-second/elephant-poster.png)](demos/ten-second/elephant.mp4) | [![Speedboat approaching through spray](demos/ten-second/speedboat-poster.png)](demos/ten-second/speedboat.mp4) |

These are research demos with visible limitations. The elephant's trunk rises quickly and its tip leaves the frame; the boat is tightly cropped and does not recede as prompted. The airplane's opening sound is less distinctive than its second half. Brightness changes and spectral bands remain. Each clip passed six native-source checks and nine frame/audio/container checks, but these checks establish provenance and reconstruction, not perceptual quality.

The [ten-second guide](docs/ten-second-demos.md) includes generation commands, the exact configs, independent checks, and the differences between the three recipes. [Prompts and provenance](demos/ten-second/manifest.json) and [verification summaries](demos/ten-second/verification.json) are included. These MP4s are viewing copies; to decode exact pixels, use the canonical PNGs produced by the generation commands.

## Start here if you are on the team

This repository is public. You can clone it and download the demonstration assets without a GitHub login.

You need **Linux, Python 3.11, Git, and FFmpeg**. The tested GPU setup is Linux x86_64 with an NVIDIA GPU. Reconstructing a saved demo's sound works on CPU.

```bash
git clone https://github.com/xiaozh26/videos-that-sound.git
cd videos-that-sound
```

### Option A: try the decoder without a GPU

```bash
bash scripts/setup.sh --cpu
.venv/bin/python vts.py decode-demo train
```

This downloads the pinned vocoder (about 55 MB) and the lossless train archive (about 85 MB), checks their hashes, extracts only the video frames, and reconstructs the sound from those pixels. The archived audio is read afterward only to check the result.

Open these files when it finishes:

```text
outputs/train-decoded/redecoded.mp4
outputs/train-decoded/decoded/audio.wav
outputs/train-decoded/decoded/spectrogram.png
outputs/train-decoded/verification.json
```

Replace `train` with `tiger`, `dog`, or `wave` to try the other demos. If an output directory already exists, pass a new name with `--out outputs/train-decoded-again`.

### Option B: generate a new video

```bash
bash scripts/setup.sh --gpu
.venv/bin/python vts.py download-models
CUDA_VISIBLE_DEVICES=0 .venv/bin/python vts.py generate \
  --demo tiger --out outputs/my-tiger
```

The finished clip will be at `outputs/my-tiger/result/video.mp4`. That directory also contains the canonical 16-bit grayscale PNGs, their timeline, decoded audio, and a lossless MKV. `outputs/my-tiger/native/` keeps the generation config, latent, sampling trace, and native output for debugging.

The weight download is approximately **38.5 GB**. Allow extra space for the Python environment and generated outputs. We ran the full demos on one **RTX A6000 with 48 GB VRAM**. The original runs took roughly **17–19 minutes each** and reported about **27.0 GiB peak PyTorch allocation**; total GPU usage can be higher. Smaller GPUs and other platforms have not been validated for full generation.

`setup.sh` creates a local `.venv`; it does not alter your system Python. If Python 3.11 has a different executable name, use:

```bash
VTS_PYTHON=/path/to/python3.11 bash scripts/setup.sh --cpu
```

The GPU setup pins PyTorch 2.4.1 with CUDA 12.1 and the FlashAttention build used for these demos. Model files are downloaded at fixed revisions and checked against SHA-256 hashes. The official Wan source is also checked out at a fixed commit.

### Change the prompts

There are ready-to-run configs for `tiger`, `train`, `dog`, and `wave`, plus the [six additional scenes](docs/new-short-demos.md). The visual and audio prompts are separate because they describe different parts of the same event.

For the longer airplane, elephant, and boat examples, follow the separate [opening-and-continuation recipe](docs/ten-second-demos.md).

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python vts.py generate \
  --demo tiger \
  --visual-prompt "A close-up wildlife shot of one tiger lifting its head and opening its mouth to roar, fixed camera." \
  --audio-prompt "A tiger growling and roaring." \
  --out outputs/tiger-new-prompt
```

You can also copy a JSON file from `configs/` and pass `--config configs/my-demo.json`. The full prompts used for the included clips are in those four configs and `demos/manifest.json`.

```bash
# Check a config without loading model weights.
.venv/bin/python vts.py generate --demo dog --validate-only

# Decode an HQ frame sequence again, without rerunning diffusion.
.venv/bin/python vts.py decode \
  --sequence outputs/my-tiger/result \
  --out outputs/my-tiger-audio-check

# Check the environment and run the small CPU tests.
.venv/bin/python vts.py doctor --cpu
.venv/bin/python -m pytest tests -q
```

## How generation works

This section describes the short demos. The longer demos first generate an opening this way, then use its last image to condition a new block while continuing the audio feedback. They retain the opening and append the continuation; one final latent does not represent the entire longer video. See the [continuation guide](docs/ten-second-demos.md) for that sampling loop.

Diffusion starts from noise and gradually turns it into something that matches a text prompt. At each step, the model predicts how to improve the current noisy state. Wan does this for a whole video, so neighboring frames are considered together. Its temporal attention and video VAE provide the motion; we do not animate a still image by sliding it across the screen or interpolate extra frames afterward.

Our main change is to let the video and audio models communicate during that process.

1. **Start both branches from noise.** Wan gets a video prompt and a seeded video latent. Auffusion gets an audio prompt and its own seeded latent. A latent is just a compressed representation that a model works with internally.
2. **Ask each branch for its current clean prediction.** Wan predicts a video. Auffusion predicts a spectrogram. We align their noise levels so the feedback comes from roughly comparable stages of generation.
3. **Read a spectrogram from the predicted video.** We apply the grayscale, averaging, concatenation, and time filtering described below. This makes the video prediction and audio prediction comparable as two spectrograms.
4. **Build a shared target for this step.** The demo configs use `0.98 × audio prediction + 0.02 × video readout`. This is a target calculated from the current predictions; it is not a prerecorded sound or a fixed external spectrum.
5. **Feed small corrections back into both branches.** We make bounded changes to the temporary clean predictions. We encode the original and corrected predictions with each model's own VAE, then use the difference between those encodings to adjust its latent update. Both branches then continue denoising.

The default runs use 50 steps. Feedback starts halfway through the process and is applied every three steps, including the final eligible step. The castle, bear, short airplane and pig configs start earlier, at 40%, with larger correction caps. Letting the video form its basic composition first helped preserve a visible subject and motion. The correction strength is limited so a single update does not completely replace the model's prediction.

Wan uses a flow-matching update, while Auffusion uses a diffusion update. They also have different latent formats: 48 channels for Wan and 4 for Auffusion. We therefore keep **two native latent states** and exchange information through their decoded predictions. We do not average those incompatible latents together.

After the last step, we decode the final Wan latent. Export applies ordinary grayscale conversion and 16-bit rounding. There is no final spectrogram pasted over a completed video. The internal Auffusion state provides guidance during sampling, but it never supplies the soundtrack that gets played. That soundtrack is reconstructed from the saved grayscale frames.

## How the frames become sound

A spectrogram describes sound energy over time and frequency. Here, image rows are treated as frequency positions, and columns supply time samples. The following fixed readout is part of our model design.

### 1. Average each 2 × 2 block

The HQ video has 512 × 896 pixels per frame. The sound readout uses 256 frequency rows, so we average every 2 × 2 block into one brightness value. Each frame becomes a 256 × 448 array.

For example, four normalized brightness values of roughly `0.48, 0.39, 0.95, 0.89` average to about `0.68`. We keep the actual unrounded values during decoding.

This preserves local mean brightness while reducing the image resolution. It also reduces fine pixel variation. This spatial averaging is separate from the horizontal filtering in step 3.

### 2. Join the frames in order

We concatenate the arrays left to right: frame 0, then frame 1, and so on. The 124-frame demo produces one array with:

```text
256 rows × (124 frames × 448 columns/frame)
= 256 × 55,552
```

Every retained frame contributes to the full sequence.

### 3. Filter, then resample the horizontal axis

Those 55,552 columns describe only 4.96 seconds. The original audio decoder expects one spectrogram column every 0.01 seconds, or 100 columns per second.

This is where **112** comes from:

```text
Video readout: 25 frames/s × 448 columns/frame = 11,200 columns/s
Audio decoder: 16,000 samples/s ÷ 160 samples/column = 100 columns/s

Resampling factor: 11,200 ÷ 100 = 112
```

We first apply a fixed horizontal low-pass filter, then keep one filtered column every 112 columns. Filtering reduces rapid column-to-column changes before we take fewer samples. The result has:

```text
55,552 ÷ 112 = 496 time columns
496 × 0.01 seconds = 4.96 seconds
```

The actual filter is a symmetric 2,241-tap Kaiser FIR. It uses weighted neighboring columns, including negative weights, rather than a simple average of 112 pixels. It runs across the entire joined sequence, including frame boundaries. Reflection padding is used only at the two ends of that sequence.

The ratio depends on the frame width, frame rate, and audio decoder timing. It is not a magic constant that applies to every video size.

### 4. Convert brightness to log-mel values

We map normalized grayscale brightness into the log-mel range expected by the original vocoder:

```text
log_mel = ln(1e-5) + brightness × (ln(200) − ln(1e-5))
```

The displayed spectrogram has high frequencies at the top. We reverse the row order when passing it to the model, which expects the opposite order. This is a fixed mapping, with no learned hidden decoder specific to an individual clip.

### 5. Decode the whole spectrogram once

HiFi-GAN converts the complete 256 × 496 spectrogram into **79,360 audio samples at 16 kHz**, which is exactly 4.96 seconds.

We do this once for the whole track. We do not generate an independent WAV for each video frame and try to crossfade them. The filter and vocoder can use context across frame boundaries, so there are no separate audio chunks to join. A fixed, recorded gain policy adjusts playback volume when necessary.

Each frame nominally advances the sound by 40 ms, but neighboring frames share filter and vocoder context. For that reason, decoding one frame in isolation is not guaranteed to reproduce the exact corresponding snippet from the whole soundtrack.

## Why the images can still look clear

The sound readout discards fine horizontal detail. Different detailed images can therefore have similar filtered spectrograms. That gives the video model room to preserve a tiger's face, train wheels, or moving water while the lower-resolution readout carries audio information.

This is also an important difference from the original Images That Sound method. The paper combines compatible image/audio denoising predictions in a shared latent space and treats the resulting image as a spectrogram. Our current video version uses two model-specific latent states and a fixed spatial/time readout from the frames. It is an adaptation of the idea, not an exact reproduction of the paper's representation.

## What is reproducible, and what still needs work

- **Decoding:** the lossless release archives preserve the exact grayscale pixels. `decode-demo` checks those pixels, reconstructs the waveform independently, and then compares it with the archived reference. It reports exact equality and numerical error separately. CPU kernels can differ slightly across hardware.
- **Generation:** the model revisions, prompts, seeds, scheduler, and sampling parameters are pinned. The four original configs generate 125 frames in 5 seconds. The viewing demos drop the first frame because of an opening artifact, then decode the remaining 124 frames again. Their sound is not a cropped copy of the earlier WAV.
- **Random seeds:** they make experiments repeatable within the tested setup, but different GPU kernels or library versions can still change generated pixels. We do not promise identical regenerated files on every machine.
- **Sound quality:** tiger, train, and dog are more recognizable than the wave example. Exact reconstruction proves where the sound came from; it does not guarantee convincing audio or perfect synchronization with every visible motion.
- **Representation:** the readout is deliberately lossy. It uses all the saved frame pixels, but it removes detail before audio decoding. Re-analyzing the generated waveform is not guaranteed to reproduce the original magnitude matrix exactly.

The HQ export quantizes grayscale pixels before its area average. The short demos trim one opening frame; the short airplane and pig also trim one ending frame to remove an isolated visual artifact. The longer demos trim one opening and four ending frames. Each export freshly computes the full soundtrack from its retained pixels, rather than cropping an earlier WAV. It is not claimed to be bit-identical to the unquantized, full-length prediction used inside diffusion.

See [validation notes](docs/VALIDATION.md) for the checks performed on this packaged version.

## Where things live

| Path | Purpose |
| --- | --- |
| `vts.py` | Main commands for generation, decoding, and environment checks |
| `configs/` | Short demonstration prompts and exact generation parameters |
| `configs/ten_second/` | Exact opening and continuation configs for the longer demos |
| `videosthatsound/gray_time_wan_native.py` | Current coupled sampling loop |
| `videosthatsound/joint_helpers.py` | Native-model interfaces and feedback helpers |
| `videosthatsound/gray_time_native_view.py` | Differentiable video readout and bounded proposals |
| `videosthatsound/gray_time_adapter.py` | Global time filtering and resampling |
| `videosthatsound/gray_time_hq.py` | HQ grayscale export and pixel-only audio decoder |
| `videosthatsound/joint_continuation.py` | Image-conditioned continuation with a fixed joint prefix |
| `models.lock.json` | Pretrained revisions, file sizes, and checksums |
| `demos/` | Original short viewing clips, posters, prompts, and the decoding walkthrough |
| `demos/new-short/` | Six additional short clips, prompts and verification records |
| `demos/speech/` | Professor speech demos, reference image and verification records |
| `demos/baselines/` | Frame-decoded train overlays, visual comparison and reconstruction records |
| `scripts/baselines/` | Independent generation, terminal blending and published-baseline decoding |
| `demos/ten-second/` | Three longer viewing clips, prompts, provenance, and checks |
| `demos/color/` | Color viewing copies, prompts, provenance and exact-audio checks |
| `scripts/color/` | Separate color exporter and RGB-mean frame decoder |
| `docs/iterations.md` | The path from Images That Sound to our current video representation |
| `archive/images-that-sound-stage1/` | Six original static results and an isolated shared-latent image sampler |
| `archive/unsuccessful-image-diffusion-car/` | Isolated historical car method and failure analysis |
| `ryans_experiment/` | Separate per-frame row-average readout experiment; not the decoder used by the published baseline demos |
| `tests/` | Small CPU checks for the readout, coupling, and lossless packaging |

Model weights, caches, generated runs, and the downloaded Wan source are ignored by Git. The historical archives have their own instructions and environments so they do not change the current pipeline.

## Credits

This project builds on [Images That Sound](https://ificl.github.io/images-that-sound/), [Wan2.2](https://github.com/Wan-Video/Wan2.2), [Auffusion](https://github.com/happylittlecat2333/Auffusion), and HiFi-GAN. Their pretrained models make this inference-time experiment possible.

The components have different licenses. In particular, the Auffusion checkpoint used here declares **CC-BY-NC-SA-4.0**, Wan2.2 uses **Apache 2.0**, and the retained Images That Sound vocoder implementation carries its **MIT** notice. See [third-party notices](docs/THIRD_PARTY_NOTICES.md) for the exact sources and revisions. Downloaded weights keep their original licenses.
