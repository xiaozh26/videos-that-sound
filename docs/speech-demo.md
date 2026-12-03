# A reference image, a moving video, and English from its gray pixels

The speech demo asks the same basic question as our environmental-sound videos: can the generated pictures also carry the sound? We wanted a recognizable person speaking English, which was difficult with Auffusion's general sound prompts. Grad-TTS gives us a speech-specific diffusion model that can be conditioned on an actual sentence.

The [current professor demo](../demos/speech/professor-best-project.mp4) uses the supplied reference crop and this conditioning text:

> This is the best project I have ever seen. They should all get an A plus in the class.

The pretrained speaker index is 0. The pinned upstream training list maps this index to LibriSpeech speaker 254, annotated male. This selects a generic existing voice; it does not clone the reference person's voice or apply pitch shifting. This is a synthetic demonstration, not an actual quotation or recording of the person. The actual visual prompt, seeds and correction strengths are in [the current config](../configs/speech/professor-best-project-v2.json). The [previous project intro](../demos/speech/professor-male.mp4) and [its config](../configs/speech/professor-intro.json) remain available.

## Generate it

From a fresh checkout with an available NVIDIA GPU:

```bash
bash scripts/setup.sh --gpu
.venv/bin/python vts.py download-models --only wan
.venv/bin/python scripts/setup_speech.py
CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/generate_speech_reference.py \
  --config configs/speech/professor-best-project-v2.json \
  --out outputs/my-professor
```

Select an available GPU on your own machine. The tested generation machine has an RTX A6000 with 48 GB VRAM; allow roughly 25 minutes for a five-second run and its checks. The Wan download remains large. The speech setup adds about 152 MB of downloads and does not require Auffusion. Use a new output directory for each run.

The main outputs are `result/video.mp4`, the authoritative `result/frames/*.png`, `result/timeline.json`, and `result/video_exact.mkv`. The MP4 is a compressed viewing copy. Model kernels may differ across GPUs, so a fixed seed does not promise identical pixels on every machine.

The published reference PNG is the exact ordinary crop and resize used by the original run. The portable config reads that prepared crop directly. Its normalized conditioning pixels match the original input exactly; it does not need the larger original screenshot. To use a different image, update `reference.image`, its SHA-256 and its crop box. Keep the input inside the checkout. A null crop box uses the whole input image.

## What happens inside the model

Wan encodes the reference image into the first conditioning slice of its video latent. That slice stays fixed. The remaining video coordinates start from seeded noise. Grad-TTS uses the sentence and pretrained speaker embedding to predict a conditioning mean and text durations, then initializes its own noisy speech state. A text-conditioned mean is not a completed recording or a final external spectrogram.

This two-sentence line naturally predicts about 5.02 seconds of speech. Fitting it to the 4.96-second video uses a duration scale of about 0.991, so the pacing stays close to the model's natural prediction. The durations are set before diffusion; the exported soundtrack is not slowed down afterward.

Both models keep denoising. On selected steps, we decode the current video prediction, read its gray pixels as a speech spectrum, and compare that spectrum with Grad-TTS's current clean prediction. A weighted consensus guides bounded corrections to both states. The video correction passes through Wan's own VAE; the speech correction enters Grad-TTS's native score update. Their noise levels are aligned, but their internal states are separate and have different shapes.

After the final update, Wan decodes its final latent. Export only takes the RGB mean and rounds it into physical 16-bit gray PNGs. There is no final spectrum pasted onto a finished video. The internal speech state is retained for diagnostics and never becomes the delivered soundtrack.

## The speech readout

The first conditioning frame is excluded both during spectral feedback and during export. The remaining 124 frames run at 25 fps, or 4.96 seconds.

The first part of decoding is shared with the environmental-sound branch: average every 2×2 gray block, concatenate frames left to right, and apply the fixed whole-canvas FIR/down112 operation. Each 896×512 frame becomes 448×256; the complete retained sequence becomes a 256×496 spectrum at 100 time columns per second.

Grad-TTS's matching vocoder needs a different shape. We use fixed vertical pixel-area weights to reduce 256 rows to 80 frequency bands. We then resample the time axis by 441/512, producing 428 columns:

```text
Old timing: 16,000 samples/s ÷ 160 samples/hop = 100 columns/s
Speech timing: 22,050 samples/s ÷ 256 samples/hop = 86.1328125 columns/s
Ratio: 86.1328125 ÷ 100 = 441/512
```

The gray-to-log-magnitude range stays `[ln(1e-5), ln(200)]`, with high frequencies at the image top. The matching 80-mel HiFi-GAN converts the complete spectrum to a waveform. Its 428 hops contain 109,568 samples; we trim the final 200 hop-padding samples to 109,368 samples, exactly 4.96 seconds at 22.05 kHz. This is deterministic duration bookkeeping, not waveform stretching or a replacement soundtrack. Playback uses only the recorded constant-gain policy.

The decoder reads gray pixels, fixed timing parameters and fixed vocoder weights. It does not read the sentence, speaker ID, reference image or speech diffusion state. Like the old readout, this averages and filters image detail; it is not the original Images That Sound one-pixel-per-native-audio-hop representation.

## Check the result independently

To try the published lossless demo on CPU without generating anything:

```bash
bash scripts/setup.sh --cpu
.venv/bin/python scripts/decode_speech_demo.py --demo professor-best-project
```

Use `--demo professor-male` to reconstruct the previous project intro. Both commands download a pinned lossless archive and verify its pixels and reconstructed waveform. The new exact archive is in [release v0.2.3-demos](https://github.com/xiaozh26/videos-that-sound/releases/tag/v0.2.3-demos).

To check your own generated PNGs:

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/decode_speech_gray_frames.py \
  --sequence outputs/my-professor/result \
  --out outputs/my-professor/independent-png --verify
```

This reconstructs from PNGs first. Only afterward does it open the source RGB, saved WAV and FFV1 container to compare their pixels, waveform samples and timing. A separate check reopens the source image, re-encodes its conditioning slice and decodes the final video latent:

```bash
CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/verify_joint_reference.py \
  --sequence outputs/my-professor/native \
  --out outputs/my-professor/native/independent-verification/reference.json
```

The packaged [manifest](../demos/speech/professor-best-project-manifest.json) and [verification summary](../demos/speech/professor-best-project-verification.json) record the exact delivered clip. See [speech setup](speech-setup.md) for pinned sources, weights and isolated dependencies.

## What this experiment does and does not show

This clip keeps the generic male speaker, photo conditioning and generation settings of the previous intro, and changes the supplied sentence. The first move from the environmental-sound pipeline to speech changed more: the audio generator, matching vocoder, frequency/time readout, speech solver, coupling strengths and conditioning-frame boundary handling. It is not an ablation isolating one component.

The frame-derived speech and image still compete for the same gray brightness. Visible bands and brightness changes remain, and hand and face details soften during the turn. Listening feedback found both sentences understandable, with “A plus” slightly unclear. Full-clip automatic transcription also confused that phrase, while recovering the first sentence exactly; a shorter context crop recognized the grade. These checks do not establish perfect pronunciation. The model prompts speaking gestures but does not solve phoneme-level lip synchronization. A reconstruction check proves where the sound came from, rather than certifying natural speech, perfect identity preservation or exact lip timing.
