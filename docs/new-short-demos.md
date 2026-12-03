# Four more five-second scenes

These examples use the same joint grayscale generation and frame-only soundtrack decoder as the original tiger, train, dog and wave clips. They explore a moving racing car, a distant castle with firing ramparts and a moving camera, birds moving and singing in a forest, and a brown bear turning its head and opening its jaw while growling.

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

CUDA_VISIBLE_DEVICES=0 .venv/bin/python vts.py generate \
  --config configs/new_short/brown-bear-v1.json \
  --out outputs/my-brown-bear
```

All four examples use 50 denoising steps and the existing pretrained models. No extra checkpoint or training dataset is required. The visual and audio prompts, random seeds and feedback settings are recorded in the configs. Generation produces `native/` with its latent and provenance, and `result/` with canonical grayscale frames, timeline, reconstructed WAVs, MP4 and lossless MKV. Use a new output path for every run.

The car and birds use the original feedback settings. The castle starts feedback at 40% of the sampling schedule instead of 50%, and increases the pixel-proposal RMS cap from 0.25 to 0.35 and the native video-feedback cap from 0.5 to 0.65. Its wooded background and pale foreground were chosen after a bright-sky version lost cannon identity and a night version became unreadable. A repeated-cannon prompt provides sound activity through more of the clip. These are generation-time changes; the grayscale readout and original vocoder stay the same.

The bear uses those same earlier-feedback settings and larger caps, with video seed 56 and audio seed 8202. The camera stays broadly fixed while the head turns and the connected lower jaw opens. The entire head and ears remain visible. Its mouth and muzzle have some washed-out detail, moving fur is soft, and the mouth does not fully close at the end. The sound is an animal growl or roar; automatic comparisons also matched a dog growl, so we do not treat the exact species as settled by those scores.

To decode a finished scene again without a GPU:

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python vts.py decode \
  --sequence outputs/my-racing-car/result \
  --out outputs/my-racing-car-redecoded
```

Independent native-latent and frame/audio/container checks use the same scripts documented in the [longer-demo guide](ten-second-demos.md). The short native sampler uses `scripts/verify_wan_native_latent.py` rather than the continuation checker.

## Decode the published bear without generating it

The public [v0.2.1-speech release](https://github.com/xiaozh26/videos-that-sound/releases/tag/v0.2.1-speech) also includes the bear's lossless video and timing metadata. From the repository root, these commands download them, check the fixed SHA-256 hashes, and extract **only the video pixels**. They do not extract the container's audio track or need a GitHub login.

```bash
bash scripts/setup.sh --cpu
.venv/bin/python vts.py download-models --only vocoder
mkdir -p outputs/bear-redecode-input/frames

curl -L --fail \
  https://github.com/xiaozh26/videos-that-sound/releases/download/v0.2.1-speech/brown-bear-exact.mkv \
  -o outputs/bear-redecode-input/brown-bear-exact.mkv
curl -L --fail \
  https://github.com/xiaozh26/videos-that-sound/releases/download/v0.2.1-speech/brown-bear-timeline.json \
  -o outputs/bear-redecode-input/brown-bear-timeline.json

(cd outputs/bear-redecode-input && \
  sha256sum -c ../../demos/new-short/brown-bear-canonical-SHA256SUMS) &&
ffmpeg -v error -nostdin -n \
  -i outputs/bear-redecode-input/brown-bear-exact.mkv \
  -map 0:v:0 -an -sn -dn -vsync 0 -pix_fmt rgb48be -start_number 0 \
  outputs/bear-redecode-input/frames/%04d.png &&
cp outputs/bear-redecode-input/brown-bear-timeline.json \
  outputs/bear-redecode-input/timeline.json &&
CUDA_VISIBLE_DEVICES="" .venv/bin/python vts.py decode \
  --sequence outputs/bear-redecode-input \
  --out outputs/bear-redecoded
```

Stop if the checksum command reports a failure. Use empty input/output directories for this example. The expected filenames, sizes and hashes are also recorded in [the canonical asset manifest](../demos/new-short/brown-bear-canonical-assets.json). The decoded waveform is `outputs/bear-redecoded/audio.wav`; `spectrogram.png` shows the spectrum read from the pixels. This checks the delivered frame-to-sound path without rerunning video generation, and is separate from the native-latent replay issue below.

## The bear's source-replay limitation

The delivered bear passes all **nine PNG/audio/container checks**. These include exact conversion from the saved native RGB to the delivered grayscale PNGs, reconstruction of the raw and playback audio from those PNGs, and agreement with the lossless container's pixels, audio and timing. The soundtrack therefore remains reproducible from the saved frames.

A separate test loads only the pinned Wan VAE and decodes the saved final latent again. For this run, that replay is close but **not bit-exact** with the RGB saved during generation:

| Native RGB replay measurement | Result |
| --- | --- |
| Root-mean-square error, normalized pixels | 0.0000507264 |
| Maximum absolute error | 0.00325376 |
| Exact frames | Frame 0 only; frames 1–124 differ slightly |

Two bounded retries reproduced the same reconstructed-pixel hash and errors: one used the generation run's 32 GiB PyTorch allocator cap, and another also used `no_grad` instead of `inference_mode`. Neither change resolved the difference. The pinned source, VAE checkpoint, float32 normalization and output conversion match; the VAE also resets its temporal feature caches before and after each decode. The numerical cause remains unresolved. We keep this as a failed exact source-replay check, separate from the nine passing checks on the delivered frames and sound. We did not rewrite the media or loosen the comparison to turn it into a pass.

## Review limits separately from reconstruction

A passing pixel or audio reconstruction check establishes that the soundtrack came from the generated frames. It does not guarantee that a cannon boom happens at the exact muzzle-flash instant, that an engine has the desired timbre, or that each bird remains anatomically correct. Prompts describe the intended action; the packaged manifest records what the selected outputs actually show and where they fall short.

The MP4s are lossy viewing copies. Reconstruct exact sound from the canonical frames and timeline created by the generation commands, not by extracting compressed MP4 pixels. Fixed seeds help repeat an experiment within the tested environment; they do not promise identical output on every GPU or library version.
