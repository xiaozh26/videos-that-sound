# Six more five-second scenes

These examples use the same joint grayscale generation and frame-only soundtrack decoder as the original tiger, train, dog and wave clips. They explore a moving racing car, a distant castle with firing ramparts and a moving camera, birds moving and singing in a forest, a brown bear turning its head and opening its jaw, a passenger airplane approaching a coastal runway, and a pig sniffing and grunting.

Each run generates 125 native frames at 25 fps. The car, castle, birds and bear drop the opening frame and retain 124 frames, or 4.96 seconds. The short airplane and pig also drop the last frame, retaining 123 frames, or 4.92 seconds. That extra trim removes an isolated dark-edge artifact at the ending. Every export freshly decodes the whole soundtrack from its retained 16-bit grayscale PNGs; it does not crop an earlier WAV. The internal audio diffusion state is guidance during generation, not a separately attached soundtrack.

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

CUDA_VISIBLE_DEVICES=1 .venv/bin/python vts.py generate \
  --config configs/new_short/airplane-short-v1.json \
  --drop-first 1 --drop-last 1 \
  --out outputs/my-airplane-short

CUDA_VISIBLE_DEVICES=1 .venv/bin/python vts.py generate \
  --config configs/new_short/pig-v1.json \
  --drop-first 1 --drop-last 1 \
  --out outputs/my-pig
```

All six examples use 50 denoising steps and the existing pretrained models. No extra checkpoint or training dataset is required. The visual and audio prompts, random seeds and feedback settings are recorded in the configs. Generation produces `native/` with its latent and provenance, and `result/` with canonical grayscale frames, timeline, reconstructed WAVs, MP4 and lossless MKV. Use a new output path for every run. Keep the explicit `--drop-last 1` for the airplane and pig to reproduce the published duration.

The car and birds use the original feedback settings. The castle starts feedback at 40% of the sampling schedule instead of 50%, and increases the pixel-proposal RMS cap from 0.25 to 0.35 and the native video-feedback cap from 0.5 to 0.65. Its wooded background and pale foreground were chosen after a bright-sky version lost cannon identity and a night version became unreadable. A repeated-cannon prompt provides sound activity through more of the clip. These are generation-time changes; the grayscale readout and original vocoder stay the same.

The bear uses those same earlier-feedback settings and larger caps, with video seed 56 and audio seed 8202. The camera stays broadly fixed while the head turns and the connected lower jaw opens. The entire head and ears remain visible. Its mouth and muzzle have some washed-out detail, moving fur is soft, and the mouth does not fully close at the end. The sound is an animal growl or roar; automatic comparisons also matched a dog growl, so we do not treat the exact species as settled by those scores.

The airplane and pig also use the earlier feedback schedule and larger caps. Their actual motion differs from parts of the prompts. The airplane grows and changes perspective during a gear-down landing approach, but does not complete the requested bank or flyby. The opening aircraft is relatively small, the sky is dark, and bands soften some detail. Its audio has aircraft evidence over the whole clip, while the two halves match generic engine sounds more strongly; a convincing jet sound is not guaranteed.

The pig lowers and turns its head, changes ear position and makes small foreleg and posture adjustments. It mostly sniffs in place, so we do not describe it as completing the requested two-step forward walk. Its opening hooves are cropped, and strong brightness pulses sometimes wash out its pale body or darken its face. Automatic audio checks consistently favor Pig, Oink and Grunt across the clip, but these scores do not establish exact timing between each grunt and mouth movement.

Both original generations passed independent final-latent VAE replay. Each published 123-frame export also passed all nine PNG/audio/container checks. The trim changes the retained interval, not the generated pixels or model; its soundtrack is newly reconstructed from that interval.

To decode a finished scene again without a GPU:

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python vts.py decode \
  --sequence outputs/my-racing-car/result \
  --out outputs/my-racing-car-redecoded
```

Independent native-latent and frame/audio/container checks use the same scripts documented in the [longer-demo guide](ten-second-demos.md). The short native sampler uses `scripts/verify_wan_native_latent.py` rather than the continuation checker.

## Decode a published clip without generating it

Lossless video and timing metadata are available for these three scenes:

| Demo name | Release | Expected files and hashes |
| --- | --- | --- |
| `airplane-short` | [v0.2.2-demos](https://github.com/xiaozh26/videos-that-sound/releases/tag/v0.2.2-demos) | [Canonical assets](../demos/new-short/airplane-short-canonical-assets.json) |
| `pig` | [v0.2.2-demos](https://github.com/xiaozh26/videos-that-sound/releases/tag/v0.2.2-demos) | [Canonical assets](../demos/new-short/pig-canonical-assets.json) |
| `brown-bear` | [v0.2.1-speech](https://github.com/xiaozh26/videos-that-sound/releases/tag/v0.2.1-speech) | [Canonical assets](../demos/new-short/brown-bear-canonical-assets.json) |

From the repository root, the commands below download the airplane example, check the fixed SHA-256 hashes, and extract **only the video pixels**. Change `VTS_DEMO` to `pig` for the pig; for the bear, use `brown-bear` and release `v0.2.1-speech`. No GitHub login is needed, and the container's audio track is not extracted.

```bash
bash scripts/setup.sh --cpu
.venv/bin/python vts.py download-models --only vocoder

VTS_DEMO=airplane-short
VTS_RELEASE=v0.2.2-demos
VTS_INPUT="outputs/${VTS_DEMO}-redecode-input"
VTS_RELEASE_URL="https://github.com/xiaozh26/videos-that-sound/releases/download/${VTS_RELEASE}"
mkdir -p "${VTS_INPUT}/frames"

curl -L --fail \
  "${VTS_RELEASE_URL}/${VTS_DEMO}-exact.mkv" \
  -o "${VTS_INPUT}/${VTS_DEMO}-exact.mkv" &&
curl -L --fail \
  "${VTS_RELEASE_URL}/${VTS_DEMO}-timeline.json" \
  -o "${VTS_INPUT}/${VTS_DEMO}-timeline.json" &&
(cd "${VTS_INPUT}" && \
  sha256sum -c "../../demos/new-short/${VTS_DEMO}-canonical-SHA256SUMS") &&
ffmpeg -v error -nostdin -n \
  -i "${VTS_INPUT}/${VTS_DEMO}-exact.mkv" \
  -map 0:v:0 -an -sn -dn -vsync 0 -pix_fmt rgb48be -start_number 0 \
  "${VTS_INPUT}/frames/%04d.png" &&
cp "${VTS_INPUT}/${VTS_DEMO}-timeline.json" \
  "${VTS_INPUT}/timeline.json" &&
CUDA_VISIBLE_DEVICES="" .venv/bin/python vts.py decode \
  --sequence "${VTS_INPUT}" \
  --out "outputs/${VTS_DEMO}-redecoded"
```

Use empty input/output directories for this example. A failed download or checksum stops the remaining chain. The decoded waveform is `outputs/airplane-short-redecoded/audio.wav` for the default choice; `spectrogram.png` shows the spectrum read from the pixels. The pig and bear use the same output naming pattern. This runs the delivered frame-to-sound path without video generation, and is separate from the bear's native-latent replay issue below.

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
