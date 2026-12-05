# Native color, with the same frame-derived sound

The video model already generated RGB frames. Our original export kept their grayscale mean. These tools recover that existing color while preserving exactly the grayscale information used for sound. They do not run diffusion again, train a model, add a colorizer, or overlay a new spectrum.

For every pixel, the saved 16-bit integers satisfy:

```text
R + G + B = 3 × original_gray16
```

Independent rounding can miss this sum by one or two integer units. The exporter assigns those units to the channels with the smallest increase in squared rounding error. It checks that the original grayscale really came from the supplied native RGB. The adjustment is file quantization, not a new audio target or a change in contrast.

The decoder adds the actual stored RGB channels as integers and divides by three. After that, the environmental-sound readout is unchanged: 2×2 area averaging, horizontal frame concatenation, global FIR filtering and time resampling, the original log-mel conversion, and one HiFi-GAN call. This is the **arithmetic RGB mean**, not the weighted luminance used by ordinary grayscale image converters.

The separate speech branch, when present, uses the same exact RGB-mean rule followed by its existing speech readout and matching speech vocoder. It does not substitute the environmental decoder. The timeline schema selects the branch.

## Decode a published demo on CPU

From the repository root:

```bash
bash scripts/setup.sh --cpu
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/color/decode_demo.py --demo tiger
```

Available names are listed in [`demos/color/canonical-assets.json`](../../demos/color/canonical-assets.json). This explicit download command fetches the registered FFV1 archive and timeline, verifies their hashes, and ensures the matching pinned vocoder is available. Environmental decoding needs only the roughly 55 MB vocoder, not the video or audio generator. Speech decoding uses only its matching vocoder assets.

The command extracts **only the video stream**, verifies its pixel hash, and synthesizes a new soundtrack from those pixels. It opens the archive's audio stream afterward for comparison. Results go to `outputs/tiger-color-decoded/`:

- `decoded/audio.wav`: frame-derived playback audio.
- `decoded/audio_raw.wav`: raw vocoder output.
- `redecoded.mp4`: convenient viewing copy with the newly reconstructed audio.
- `verification.json`: exact pixel and waveform hashes, numerical errors, and reconstruction inputs.

Choose a new `--out` directory for another run. No existing result is overwritten. The tools reserve at least 8 GiB of free disk space before starting.

## Decode your own lossless archive or frame directory

Once the matching vocoder has been installed:

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/color/decode_lossless.py \
  --video outputs/my-color/video_exact.mkv \
  --timeline outputs/my-color/timeline.json \
  --out outputs/my-color-redecoded \
  --compare-archive-audio
```

Leave out `--compare-archive-audio` to reconstruct without opening the archive's audio stream at all. Alternatively, `--reference-wav PATH` compares a separately supplied WAV only after reconstruction. `--no-preview` skips the viewing MP4.

For an environmental color `frames/` plus `timeline.json` directory:

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/color/export_native_color.py decode \
  --sequence outputs/my-color --out outputs/my-color-png-audio
```

The frame-only decoder reads no original grayscale sequence, native model output, generation prompts, saved spectrum, or earlier waveform. Lossless RGB16 PNGs or the FFV1 archive are required. H.264 MP4 pixels and AAC audio are lossy viewing copies, so they cannot provide the exact reconstruction guarantee.

For speech PNGs, use `export_native_color_speech.py decode` with the same `--sequence` and `--out` arguments. The convenient download command also supports `--demo professor-best-project` and `--demo professor-male`. It installs only the matching roughly 56 MB speech vocoder when needed, without loading Grad-TTS, a transcript, or a voice-generation model.

## Export color from an existing environmental generation

Use the completed native generation and its matching HQ grayscale export:

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/color/export_native_color.py export \
  --source outputs/my-tiger/native \
  --baseline outputs/my-tiger/result \
  --out outputs/my-tiger/color
```

The source must contain `terminal_native_rgb.npy` and its generation manifest. The baseline must retain its canonical PNGs, `hq_export.json`, timeline, audio diagnostics, and raw/playback WAVs. Source hashes, frame indices, and every grayscale pixel are checked. Input directories can be relocated: content hashes and exact pixel correspondence establish lineage, rather than requiring the old machine's absolute paths. Outputs stay inside this repository.

The exporter reopens its new color PNGs and decodes sound from them. Only then does it open the old audio for comparison. It refuses to report success unless the spectra, playback gain, and stored raw/playback waveforms match the grayscale baseline exactly in the current environment. It also creates a lossless `video_exact.mkv` and a lossy `video.mp4`.

Verify an export separately:

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/color/verify_independent.py \
  --source outputs/my-tiger/native --baseline outputs/my-tiger/result \
  --sequence outputs/my-tiger/color --out outputs/my-tiger/color-verification.json
```

This independent checker confirms the integer sum constraint, native-source correspondence, nearest bounded integer color, frame-only waveform recovery, and FFV1/PCM readback. The original strict grayscale decoder is unchanged and still rejects unequal RGB channels.

The speech exporter is a separate command, `export_native_color_speech.py export`. It takes `--source`, `--baseline`, and `--out`, plus `--published-manifest` and `--published-video` for the selected original speech demo. These additional inputs verify that the selected grayscale baseline is the published clip; they do not supply the newly decoded soundtrack. Use `--help` for its arguments. It preserves the existing 80-mel readout, 22,050 Hz sample rate, and deterministic final-hop trimming.

## Checks and limits

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest scripts/color/test_native_color.py -q
```

Tests cover rounding, gamut extremes, rejection of a mismatched grayscale target, exact color/gray spectral equality, and reference audio being opened only after synthesis. The small test vocoder is a call-boundary probe; actual release reconstruction is separately checked with the real pretrained vocoder.

Color can be muted because it comes from the existing joint generation. Motion, spectral bands, and sound quality are inherited from that generation. Exact recovery proves the audio source and preservation of the grayscale information; it does not establish realistic sound or event synchronization. Different CPU kernels may change waveform rounding, so the download decoder reports bitwise equality separately from its `1e-5` numerical comparison tolerance.
