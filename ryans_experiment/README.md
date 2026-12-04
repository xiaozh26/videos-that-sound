# Ryan's experiment: one frame = one moment of the spectrogram

This folder tests a different way of reading sound out of the video frames. Nothing outside this folder was changed. The original pipeline, its tests and its CLI work exactly as before.

## The idea

**Original readout:** the frames are joined side by side into one long image (124 frames × 448 columns), smoothed with a 2,241-tap Kaiser low-pass filter, and every 112th column is kept. Each frame supplies 4 spectrogram columns from left to right, and the filter mixes pixels up to about 2.5 frames away.

**This experiment:** each frame supplies one spectrogram column.

1. **Row average.** After the usual 2×2 area average, each 256-row frame is averaged across its full width. Row *r*'s mean brightness is the loudness of frequency bin *r* at that frame's time.
2. **Place each frame at its centre time.** Frame *k* sits at (*k* + 0.5) / fps, so 25 columns per second at 25 fps.
3. **Linear interpolation to 100 columns per second.** Spectrogram column *j* (centre (*j* + 0.5) × 10 ms) blends the two nearest frame centres. Before the first frame centre and after the last one, the end frame's value is held.
4. **Unchanged from here:** brightness → log-mel (`image_to_logmel`), then one HiFi-GAN call for the whole track.

Duration and sample counts are unchanged: 125 generated frames still give 500 spectrogram columns (5.00 s), and the 124-frame export gives 496 columns (4.96 s).

### Why we tried it

- **Room for the picture.** Any row pattern that averages to zero across the full 448-pixel width is silent, wherever it sits. The original readout only freed detail finer than about 112–224 pixels. A bright subject can now be balanced by darker pixels anywhere else in the same row.
- **Smoothness comes from the video model.** Wan already makes consecutive frames similar, and that now directly means a smoothly changing spectrum. There are no frame seams inside the readout and no filter crossing them.
- **No filter needed horizontally.** The whole row collapses to one number. The time axis is upsampled, not downsampled, so linear interpolation is enough. Interpolated values always lie between two real frame values, so nothing is ever clamped.

### What it costs (expected, not yet measured)

- **Time resolution of one frame**: 40 ms at 25 fps, against roughly 10 ms before. Sharp onsets (barks, clicks) are smeared over about two frames.
- **Flicker is audible.** If a row's brightness jumps from one frame to the next, that becomes 25 Hz spectral flutter. Nothing smooths it.
- **Rows are still bands.** Each row's average must still equal the spectrum, so the top-to-bottom brightness pattern is still dictated. The banding should be easier to hide, not gone.
- **The pixel correction still uses flat offsets.** The reused `project_native_rgb` follows the readout's gradient, which is now perfectly flat across a row. It therefore adds one even brightness shift across the full row: wider and weaker than before, but still a band. A texture-preserving correction would be a separate change.
- **Settings were tuned for the old readout.** The 0.98 audio weight, feedback gains, RMS caps and coupling schedule all came from the original configs and may need retuning.

## How to run it

From the repository root, after the usual `bash scripts/setup.sh --gpu` and `python vts.py download-models`:

```bash
# Check a config without loading model weights (works on CPU).
.venv/bin/python -m ryans_experiment generate --demo tiger --validate-only

# Generate (CUDA GPU required), export HQ frames and decode their sound.
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m ryans_experiment generate --demo tiger --out outputs/ryan-tiger

# Decode an experiment HQ frame directory again, without rerunning diffusion.
.venv/bin/python -m ryans_experiment decode --sequence outputs/ryan-tiger/result --out outputs/ryan-tiger-audio

# Tests (CPU).
.venv/bin/python -m pytest ryans_experiment/tests -q
```

The same `--visual-prompt`, `--audio-prompt`, `--seed`, `--audio-seed`, `--drop-first`, `--drop-last` and `--config` options work as in `vts.py generate`, using the bundled `configs/*.json`. Continuation configs (the 10-second demos) are rejected; that path was not ported.

## What changed, file by file

The folder is named `ryans_experiment` instead of "ryan's experiment" because it is a Python package. An apostrophe or space would break `import` and `python -m`.

| File | What it is | How it reuses existing code |
| --- | --- | --- |
| `frame_columns.py` | **New readout.** `FrameColumnLayout`, the interpolation weights, `readout_numpy` (decoder) and `readout_torch` (differentiable, used during generation). | `FrameColumnLayout` subclasses the original `GrayTimeLayout`, so existing helpers that check the layout type still accept it. It reuses the original input validation and clamp-report helpers. |
| `native_view.py` | Native Wan RGB → 2×2 area/gray view → new readout; the bounded pixel correction. | Calls the original `native_gray_view`. `project_native_rgb` is the **original function's code**, run with the new readout swapped in. |
| `sampler.py` | The coupled sampling loop. | `validate_config`, `read_video` and `feedback` are the original functions with the layout or readout swapped. `run` is a **copy** of the original `run` with four marked changes (see the module docstring): the new helpers, snapshots of the experiment's source files, no in-run 448-wide export, and updated manifest wording. The sampling math is line-for-line the same. |
| `hq.py` | HQ 512×896 PNG export and pixel-only decoding. | `load_hq_spectrogram`, `decode_hq_audio`, `write_hq_audio` and `export_hq_gray_time` are the **original functions** with the layout class, readout and schema names swapped. After export, the report text is corrected to describe this readout, and the experiment's sources are snapshotted. |
| `_reuse.py` | `with_globals(function, **overrides)`: the helper behind all the "swapped" functions above. | See below. |
| `__main__.py` | CLI: `generate`, `export-hq`, `decode`. | Uses `doctor`, `new_output` and `nonnegative_int` from `vts.py`. It mirrors `vts.py generate`, including running the export in a fresh process so the sampler's read guard stays in force. |
| `tests/test_frame_columns.py` | 14 CPU tests. | Uses the same `TinyVocoder` probe as `tests/test_core_contracts.py`. |

### How `with_globals` works

Most original functions needed only one name changed, for example `readout_native_rgb` inside the 100-line `project_native_rgb`. Instead of copying them, `with_globals` builds a new function object from the **same compiled code**, with a private copy of its global names in which only the listed names are replaced. The original function and its module are never touched, so the existing pipeline cannot be affected. It raises an error if you name a global that the original function doesn't have, which catches typos and upstream renames.

`run` was copied rather than swapped because it imports the original exporter inside the function body, and that import can't be redirected this way.

### Keeping the two pipelines apart

Experiment outputs write their own timeline schema (`ryans_experiment_hq_gray_area2_frame_columns_v1`). The original `vts.py decode` refuses them with a "Wrong HQ schema" error instead of silently decoding them with the FIR readout. The experiment decoder likewise refuses original outputs. A test checks both directions.

## What was verified

On CPU (macOS arm64, Python 3.11, torch 2.4.1, in a scratch environment outside the repo):

- **New tests: 14 passed.** They check:
  - The exact linear-interpolation values, including the end holds.
  - Every column's weights sum to 1, with at most two frames per column.
  - All four bundled configs validate, with 500 columns at 4 per frame.
  - Zero-mean row texture leaves the spectrum unchanged.
  - Changing one frame only affects columns between its neighbours' centres.
  - The numpy and torch readouts agree.
  - The readout's gradient is flat across a row and zero in other rows.
  - The reused pixel correction lowers the error, stays within its RMS limit, and leaves the original function bound to the FIR readout.
  - The HQ export → PNG-only decode round trip feeds the vocoder exactly the same input both times, and that input equals the row means of the PNG pixels interpolated in time.
  - Darkening a frame changes the sound.
  - Each decoder refuses the other's outputs.
- **Original tests: 185 passed**, with no files outside this folder changed.
- **Config check:** `vts.py generate --validate-only` and `python -m ryans_experiment generate --validate-only` both pass, each reporting 125 frames, 5.0 s and 500 columns.

**Not yet verified:**
- GPU generation. No CUDA on the test machine, so `run` has not been executed end to end.
- Decoding with the real HiFi-GAN vocoder. Only the stand-in probe was used.
- Any listening or viewing comparison against the original readout.
