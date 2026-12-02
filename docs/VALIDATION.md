# Validation

The CPU workflow was tested in a newly created virtual environment on Linux x86_64. The environment used Python 3.11.18, PyTorch 2.4.1+cpu, NumPy 1.26.4, SciPy 1.14.1, and FFmpeg 6.1.1. CUDA was unavailable in this environment and was not used.

## Setup and tests

These commands completed successfully:

```bash
bash scripts/setup.sh --cpu
.venv/bin/python vts.py doctor --cpu
.venv/bin/python -m pytest -q
.venv/bin/python vts.py decode-demo train --out outputs/cpu-train-check
```

The test host did not expose `python3.11` on its default PATH, so setup used the documented `VTS_PYTHON` override to select an installed Python 3.11 interpreter. The new virtual environment did not inherit its installed packages. `pip check` reported no broken requirements, the environment checks passed, and all **16 tests passed**.

The tests cover the fixed pixel/log-mel representation, temporal filtering and its gradients, bounded generation updates, frame-only decoding, changes in audio caused by changes to pixels, and lossless media recovery.

## Train soundtrack reconstruction

The decoder extracted only the video stream of the lossless train archive, verified the recovered pixels, and reconstructed the waveform from those pixels. It opened the archive's reference audio only after reconstruction was complete.

| Check | Result |
| --- | --- |
| Recovered frames | 124 |
| Frame size | 896 × 512 pixels |
| Canonical pixel format | RGB16 with equal grayscale channels |
| Frame rate | 25 fps |
| Duration | 4.96 seconds |
| Reconstructed audio | 79,360 mono samples at 16,000 Hz |
| Recovered pixel hash | Exact match to the release manifest |
| Raw and playback waveform hashes | Exact matches to the release manifest |
| Playback waveform versus archived float32 reference | Bit for bit equal |
| Maximum absolute waveform error | 0 |
| Existing output directory | Rejected without overwriting it |
| Output outside the repository | Rejected without creating it |

The generated `redecoded.mp4` also contains 124 frames and lasts 4.96 seconds. Its H.264 video and AAC audio are viewing copies; they are not the files used for the exact pixel and waveform comparisons.

The CLI writes `verification.json` alongside each reconstruction. It reports exact pixel equality separately from waveform equality and a maximum absolute waveform tolerance of `1e-5`. Other CPU kernels or hardware may produce small numerical differences; the result above describes the tested environment.

## Scope

For this first CPU check, the train archive and timeline were copied into the ignored asset cache from the release staging files. The vocoder weights were available locally and were verified against `models.lock.json`. Thus, this check validates a fresh Python environment and the packaged reconstruction workflow, but does not by itself validate a first-time GitHub or Hugging Face download.

The pinned primary dependencies, model revisions, and file hashes are recorded in the repository. Transitive Python dependencies are resolved during installation; the environment is not an immutable container image. Local setup logs, the installed package list, environment checks, and reconstruction evidence are retained under `.cache/qa/`, which is excluded from Git.
