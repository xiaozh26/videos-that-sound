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

The `generate --validate-only` command also passed for all four bundled configs (`tiger`, `train`, `dog`, and `wave`) without loading model weights. Each requests 125 generated frames, 5.0 seconds, and 500 spectrum columns before the documented first-frame removal.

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

## Fresh clone and network downloads

A separate authenticated clone of `xiaozh26/videos-that-sound` at commit `ad584354` was tested after release `v0.1.0` was published, while the repository was still private. Its model directory and demo cache started empty. It reused the freshly installed CPU interpreter described above; it did not reuse the first working tree's weights or asset cache.

Running the cloned `vts.py decode-demo train` command successfully:

1. Downloaded and hash-verified 54,814,439 bytes of pinned vocoder files from Hugging Face.
2. Downloaded and hash-verified the train MKV and timeline, totaling 85,408,626 bytes, through authenticated GitHub CLI access to the private release.
3. Extracted the exact 124 grayscale frames and reproduced the expected raw and playback waveform hashes.
4. Matched the archived float32 waveform bit for bit, with maximum absolute error **0**.

This earlier check validated authenticated first-time downloads and the reconstruction results in the table above. The repository has since been made public, and its anonymous download path was tested separately as described below. The initial development check used locally staged assets; the separate clone check did not.

The setup script now selects explicit `+cpu` or `+cu121` PyTorch builds so an installed CPU build cannot satisfy a requested GPU install by mistake. Re-running the CPU setup also passed.

## Anonymous public release downloads

After the repository became public, the updated downloader was tested in another empty, isolated cache using only Python's standard library. GitHub token environment variables were removed, GitHub CLI was made unavailable to the downloader, and subprocess fallback was forbidden. Neither request sent an authorization or cookie header.

Both public release requests returned **HTTP 200**. The train MKV and timeline totaled **85,408,626 bytes**, and both matched their recorded sizes and SHA-256 hashes. The temporary download files were successfully replaced by the verified cache files. Public demo retrieval therefore works without a GitHub login or GitHub CLI.

This check covers the new public download path. Frame and waveform reconstruction were validated by the CPU checks above.

## Full GPU reproduction

The packaged generation command was also run with the unchanged tiger config: 125 native frames, 50 sampling steps, video seed 42 and audio seed 8202, on one RTX A6000. All 50 steps completed. Nine steps applied nonzero feedback to both native states: 27, 30, 33, 36, 39, 42, 45, 48 and 49. HQ export then retained 124 frames and independently decoded their audio.

This run used the existing pinned GPU environment with the clean repository's code and configuration. It took **991.13 seconds (16.52 minutes)** and reported **27,652.69 MiB** of peak PyTorch GPU allocation. A comparison with the original tiger found:

| Reproduced artifact | Result |
| --- | --- |
| Final video latent | File and array match bit for bit |
| Native decoded RGB array | File matches bit for bit |
| All 124 saved HQ PNGs | Every file matches |
| Ordered RGB16 pixel stream | Matches the canonical release hash |
| Raw and playback waveforms | Samples and hashes match exactly |
| Final viewing MP4 | File matches bit for bit |

The output contains 124 frames at 896 × 512 and 25 fps, with 79,360 finite audio samples at 16 kHz. Its duration is 4.96 seconds. These equality results describe the tested hardware and pinned environment, not a guarantee across all GPU architectures.

## Fresh GPU installation

After the CPU checks, the release environment was switched using the actual `setup.sh --gpu` command. It downloaded and installed PyTorch 2.4.1+cu121, torchvision 0.19.1+cu121, their CUDA dependencies, and the pinned FlashAttention 2.7.4.post1 wheel. `pip check` and every GPU environment check passed. These libraries were installed in the new release environment rather than inherited from the original project environment.

A short end-to-end installation check then ran on a second RTX A6000 using the verified model files: five native frames, three sampling steps, and feedback active at steps 1 and 2. Generation and HQ export both completed. The four retained HQ frames produced 2,560 audio samples, lasting 0.16 seconds. This small run checks installation and integration; it is not one of the demonstration clips. The full-quality, 50-step reproduction is reported separately above.

All eight uploaded lossless release assets also matched GitHub's recorded SHA-256 digests and expected sizes.

## Generation and decoding walkthrough

The updated explanation video is 78 seconds, 1,950 frames at 25 fps, and 1920 × 1080. Its generation section uses the actual train prompts, saved starting-noise slices, video predictions from steps 1, 10, 20, 30, 40 and 50, and the recorded feedback arrays from step 50. The displayed temporary target matches `0.98 * current_audio + 0.02 * current_video` from those arrays. The captions distinguish clean predictions, temporary feedback, and final saved frames.

The only sound is the verified train waveform, played at 0–4.96 and 73.04–78 seconds. The pre-AAC copies match the frame-derived source exactly, and the interval between them is silent. Five measurements of the final spectrum cursor match its expected playback position within one pixel. The README's silent animated preview contains 390 frames at 5 fps and covers the same 78 seconds.

## Environment scope

The pinned primary dependencies, model revisions, and file hashes are recorded in the repository. Transitive Python dependencies are resolved during installation; the environment is not an immutable container image. Local setup logs, the installed package list, environment checks, and reconstruction evidence are retained under `.cache/qa/`, which is excluded from Git.

## Longer demos and historical archive

The three included longer MP4s each contain 248 frames at 25 fps, lasting 9.92 seconds. Their hashes match the original final exports. Each run has six passing native-lineage checks and nine passing PNG/audio/container checks, summarized in [`demos/ten-second/verification.json`](../demos/ten-second/verification.json). These checks do not imply human approval of the motion or sound. Their observed limitations and exact reproduction commands are in the [longer-demo guide](ten-second-demos.md).

The continuation additions were checked on CPU: 185 tests were covered by the full suite and targeted reruns after fixes, with no unresolved failures. Seven additional portability checks passed for the independent verifier scripts, including imports from another working directory. The six packaged configs match their original saved generation configs. This packaging pass did not rerun diffusion or download model weights.

The CPU run on FFmpeg 4.4.2 caught a container issue: limiting output with `-frames:v` could stop the mux before the last PCM packet was written in a two-frame example. Export now validates the exact input frame sequence and lets both finite inputs reach EOF. The lossless pixel-and-waveform recovery check then passed. A separate test now compares FLOAT WAV samples instead of container bytes, because libsndfile can write different timestamps in the WAV header even when the samples are identical. The already generated demonstration MP4s and archived proof records were not rewritten.

The [historical car archive](../archive/unsuccessful-image-diffusion-car/README.md) has separate CPU packaging checks. Its uploaded MP4 is preserved byte for byte, its recovered manifests and timelines are unchanged, its imports resolve inside the isolated archive, and regenerated depth/foreground arrays match both historical SHA-256 hashes. The guide arrays were removed after that check. No historical model regeneration or exact soundtrack reconstruction is claimed: the old canonical frames and exact historical source snapshot are unavailable. See its [validation record](../archive/unsuccessful-image-diffusion-car/metadata/validation.json).
