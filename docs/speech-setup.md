# Setting up the speech experiment

The speech experiment uses the official multi-speaker **Grad-TTS** checkpoint
and its matching **HiFi-GAN** vocoder. We use pretrained weights; this setup
does not train a voice model. It is an optional branch, separate from the
Auffusion setup used by our environmental-sound demos.

Start with the repository's normal Python 3.11 environment. In a fresh checkout:

```bash
bash scripts/setup.sh --gpu
.venv/bin/python scripts/setup_speech.py
```

If `.venv` is already set up, just run the second command. The speech bootstrap
itself uses no GPU. A CPU-only checkout can also prepare or verify these assets
after `bash scripts/setup.sh --cpu`.

To check an existing installation without downloading, installing, importing
the speech model, or rewriting files:

```bash
.venv/bin/python scripts/setup_speech.py --check
```

The bootstrap downloads about **152 MB**. Allow around **500 MB of free space**
for the speech assets and temporary staging, in addition to the baseline
environment, Wan weights and generated outputs. A complete existing setup is
verified and reused. Downloads need no Hugging Face login.

## Where the files go

Everything is stored inside this checkout:

| Location | Contents |
| --- | --- |
| `third_party/gradtts-7782c7a223dd25df47b4538698ee9756774e2924/Grad-TTS` | Pinned official source and pronunciation dictionary |
| `third_party/gradtts-python-deps` | Isolated Unidecode 1.1.2 and inflect 5.0.2 |
| `models/audio-quality/gradtts-7782c7a223dd` | Diffusion checkpoint, vocoder, vocoder configuration and manifest |

The manifest is the one read by `videosthatsound/gradtts_expert.py`. It includes
the complete model configuration, including 247 speakers, 80 mel bins and the
original positional-encoding scale. These values matter: a checkpoint can have
compatible tensor shapes and still produce the wrong speech if its constructor
settings differ.

The two additional text-normalization packages are installed with `pip --target`
into their own directory, using verified wheels and `--no-deps --no-index`.
They do not replace packages in `.venv`. Downloads, pip temporary files and
staged assets stay inside this checkout; the bootstrap does not populate global
pip or model caches.

## What is pinned

The source is [Huawei Noah's Speech-Backbones Grad-TTS implementation](https://github.com/huawei-noah/Speech-Backbones/tree/7782c7a223dd25df47b4538698ee9756774e2924/Grad-TTS),
at commit `7782c7a223dd25df47b4538698ee9756774e2924`. The checkpoint URLs come
from that implementation's official pretrained-model links. The bootstrap
checks fixed byte counts and SHA-256 hashes for the source archive, weights,
vocoder configuration and dependency wheels. It also checks the extracted
source tree and installed dependency payloads.

We make one small source patch: the training-only `monotonic_align` import is
moved into `compute_loss`. This avoids building its Cython extension for
inference. The inference function and neural operations stay unchanged. Both
the original and patched file hashes are pinned, so the patch refuses unknown
source versions.

The source has an MIT license. Separate checkpoint terms are not explicitly
clarified by its official documentation; we link to the official downloads and
do not redistribute the weights or label them MIT.

## Existing files and troubleshooting

The bootstrap accepts complete existing directories or directory aliases after
verifying their contents. This supports our development machine's shared asset
links without changing the files an active render is using.

If a component is incomplete or its hash differs, setup stops instead of
overwriting it. Check the reported path and preserve anything you need before
moving that incomplete component aside and rerunning. New components are never
installed through an existing parent-directory alias. A fresh checkout is the
simplest option when an old directory contains modified source or mixed model
versions.

Google Drive can impose temporary download limits. An HTML error or a changed
download fails verification and never becomes an accepted checkpoint. Rerun
later after the download becomes available; no partial weight is published.

## Scope of this setup

This prepares the speech expert and its fixed vocoder. It does not download Wan,
choose a reference portrait, render a video, or claim that a speech demo has
passed listening review. A speech generation config uses the dedicated
`scripts/generate_speech_reference.py` entry point, not `vts.py generate`.
The exact render configuration and reference image should be kept with the
experiment being reproduced.

The bootstrap was checked with CPU-only fixtures for fresh installation,
manifest compatibility, read-only reuse of shared aliases, failed downloads,
unsafe archives, isolated dependency installation and the inference-only
patch. We also ran a real fresh installation into an empty project directory:
the official source, checkpoints and isolated dependencies downloaded and
passed their pinned checks without modifying the baseline environment.
