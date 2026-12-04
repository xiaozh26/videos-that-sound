# Third-party models and code

This project combines existing pretrained models with our own sampling and decoding code. We did not train Wan or Auffusion from scratch. The upstream components keep their own licenses; a license for our project code does not replace the terms attached to pretrained weights.

## Images That Sound and HiFi-GAN

The project was inspired by [Images That Sound](https://github.com/IFICL/images-that-sound). Our `videosthatsound/vendor_hifigan.py` is adapted from that repository and retains the network architecture and checkpoint parameter names used by its decoder.

- Upstream copyright: **Copyright (c) 2024 Ziyang Chen**.
- Upstream code license: **MIT**.
- The full notice is retained in [`third_party/LICENSE.images-that-sound`](../third_party/LICENSE.images-that-sound).
- HiFi-GAN was introduced by Kong, Kim, and Bae; see the [original HiFi-GAN repository](https://github.com/jik876/hifi-gan).

The pretrained vocoder parameters are obtained with the Auffusion checkpoint described below. Crediting the decoder's source code and recording the checkpoint's model license are separate parts of the release.

## Wan2.2

We use the official [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) model for video generation and the [Wan2.2 source repository](https://github.com/Wan-Video/Wan2.2).

- Source revision used for the demonstrations: `1ea34ff48f87168174e12956e200b1d908b1c5ff`.
- Model-weight revision: `921dbaf3f1674a56f47e83fb80a34bac8a8f203e`.
- The upstream source license and retained model card specify **Apache License 2.0**.
- Upstream source files retain their existing copyright and license notices.
- The complete source license is available in the [pinned upstream LICENSE.txt](https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/LICENSE.txt). The download command also keeps it locally in `third_party/Wan2.2/`.

## Auffusion

The audio prior and pretrained vocoder come from [Auffusion-Full-no-adapter](https://huggingface.co/auffusion/auffusion-full-no-adapter), revision `a75ebf2e22d76f8b3cdafcd2a42fd4abba43f7ec`. The authors' code is available in the [Auffusion repository](https://github.com/happylittlecat2333/Auffusion).

- The retained checkpoint's model card declares **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 (CC BY-NC-SA 4.0)**.
- See the [pinned upstream model card](https://huggingface.co/auffusion/auffusion-full-no-adapter/blob/a75ebf2e22d76f8b3cdafcd2a42fd4abba43f7ec/README.md) and [license text](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode).
- Our model download instructions identify the upstream checkpoint and preserve its model card. The repository does not relabel these pretrained weights as MIT or Apache-licensed weights.

## Grad-TTS speech branch

The optional speech branch uses the official [Grad-TTS implementation](https://github.com/huawei-noah/Speech-Backbones/tree/7782c7a223dd25df47b4538698ee9756774e2924/Grad-TTS), its multi-speaker LibriTTS checkpoint, and its matching 80-mel/22.05-kHz HiFi-GAN. Source revision, checkpoint hashes and dependency hashes are pinned in `scripts/setup_speech.py`.

The upstream source is MIT-licensed. The official checkpoint documentation does not clearly assign that same license to the pretrained weights, so we do not relabel or redistribute the weights. Setup downloads them from the official links. The training-only Cython alignment import is made lazy for inference; neural inference operations remain unchanged. The generic pretrained speech voice is not a clone of the person in the reference image. See [the speech setup guide](speech-setup.md).

## Demonstrations

The four short videos are generated outputs of this pipeline. Their prompts, seeds, model revisions, and file hashes are recorded in [`demos/manifest.json`](../demos/manifest.json). The explanatory video uses the train's actual generated frames and reconstructed sound.

The three longer examples use the same pinned pretrained models with an image-conditioned continuation. Their prompts and provenance are in [`demos/ten-second/manifest.json`](../demos/ten-second/manifest.json).

The reference-conditioned English speech demo is a separate branch under [`demos/speech/`](../demos/speech/), with its own matching decoder and pixel readout. Its reference crop was supplied for the project. It is not represented as a real recording of the depicted person's speech.

The MP4s are convenient viewing copies. Optional lossless archives preserve the actual grayscale pixels used by the decoder. They are listed separately in [`demos/canonical-assets.json`](../demos/canonical-assets.json), with hashes and the fixed timeline metadata needed for independent reconstruction.

## Historical static reproduction

The [earliest image-and-sound archive](../archive/images-that-sound-stage1/README.md) reproduces the shared-latent idea from Images That Sound using Stable Diffusion 1.5 and Auffusion. Its own download manifest pins both upstream revisions and checks file hashes. The sampler is preserved project code adapted for an isolated environment; it is not presented as the original authors' unmodified implementation or as a newly trained checkpoint. The Images That Sound MIT notice is retained in the archive. Pretrained weights are downloaded separately and keep their upstream licenses, including the [Stable Diffusion 1.5 model's terms](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14).

The six archived media sets are the project's retained generated results. Their unchanged manifests identify the prompts, seed, model revisions, and historical source digest. Preservation and reconstruction limits are documented alongside the files.

## Historical car experiment

The [unsuccessful car archive](../archive/unsuccessful-image-diffusion-car/README.md) uses a different model combination: Stable Diffusion 1.5 components, Realistic Vision, AnimateDiff, depth ControlNet, and Auffusion. Its separate download manifest pins those upstream repositories and revisions. The archive preserves the Images That Sound vocoder notice, and the pretrained weights retain their upstream terms. Those weights are downloaded separately, not redistributed as original project weights.

## Dependencies

PyTorch, Diffusers, Transformers, NumPy, SciPy, Pillow, OpenCV, SoundFile, FFmpeg, and the other installed dependencies remain under their respective upstream licenses. They are installed as dependencies rather than presented as original project code. The large pretrained model files are downloaded from their upstream repositories rather than committed into Git history.
