# Why a direct spectrum overlay struggles

We tried a simple alternative to joint generation: make a train video, make a train spectrogram independently, blend the spectrogram into the finished video, and decode sound from the blended frames.

**The overlay demos really do play audio reconstructed from their own frames.** They do not play the original audio generator's waveform. That makes them a useful comparison with our joint method: both must produce pictures that also carry usable sound.

## The controlled comparison

We kept the train prompts, video seed 42, audio seed 8202, pretrained models, 50 sampling steps, frame dimensions and decoder fixed. The independent run disabled every feedback step between the models. Its initial noise arrays and its pre-feedback checkpoints matched the original joint run exactly.

After independent generation, we expanded the matching audio spectrum onto the video's time grid and tried three fixed blends:

```text
final gray pixels = (1 − strength) × video gray pixels
                    + strength × expanded spectrum
```

The strengths were 25%, 50% and 75%. We saved the resulting 16-bit grayscale frames, reopened them, and reconstructed each complete soundtrack with the same averaging, filtering, time resampling and HiFi-GAN used for the joint train. Each clip is 124 frames at 25 fps, or 4.96 seconds. Every preset strength is included.

| Joint generation | Direct overlay after independent generation |
| --- | --- |
| The video and audio states exchange corrections during denoising. | The two models finish independently, with feedback disabled. |
| The video model can adjust the scene while the audio constraint is active. | A fixed pixel blend combines the finished outputs. |
| The final video comes from Wan's final latent, followed by ordinary grayscale conversion and rounding. | The final pixels are deliberately composited from the finished video and spectrogram. |
| Sound is decoded from the saved grayscale frames. | Sound is decoded from the saved grayscale frames. |

## Why mixing the pixels changes the sound

The decoder treats brightness as a spectrogram value. It has no way to distinguish brightness belonging to the train, trees or rails from brightness belonging to the intended sound. A dark tree changes the frequency energy in the rows it occupies; bright rails change it somewhere else.

At 25% spectrum strength, most of the pixels still come from the ordinary picture. The train stays visible, but the recovered spectrum is heavily influenced by the scene. At 75%, the pixels follow the intended spectrum more closely, while the scene's contrast is reduced to a quarter of its original contribution. The horizontal spectral texture becomes much more prominent.

There is another detail: brightness maps to **log-mel magnitude**, so a pixel blend approximately mixes log magnitudes. After converting back to magnitude, this behaves like a geometric mixture. It is not the same operation as mixing two audio recordings. The vocoder receives the altered spectrum and synthesizes a waveform from it.

## What joint generation changes

During joint generation, we repeatedly read a spectrum from the current video prediction and compare it with the audio model's current prediction. Bounded corrections enter both native states before they continue denoising. This gives the video model a chance to adjust its image structure while preserving the scene and motion.

Our decoder averages and filters out some fine image detail. The feedback therefore does not need to change every visual feature equally: it can change brightness patterns that affect the sound while the video model keeps useful scene detail. A fixed alpha blend scales down the entire picture, including details that did not need to be removed to satisfy the audio constraint.

The constraints are considered while the result is still being formed. There is no final overlay in the joint branch, and its internal audio state is not used as the delivered soundtrack. We decode that soundtrack from the final saved frames, just as we do for the overlay baseline.

This is still an approximate compromise. The joint train has visible bands and changed brightness too. We are not claiming a perfect joint probability model or a guarantee that every scene will work.

## What we observed

The same-time comparison below uses retained frame 62, at 2.48 seconds. The independent-video panel is a visual control. The 100% spectrum panel is a calibration with no natural-scene video; neither is presented as a competing frame-decoded scene demo.

![The joint train, independent video, three overlay strengths and spectrum-only calibration at the same time](../demos/baselines/overlay-vs-joint-frame.jpg)

The independent video has the clearest natural contrast. The 25% blend retains much of that contrast. The 50% and especially 75% blends wash out the scene more strongly. The joint result keeps a recognizable train, but its own bright bands are also conspicuous.

| Frame-decoded clip | Spectrum RMSE to the independent audio spectrum | Train-caption similarity, whole clip |
| --- | ---: | ---: |
| [25% overlay](../demos/baselines/train-overlay-025.mp4) | 0.29370 | 0.125 |
| [50% overlay](../demos/baselines/train-overlay-050.mp4) | 0.19584 | 0.131 |
| [75% overlay](../demos/baselines/train-overlay-075.mp4) | 0.09799 | 0.262 |
| [Joint train](../demos/train.mp4) | — | 0.399 |

The spectrum RMSE measures how much the overlay changes the independent audio representation. It is not a perceptual quality score. We leave the joint entry blank because its audio state also evolves under feedback, so the independent final spectrum is not its exact target.

The last column is a fallible CLAP similarity score, using the same train caption for each clip. It supports stronger train-sound evidence in the joint result than in these three blends; listening remains necessary. The same broad pattern appeared in both halves of the clips.

The 100% spectrum-only calibration has a much smaller spectrum RMSE, **0.00267**, and audio-envelope correlation **0.996**. This suggests that interpolation and filtering alone explain only a small part of the much larger overlay errors. Mixing ordinary scene brightness into the spectrum is the main difference in this test.

The independently generated audio, before any image constraint, scores **0.596**, above the joint result. So this experiment does not show that joint generation makes better standalone audio. It tests how to keep a visible moving scene and a useful frame-derived soundtrack at the same time. It is one train scene and three simple blend strengths, not a rejection of every possible post-generation method.

## Reproduce it

The [baseline guide](../scripts/baselines/README.md) includes the exact prompts and commands for fresh independent generation, terminal blending and CPU-only reconstruction of the published lossless demos. The [local comparison page](../demos/baselines/index.html) contains only the joint result and the three frame-decoded overlays.

For each overlay, checks verified the blend arithmetic, fresh PNG-only audio recovery, grayscale channels, lossless video pixels, lossless audio and frame timing. These checks establish where the sound came from; they do not certify realistic sound or precise visual/audio synchronization.
