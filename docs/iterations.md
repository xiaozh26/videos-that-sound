# How the project changed

We started with a still image that could also be played as sound. Getting that idea to work as a moving video meant changing both the generator and what time means inside a frame. This page follows those changes, including an early car result that looked promising but did not meet our decoding requirement.

The [Stage 1 archive](../archive/images-that-sound-stage1/README.md) contains six surviving static examples. The [car archive](../archive/unsuccessful-image-diffusion-car/README.md) contains the older moving example, its recovered records, and the preserved implementation. The main README describes the current environmental-sound demos. These are different versions of the project, so their decoding rules should not be mixed.

| Version | How we generate it | What the pixels mean for sound |
| --- | --- | --- |
| Images That Sound / our Stage 1 reproduction | Image and audio denoisers contribute to one shared latent | A still image is a spectrogram; our retained 992 columns span 9.92 seconds |
| Early transported-image experiments | Shift an image latent and regenerate some detail with overlap guidance | Each frame is a long, overlapping audio window; combine aligned spectra |
| Archived AnimateDiff car | Image backbone plus motion adapter and audio denoiser share a latent sequence | Each frame spans 4.8 seconds but advances 0.16 seconds; conflicting windows are vocoded and crossfaded |
| Current Wan environmental-sound demos | Native video and audio states exchange feedback while denoising | Each frame occupies 40 ms / four output spectral columns; filter the joined sequence and decode one soundtrack |
| Ryan's separate experiment | Reuse the coupled Wan/Auffusion sampler with a different readout | One frequency profile per 40-ms frame, interpolated to the vocoder's column rate |

## 1. Start with Images That Sound

[Images That Sound](https://ificl.github.io/images-that-sound/) combines two pretrained diffusion models: one for images and one for audio spectrograms. In its shared-latent denoising method, both models examine the same noisy latent, their noise predictions are combined, and that combination guides the next step. The final image also serves as a spectrogram, which a pretrained vocoder turns into sound. The original method changes inference rather than training a new joint model. We followed this route; the authors also provide other experiments, so this is not a description of every method in their paper. The [official denoising code at the revision we used](https://github.com/IFICL/images-that-sound/blob/f74f0dafcfcd5359730f44877e629b8c9bea8d73/src/main_denoise.py) shows the shared state and weighted noise predictions.

Our first reproduction used SD1.5, Auffusion, and the matching HiFi-GAN vocoder. We checked that the image/audio VAE weights, latent scaling and noise schedules matched. For these samples, the first 10 of 100 denoising steps used the audio branch alone. The remaining steps used an equal blend of image and audio noise predictions. The [preserved image sampler](../archive/images-that-sound-stage1/videosthatsound/sample_image.py) contains this loop; the [Stage 1 config](../archive/images-that-sound-stage1/configs/stage1.json) contains the prompts and settings.

A generated image had 256 frequency rows and 1,024 time columns. At a 160-sample audio hop and 16,000 samples per second, one column represents 0.01 seconds. We removed 32 rightmost columns from the displayed image and cropped the corresponding end of the audio, leaving 992 columns and 9.92 seconds. The MP4s here hold one image on screen while its sound plays. They do not contain generated motion.

Six seed-1234 examples survive: bells, garden, train, ocean, fire and rain. Earlier validation covered 30 trials, but those six are the retained collection, not a claim that all 30 outputs are still available. The archive includes each surviving image, canonical grayscale spectrum, waveform, viewing clip and run record. The full 1,024-column spectrum files were removed during cleanup. Since the historical waveform was vocoded with that full context before cropping, decoding today's cropped PNG can differ near the end, in addition to ordinary quantization differences. The [archive provenance and validation](../archive/images-that-sound-stage1/README.md) explain what can be checked now.

## 2. Making image generation move

Our first temporal experiments transported an existing image latent across the frame, added noise, and regenerated detail. We tried overlap guidance against the previous frame and an anchored version that also referred back to the original image. This addressed drift, but most of the motion was controlled translation. Moving a picture across the screen did not give us the articulated movement we wanted. The [preserved temporal-image sampler](../archive/unsuccessful-image-diffusion-car/videosthatsound/sample_video.py) retains this approach. Its original galleries and canonical sequences are not included in this release; this paragraph records a historical step, not a playable or newly reproduced result.

For the archived car, we added a pretrained AnimateDiff motion adapter to a Realistic Vision image backbone compatible with SD1.5. This let neighboring frames influence one another during denoising. We also authored a 3D approach-and-pass path and rendered depth maps for ControlNet. The depth maps guided geometry; their rendered appearance was not pasted into the video. A foreground mask gave the car stronger visual guidance and the background stronger audio guidance.

The visual and Auffusion branches still used the same evolving latent sequence. Their predictions were combined before each update. This was joint generation, with frozen pretrained weights; it was not a finished video with a separately generated spectrum pasted on afterward. The [car sampler](../archive/unsuccessful-image-diffusion-car/videosthatsound/joint_video.py) and [pilot config](../archive/unsuccessful-image-diffusion-car/configs/pilot.json) document that distinction.

The car pilot generated 64 native frames at 6.25 fps using 75 denoising steps. Optical-flow interpolation supplied three intermediate images between neighboring native frames, and the last frame was held for its final interval. That produced a 256-frame, 25-fps viewing clip lasting 10.24 seconds. The intermediate images were not extra diffusion samples.

The main failure was time consistency. Each displayed frame had 480 spectrogram columns, representing 4.8 seconds, while successive native frames were only 0.16 seconds apart. Most of their audio windows therefore referred to the same time. Those overlapping regions should have agreed, but the pilot recorded an aligned log-mel overlap error of about 0.788 natural-log units. Its car identity also drifted: the body and roof changed during the shot. See the [recovered pilot record](../archive/unsuccessful-image-diffusion-car/metadata/pilot-manifest.json).

To get a continuous soundtrack, we vocoded the native frames separately and blended short waveform portions around column 384. The blend used 0.64-second Hann windows and equal-power normalization. The interpolated display frames were skipped for this selected soundtrack. The [audio selection code](../archive/unsuccessful-image-diffusion-car/videosthatsound/video_audio.py) and [overlap routines](../archive/unsuccessful-image-diffusion-car/videosthatsound/overlap.py) preserve the details.

This made a waveform from generated frame pixels, but it did not make their spectra agree. Simply removing the overlapping columns and decoding one stitched spectrum would not reproduce that selected soundtrack. That is why the [old car video](../archive/unsuccessful-image-diffusion-car/demo/car.mp4) is labeled unsuccessful. The archive also explains its preservation limits: the supplied MP4 strongly matches the pilot's temporal fingerprint, but the original canonical frames and exact historical code snapshot are missing. We can preserve the method and evidence without claiming byte-for-byte regeneration of that historical clip.

## 3. A video model and a new time representation

The current environmental-sound pipeline uses pretrained [Wan2.2-TI2V-5B](https://github.com/Wan-Video/Wan2.2) for video and Auffusion for audio. Wan supplies a native video prior: neighboring frames are generated together, with temporal attention and a video VAE. The short demos do not use optical flow to invent intermediate display frames. Our selected model revisions and hashes are in [models.lock.json](../models.lock.json).

This change also meant giving up the old shared latent. Wan uses a 48-channel video latent and Auffusion uses a 4-channel audio latent, with different codecs and sampling updates. Averaging them would not have the same meaning as the compatible shared-latent image method. We keep two native states and compare their decoded predictions instead.

During an active feedback step, each branch predicts its current clean result. We decode the video prediction and read a spectrogram from it using the same rule that will later decode the saved frames. We combine that readout with the current audio prediction to make a temporary target. The original short-demo configs use 98% audio prediction and 2% video readout. We make bounded corrections to both clean predictions, encode each through its own VAE, and feed the encoding differences back into its next update. Both states continue changing. The target is recalculated during generation; it is not a fixed prerecorded track. This is implemented in [the coupled sampler](../videosthatsound/gray_time_wan_native.py) and [the video correction](../videosthatsound/gray_time_native_view.py).

We also changed the time representation. Instead of asking every frame to contain another several-second audio window, each frame occupies 40 milliseconds on the 25-fps playback timeline. That gives four output spectrogram columns per frame. The filter still uses neighboring frames, so this is not four independently decoded audio snippets. The sequence supplies one dense timeline:

1. Save the final video as 512×896 grayscale frames, then average each 2×2 block for the sound readout, giving 256×448 values per frame.
2. Join those arrays horizontally in frame order. At 25 fps, this supplies `25 × 448 = 11,200` columns per second.
3. Low-pass filter that joined array and keep one filtered column every 112 columns. The vocoder needs 100 columns per second, so `11,200 / 100 = 112`.
4. Convert brightness to log-mel values and call HiFi-GAN once for the complete soundtrack.

The four original short demos retain 124 of 125 generated frames: `124 / 25 = 4.96` seconds. Their joined canvas has 55,552 columns and reduces to 496 audio columns. The symmetric 2,241-tap filter crosses frame boundaries; it is not a separate average or vocoder call for each frame. The exact transform is in [gray_time_adapter.py](../videosthatsound/gray_time_adapter.py), and [gray_time_hq.py](../videosthatsound/gray_time_hq.py) reopens the saved PNGs to decode the soundtrack.

This gives the picture more freedom because fine horizontal detail is reduced by the audio readout. It also means our video frames are not literal original-hop Images That Sound spectrograms. We kept the idea that visible grayscale pixels carry sound, but changed their time mapping. The final export uses ordinary grayscale conversion and 16-bit rounding, without a final spectral repair. The audio branch guides generation; the saved frames supply the final soundtrack.

Exact reconstruction from the delivered canonical pixels is a separate claim from sounding realistic. It shows where the soundtrack comes from; it does not establish perfect spectrogram inversion, convincing sound identity, or mouth/action synchronization. Bands, brightness shifts and generation artifacts remain. The [main walkthrough](../README.md#how-the-frames-become-sound) explains the decoder in more detail, and the [validation notes](VALIDATION.md) describe the checks.

## 4. A separate row-average experiment

[Ryan's experiment](../ryans_experiment/README.md) changes the readout again while keeping the coupled Wan/Auffusion structure. After the usual 2×2 reduction, it averages each entire horizontal row. That gives 256 frequency values per frame, or 25 independent frequency profiles per second. Linear interpolation supplies the 100 columns per second expected by the vocoder.

This is different from the current global-filter decoder. A bright feature can be balanced by darker pixels elsewhere in the same row without changing the sound readout. That leaves more room for image detail, but only one independent time value per frame. Interpolation does not recover missing short-time audio detail, and row brightness changes can still affect the sound. The [readout implementation](../ryans_experiment/frame_columns.py) and its separate timeline schema keep this experiment distinct from the published main demos.

Across these versions, our contribution is the inference pipeline and its representation choices, using pretrained models. The static archive demonstrates the starting point, the car archive shows why temporal overlap mattered, and the current pipeline records a different compromise between motion, visible spectrum structure and frame-derived sound. The older results remain useful because they show what each change was trying to fix, including what it did not fix.
