# Frame-decoded train overlays

Open [index.html](index.html) for the joint train and all three naive terminal overlays. Each overlay's soundtrack is reconstructed from its own saved blended grayscale frames. The separately generated audio is a spectrum source for the blend; no independently generated waveform is substituted as these clips' soundtrack.

See the [reproduction and CPU-decoding guide](../../scripts/baselines/README.md) and [comparison explanation](../../docs/overlay-vs-joint.md).

The MP4s are unchanged viewing copies from the completed experiment. The PNG posters show the same frame, at 2.48 seconds. Exact frame archives and timelines are pinned in [canonical-assets.json](canonical-assets.json); the large archives are GitHub release assets rather than Git files.

`provenance.json` and the per-blend manifests preserve the original experiment records. Historical relative output paths identify the source run, not files that must exist in a fresh checkout. Their `published: false` or approval fields describe the time of the experiment; these three clips were subsequently authorized for publication. The portable scripts and release decoder do not depend on those old directories. Diagnostic controls may appear in the historical report, but only the three frame-decoded overlay videos are included here.

Increasing spectrum weight progressively washes out scene detail. The joint train also has visible spectral bands. The recorded pixel/audio checks establish reconstruction fidelity; they do not establish a universal visual/audio winner or exact wheel/chuff synchronization.
