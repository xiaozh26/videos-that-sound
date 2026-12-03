#!/usr/bin/env python3
"""CPU-only, explicitly post-hoc train overlays from independent source models.

No diffusion, VAE, optimizer, or learned compositor is used here. The existing
HiFiGAN is used only to decode the same declared spectrogram representation.
Original sources and the accepted joint comparator are never modified.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "4")
PROJECT = Path(__file__).resolve().parents[2]
REPO = PROJECT
sys.path.insert(0, str(REPO))

import cv2
import numpy as np
from PIL import Image
import soundfile as sf
import torch
from videosthatsound.audio_gain import _apply_recorded_gain
from videosthatsound.color_frames import read_canonical_pixels
from videosthatsound.gray_time_hq import (
    HQGrayLayout, SCHEMA, POLICY, decode_hq_audio, write_hq_audio,
    mux_hq_video, sha_file, write_json,
)
from videosthatsound.models import load_vocoder
from videosthatsound.representation import image_to_logmel, LOG_MIN, LOG_MAX


def inside(path, root=PROJECT):
    path = Path(path).resolve()
    if not path.is_relative_to(root):
        raise ValueError("All inputs/outputs must remain inside the project")
    return path


def read(path):
    return json.loads(Path(path).read_text())


def expand_spectrum(spectrum, frames=124, width=448):
    """Global linear interpolation, with exact decoder-centered sample times."""
    if spectrum.shape != (256, frames * 4) or width != 448:
        raise ValueError("This controlled comparison requires four mel columns per frame")
    x = np.arange(frames * width, dtype=np.float64) / 112.
    sample_x = np.arange(spectrum.shape[1], dtype=np.float64)
    dense = np.stack([np.interp(x, sample_x, row) for row in spectrum])
    return dense.reshape(256, frames, width).transpose(1, 0, 2)


def blended_gray(native_frame, spectrum_frame, alpha):
    gray = np.asarray(native_frame, dtype=np.float64).mean(axis=-1)
    expanded = np.repeat(np.repeat(spectrum_frame, 2, axis=0), 2, axis=1)
    return (1. - alpha) * gray + alpha * expanded


def envelope(audio, hop=160):
    y = np.asarray(audio, dtype=np.float64)
    return np.sqrt(np.mean(y[:len(y)//hop*hop].reshape(-1, hop) ** 2, axis=1))


def correlation(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def container_proof(sequence, layout, decoded):
    command = ["ffmpeg", "-v", "error", "-i", str(sequence/"video_exact.mkv"),
               "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-threads", "1", "pipe:1"]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    expected_bytes = layout.height * layout.width * 3 * 2
    checks = []
    try:
        for i in range(layout.frames):
            data = bytearray()
            while len(data) < expected_bytes:
                block = process.stdout.read(expected_bytes-len(data))
                if not block:
                    raise ValueError("Truncated lossless frame")
                data.extend(block)
            actual = np.frombuffer(data, dtype="<u2").reshape(layout.height, layout.width, 3)
            expected = read_canonical_pixels(sequence/"frames"/f"{i:04d}.png")
            checks.append(bool(np.array_equal(actual, expected)))
        extra, error = process.communicate()
        if process.returncode or extra:
            raise RuntimeError("Invalid lossless video: " + error.decode(errors="replace"))
    except BaseException:
        process.kill(); process.communicate()
        raise
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", str(sequence/"video_exact.mkv"),
        "-map", "0:a:0", "-f", "f32le", "pipe:1"], capture_output=True, check=True).stdout
    times = read_ffprobe(sequence/"video_exact.mkv")
    expected_times = np.arange(layout.frames)/25.
    return {"lossless_pixels_bitexact": all(checks),
        "lossless_float_audio_bitexact": bool(np.array_equal(np.frombuffer(pcm, dtype="<f4"), decoded["audio"])),
        "frame_timestamps_match": len(times) == layout.frames and bool(np.max(np.abs(times-expected_times)) < 1e-6)}


def read_ffprobe(path):
    result = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "frame=best_effort_timestamp_time", "-of", "json", str(path)],
        capture_output=True, check=True, text=True)
    return np.array([float(x["best_effort_timestamp_time"]) for x in json.loads(result.stdout)["frames"]])


def write_sequence(out, native, expanded, alpha, vocoder, reference, source):
    layout = HQGrayLayout(frames=124, width=896, fps=25.)
    out.mkdir(); (out/"frames").mkdir(); (out/"display").mkdir()
    entries = []; absolute_error = 0.; squared_error = 0.; values = 0
    for index, frame in enumerate(native[1:125]):
        gray = blended_gray(frame, expanded[index], alpha)
        pixels = np.repeat(np.rint(gray*65535).astype(np.uint16)[..., None], 3, axis=-1)
        path = out/"frames"/f"{index:04d}.png"
        if not cv2.imwrite(str(path), pixels) or not np.array_equal(read_canonical_pixels(path), pixels):
            raise ArithmeticError("Canonical PNG roundtrip failed")
        Image.fromarray(np.rint(pixels[..., 0].astype(np.float64)/257).astype(np.uint8)).save(out/"display"/path.name)
        entries.append({"path": str(path.relative_to(out)), "source_frame_index": index+1, "sha256": sha_file(path)})
        delta = pixels[..., 0].astype(np.float64)/65535 - frame.astype(np.float64).mean(-1)
        absolute_error += np.abs(delta).sum(); squared_error += (delta*delta).sum(); values += delta.size
    write_json(out/"timeline.json", {"schema": SCHEMA, "layout": layout.metadata(), "audio_reconstruction": POLICY})
    decoded = decode_hq_audio(out, vocoder)
    write_hq_audio(out, decoded)
    mux_hq_video(out, layout); mux_hq_video(out, layout, lossless=True)
    np.save(out/"decoded_spectrum.npy", decoded["spectrum"])

    # Reopen the stored inputs for a separate recovery pass; no cached spectrum.
    reopened = decode_hq_audio(out, vocoder)
    checks = {"png_only_raw_audio_bitexact": bool(np.array_equal(reopened["raw"], sf.read(out/"audio_raw.wav", dtype="float32")[0])),
        "png_only_playback_float_bitexact": bool(np.array_equal(reopened["audio"], sf.read(out/"audio_float.wav", dtype="float32")[0])),
        "declared_blend_pixels_bitexact": True, "canonical_channels_equal": True}
    for index, frame in enumerate(native[1:125]):
        stored = read_canonical_pixels(out/"frames"/f"{index:04d}.png")
        expected = np.rint(blended_gray(frame, expanded[index], alpha)*65535).astype(np.uint16)
        checks["declared_blend_pixels_bitexact"] &= bool(np.array_equal(stored[..., 0], expected))
        checks["canonical_channels_equal"] &= bool(np.array_equal(stored[..., 0], stored[..., 1]) and np.array_equal(stored[..., 0], stored[..., 2]))
    checks.update(container_proof(out, layout, reopened))
    if not all(checks.values()):
        raise ArithmeticError("A comparison reconstruction check failed: " + str(checks))
    rmse = float(np.sqrt(np.mean((decoded["spectrum"].astype(np.float64)-reference["spectrum"])**2)))
    mse = squared_error/values
    report = {"alpha": alpha, "role": "spectrum_only_calibration" if alpha == 1. else "independent_video_control" if alpha == 0. else "deliberate_post_generation_overlay",
        "layout": layout.metadata(), "provenance": source,
        "formula": "round(65535*((1-alpha)*arithmetic_gray(independent_video)+alpha*fixed_linear_expansion(independent_spectrum)))",
        "time_expansion": "Global linear interpolation at dense coordinate x/112; endpoint values extended; then split into124 slices and2x2 pixel repeat",
        "learned_post_compositor": False, "optimization": False, "source_video_jointly_generated": False,
        "canonical_pngs": entries, "audio_reconstructed_from_actual_blended_pngs": True,
        "checks": checks, "quality_approved": False, "human_approved": False,
        "metrics": {"image_mae_to_independent_video": float(absolute_error/values),
            "image_psnr_to_independent_video_db": None if mse == 0 else float(-10*np.log10(mse)),
            "spectrum_rmse_to_independent_audio": rmse,
            "logmel_rmse_to_independent_audio": rmse*(LOG_MAX-LOG_MIN),
            "envelope_correlation_to_independent_audio": correlation(envelope(decoded["raw"]), envelope(reference["raw"]))},
        "metric_limits": "Transport and compositing-change measures only; neither independent source is perceptual ground truth. Alpha1 measures interpolation/FIR effects without a natural-scene video.",
        "video_sha256": sha_file(out/"video.mp4"), "audio_sha256": sha_file(out/"audio.wav"),
        "raw_audio_sha256": sha_file(out/"audio_raw.wav")}
    write_json(out/"manifest.json", report)
    return report, decoded["raw"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=REPO/"outputs/baselines/train-independent-v1/native")
    parser.add_argument("--joint", type=Path, default=REPO/"outputs/baselines/joint-train")
    parser.add_argument("--out", type=Path, default=REPO/"outputs/baselines/train-comparison-v1")
    parser.add_argument("--include-external-track-diagnostic", action="store_true",
                        help="Optionally create a separately labeled external-audio mux; not a frame-decoded demo")
    args = parser.parse_args()
    source, joint, out = inside(args.source), inside(args.joint), inside(args.out, REPO)
    if out.exists():
        raise FileExistsError("Choose a new comparison output; sources and prior results are preserved")
    cfg = read(source/"config.json"); capture = read(source/"independent_capture.json")
    published = read(REPO/"configs/train.json")
    if cfg.get("coupling_enabled") is not False or capture.get("coupling_enabled") is not False:
        raise ValueError("Require fresh explicitly uncoupled generation")
    comparable = {k: v for k, v in cfg.items() if k != "coupling_enabled"}
    expected = {k: v for k, v in published.items() if k != "coupling_enabled"}
    if comparable != expected:
        raise ValueError("Independent source must match the published train settings except coupling_enabled")
    trace = [json.loads(x) for x in (source/"sampling_trace.jsonl").read_text().splitlines()]
    if len(trace) != 50 or any(x["coupling_active"] or x["consensus"] is not None for x in trace):
        raise ValueError("Incomplete run or feedback observed in the independent source")
    if capture.get("final_capture_count") != 1 or capture.get("feedback_inactive") is not True:
        raise ValueError("Require one verified final independent audio capture")
    spectrum_path = source/capture["spectrum_file"]; audio_latent_path = source/capture["audio_latent_file"]
    if capture["spectrum_sha256"] != sha_file(spectrum_path) or capture["audio_latent_sha256"] != sha_file(audio_latent_path) or capture["config_sha256"] != sha_file(source/"config.json"):
        raise ValueError("Independent capture hashes differ from actual inputs")
    if capture["video_source_sha256"] != sha_file(source/"terminal_native_rgb.npy"):
        raise ValueError("Independent video differs from the read-only capture record")
    if capture["video_latent_sha256"] != sha_file(source/"final_latent.npy"):
        raise ValueError("Independent terminal video latent differs from its capture record")
    native = np.load(source/"terminal_native_rgb.npy", mmap_mode="r", allow_pickle=False)
    spectrum = np.load(spectrum_path, allow_pickle=False)
    if native.shape != (125, 512, 896, 3) or spectrum.shape != (256, 1024):
        raise ValueError("Unexpected independent source geometry")
    if not np.isfinite(spectrum).all() or spectrum.min() < 0 or spectrum.max() > 1:
        raise ValueError("Independent spectrum must be normalized grayscale")
    for frame in native:
        if not np.isfinite(frame).all() or frame.min() < 0 or frame.max() > 1:
            raise ValueError("Independent video must already be finite normalized RGB")
    joint_manifest = read(joint/"manifest.json")
    joint_source = joint_manifest.get("provenance", {}).get("source_sequence")
    joint_native = inside(PROJECT/joint_source) if joint_source else None
    recorded = read(REPO/"demos/baselines/provenance.json")["matched_controls"]
    if joint_native is not None and read(joint_native/"config.json") != published:
        raise ValueError("The joint source config differs from the published train config")
    if joint_native is None and not joint_manifest.get("canonical_release_verified"):
        raise ValueError("Use a clean generated joint result or a verified canonical train archive")
    if joint_native is None:
        pinned_joint = read(REPO/"demos/canonical-assets.json")["demos"]["train"]
        if (joint_manifest["provenance"].get("archive_sha256") != pinned_joint["video"]["sha256"]
            or joint_manifest.get("verification", {}).get("pixel_stream_sha256") != pinned_joint["expected"]["rgb48le_sha256"]):
            raise ValueError("The supplied canonical reference is not the pinned joint train")
    matched_controls = {"joint_source_native": str(joint_native.relative_to(PROJECT)) if joint_native else None,
        "joint_source_config_equals_published": True,
        "joint_original_sources_reloaded": joint_native is not None,
        "original_control_evidence": "demos/baselines/provenance.json",
        "original_control_evidence_sha256": sha_file(REPO/"demos/baselines/provenance.json"),
        "independent_config_only_difference": "coupling_enabled=false", "initial_noise": {}, "pre_feedback_contact_sheets": {}}
    for name, key in (("initial_video_noise.npy", "initial_video_noise_sha256"),
                      ("initial_audio_noise.npy", "initial_audio_noise_sha256")):
        old_hash = sha_file(joint_native/name) if joint_native else recorded["initial_noise"][name]["joint_sha256"]
        new_hash = sha_file(source/name)
        if old_hash != new_hash or new_hash != capture[key]:
            raise ValueError("Initial noise differs from the joint source or capture: " + name)
        matched_controls["initial_noise"][name] = {"joint_sha256": old_hash, "independent_sha256": new_hash, "bitexact": True}
    for name in ("step_0001.jpg", "step_0010.jpg", "step_0020.jpg"):
        a = joint_native/"checkpoints"/name if joint_native else None
        b = source/"checkpoints"/name
        if a is not None and a.exists() and b.exists():
            aa, bb = sha_file(a), sha_file(b)
            matched_controls["pre_feedback_contact_sheets"][name] = {"joint_sha256": aa, "independent_sha256": bb, "bitexact": aa == bb}
    selected = spectrum[:, 4:500].astype(np.float64)
    expanded = expand_spectrum(selected)
    out.mkdir(parents=True)
    audio_dir = out/"independent-audio"; audio_dir.mkdir()
    np.save(audio_dir/"selected_spectrum.npy", selected.astype(np.float32))
    torch.set_num_threads(4)
    vocoder = load_vocoder("cpu")
    with torch.inference_mode():
        raw = vocoder(image_to_logmel(torch.from_numpy(selected.astype(np.float32)))[None]).flatten().float().numpy()
    if raw.shape != (79360,):
        raise ValueError("Independent reference audio duration differs from4.96seconds")
    playback, gain = _apply_recorded_gain(raw, POLICY)
    sf.write(audio_dir/"audio_raw.wav", raw, 16000, subtype="FLOAT")
    sf.write(audio_dir/"audio_float.wav", playback, 16000, subtype="FLOAT")
    sf.write(audio_dir/"audio.wav", playback, 16000, subtype="PCM_16")
    reference = {"spectrum": selected, "raw": raw}
    provenance = {"native_source": str(source.relative_to(PROJECT)), "config_sha256": sha_file(source/"config.json"),
        "source_native_rgb_sha256": sha_file(source/"terminal_native_rgb.npy"),
        "source_capture_sha256": sha_file(source/"independent_capture.json"),
        "full_audio_spectrum_sha256": sha_file(spectrum_path), "audio_latent_sha256": sha_file(audio_latent_path),
        "source_vae_replay_performed": False,
        "source_verification": "Read-only capture/config/50-step inactive-feedback trace hashes; no additional VAE replay was performed for the independent source",
        "sampling_trace_sha256": sha_file(source/"sampling_trace.jsonl"),
        "native_interval": [1, 125], "audio_column_interval": [4, 500], "end_exclusive": True,
        "composer_sha256": sha_file(Path(__file__)), "audio_gain_policy": POLICY,
        "no_original_source_modification": True}
    write_json(audio_dir/"manifest.json", {"role": "independently_generated_external_audio", "provenance": provenance,
        "gain": gain, "decode": "Selected final independent spectrum columns4:500, original log-mel map and HiFiGAN once; no waveform crop/shift", "audio_sha256": sha_file(audio_dir/"audio.wav")})
    reports = {}; waves = {"external-audio": raw}
    for alpha in (0., .25, .5, .75, 1.):
        name = f"alpha-{int(alpha*100):03d}"
        reports[name], waves[name] = write_sequence(out/name, native, expanded, alpha, vocoder, reference, provenance)
    # The external-track companion is deliberately NOT frame-decoded audio.
    external_video = out/"independent-external-track.mp4"
    if args.include_external_track_diagnostic:
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-n", "-i", str(out/"alpha-000/video.mp4"),
            "-i", str(audio_dir/"audio.wav"), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(external_video)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-n", "-i", str(out/"alpha-000/video.mp4"),
        "-map", "0:v:0", "-an", "-c:v", "copy", "-movflags", "+faststart", str(out/"independent-silent.mp4")], check=True)
    # Reuse immutable bytes for the established joint comparator, never regenerate it.
    joint_copy = out/"joint-unchanged"; joint_copy.mkdir(); (joint_copy/"frames").mkdir()
    for name in ("timeline.json", "video.mp4", "video_exact.mkv", "audio.wav", "audio_float.wav", "audio_raw.wav", "manifest.json"):
        os.link(joint/name, joint_copy/name)
    for path in sorted((joint/"frames").glob("*.png")):
        os.link(path, joint_copy/"frames"/path.name)
    decoded_joint = decode_hq_audio(joint_copy, vocoder)
    if decoded_joint["layout"].frames != 124 or not np.array_equal(decoded_joint["raw"], sf.read(joint/"audio_raw.wav", dtype="float32")[0]):
        raise ArithmeticError("Unchanged joint comparator failed fresh pixel-only recovery")
    if decoded_joint["source"]["canonical_png_sha256"] != [item["sha256"] for item in joint_manifest["canonical_pngs"]]:
        raise ArithmeticError("Joint comparator PNGs differ from the supplied verified manifest")
    waves["joint-unchanged"] = decoded_joint["raw"]
    listening = out/"matched-listening"; listening.mkdir()
    attainable = [0.95*np.sqrt(np.mean(y.astype(np.float64)**2))/np.max(np.abs(y)) for y in waves.values() if np.max(np.abs(y)) > 0]
    target = min([.08]+attainable)
    listening_records = {}
    for name, y in waves.items():
        rms = float(np.sqrt(np.mean(y.astype(np.float64)**2))); scale = target/rms if rms else 1.
        sf.write(listening/f"{name}.wav", y*scale, 16000, subtype="FLOAT")
        listening_records[name] = {"constant_gain": scale, "target_rms": target, "source_rms": rms,
            "path": str((listening/f"{name}.wav").relative_to(out)), "sha256": sha_file(listening/f"{name}.wav")}
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "complete": True, "provenance": provenance,
        "matched_controls": matched_controls,
        "conditions": reports, "external_track_companion": ({"file": external_video.name,
            "sha256": sha_file(external_video), "audio_decoded_from_its_video_pixels": False}
            if args.include_external_track_diagnostic else None),
        "joint_comparator": {"original": str(joint.relative_to(PROJECT)), "unchanged_hardlinks": True,
            "video_sha256": sha_file(joint/"video.mp4"), "audio_sha256": sha_file(joint/"audio.wav"), "fresh_png_raw_audio_bitexact": True,
            "canonical_pngs_match_supplied_verified_manifest": True,
            "canonical_release_verified": joint_manifest.get("canonical_release_verified", False)},
        "matched_listening_copies": listening_records, "gpu_used": False, "published": False, "quality_approved": False,
        "limits": ["All preset blends are included; no winning alpha has been selected.",
            "The external-track companion can look or sound better but does not reconstruct its track from its unmodified image pixels.",
            "Alpha1 exposes linear interpolation and FIR loss without a scene; do not attribute that error solely to mixing the picture.",
            "Transport errors and compositing changes are not perceptual quality rankings or proof of synchronization."]}
    write_json(out/"comparison.json", report)
    print(json.dumps({"out": str(out), "complete": True, "conditions": list(reports), "published": False}))


if __name__ == "__main__":
    main()
