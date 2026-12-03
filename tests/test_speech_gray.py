"""CPU contracts for the speech pixel operator and PNG-only reconstruction."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.signal import firwin, resample_poly
import torch

from videosthatsound import speech_gray as speech
from videosthatsound import speech_gray_hq as hq


CFG = {"frames": 5, "height": 512, "width": 64, "fps": 25.}
SIGNATURE = {"model": "official_gradtts_hifigan_80mel_22050",
             "vocoder_sha256": "1"*64, "vocoder_config_sha256": "2"*64}


def independent_frequency_matrix():
    # Integrate each source row's unit-width cell over each 3.2-row output bin.
    f = np.zeros((80, 256), dtype=np.float64)
    for target in range(80):
        start, stop = target*3.2, (target+1)*3.2
        for row in range(256):
            f[target, row] = max(0., min(stop, row+1)-max(start, row))/3.2
    return f


def independent_readout(gray):
    frames, height, width = gray.shape
    assert height == 512
    area = gray.astype(np.float64).reshape(frames, 256, 2, width//2, 2).mean((2, 4))
    canvas = area.transpose(1, 0, 2).reshape(256, frames*width//2)
    down = width//8
    base = resample_poly(canvas, 1, down, axis=1,
        window=firwin(20*down+1, 1/down, window=("kaiser", 5.)), padtype="reflect")
    base = np.clip(base, 0, 1).astype(np.float32).astype(np.float64)
    reduced = independent_frequency_matrix() @ base
    result = resample_poly(reduced, 441, 512, axis=1,
        window=firwin(10241, 1/512, window=("kaiser", 5.)), padtype="reflect")
    return np.clip(result, 0, 1).astype(np.float32)


def native_fixture(seed=123):
    rng = np.random.default_rng(seed)
    return .3+.4*rng.random((5, 512, 64, 3))


def test_retained_timing_uses_native_speech_hop_and_deterministic_tail_trim():
    layout = speech.SpeechGrayLayout.from_config({**CFG, "frames": 125, "width": 896})
    assert layout.frames == 124
    assert layout.base.target_cols == 496
    assert layout.target_cols == 428
    assert layout.audio_samples == 109368
    assert layout.duration == 4.96
    metadata = layout.metadata()
    assert metadata["vocoder_samples_before_trim"] == 109568
    assert metadata["tail_samples_removed"] == 200
    assert metadata["native_conditioning_frame_included"] is False
    assert metadata["waveform_resampling"] is False
    assert speech.SpeechGrayLayout.from_metadata(metadata) == layout


@pytest.mark.parametrize("bad", [{"frames": 4}, {"frames": True}, {"width": 32},
    {"width": 65}, {"height": 256}, {"fps": 24}, {"fps": True}])
def test_config_rejects_unsupported_geometry_and_timing(bad):
    with pytest.raises(ValueError):
        speech.SpeechGrayLayout.from_config({**CFG, **bad})


def test_numpy_and_torch_match_an_independent_area_fir_frequency_rational_reference():
    rgb = native_fixture()
    gray = rgb[1:].mean(-1)
    layout = speech.SpeechGrayLayout.from_config(CFG)
    expected = independent_readout(gray)
    actual, audit = speech.speech_readout_numpy(gray, layout, return_diagnostics=True)
    differentiable, torch_audit = speech.read_speech_video(torch.from_numpy(rgb), CFG,
                                                        return_diagnostics=True)
    np.testing.assert_allclose(actual, expected, atol=6e-8, rtol=0)
    np.testing.assert_allclose(differentiable.numpy(), expected, atol=6e-8, rtol=0)
    assert actual.shape == (80, 14)
    assert audit["clipped_fraction"] == 0
    assert torch_audit["excluded_conditioning_frames"] == 1
    assert torch_audit["retained_frames"] == 4


def test_frequency_area_weights_preserve_dc_and_have_expected_overlap_support():
    f = speech.frequency_weights()
    np.testing.assert_allclose(f, independent_frequency_matrix(), atol=2e-14, rtol=0)
    np.testing.assert_allclose(f.sum(1), 1, atol=2e-14, rtol=0)
    np.testing.assert_allclose(f[0, :5], [1/3.2, 1/3.2, 1/3.2, .2/3.2, 0], atol=1e-14)
    assert np.count_nonzero(f[0]) == 4


def test_full_gradient_matches_independent_operator_adjoint_and_excludes_anchor():
    rgb = torch.tensor(native_fixture(), dtype=torch.float64, requires_grad=True)
    rng = np.random.default_rng(234)
    upstream = rng.normal(size=(80, 14))
    result = speech.read_speech_video(rgb, CFG)
    (result.double()*torch.from_numpy(upstream)).sum().backward()
    # Build both temporal operators independently by filtering basis impulses.
    base_matrix = resample_poly(np.eye(128), 1, 8, axis=0,
        window=firwin(161, 1/8, window=("kaiser", 5.)), padtype="reflect")
    rational_matrix = resample_poly(np.eye(16), 441, 512, axis=0,
        window=firwin(10241, 1/512, window=("kaiser", 5.)), padtype="reflect")
    # Match only the declared float32 casts in the chain rule, not its filter code.
    up = upstream.astype(np.float32).astype(np.float64)
    after_base = independent_frequency_matrix().T @ up @ rational_matrix
    after_base = after_base.astype(np.float32).astype(np.float64)
    canonical = (after_base @ base_matrix).reshape(256, 4, 32).transpose(1, 0, 2)
    expected = np.zeros_like(rgb.detach().numpy())
    expected[1:] = np.repeat(np.repeat(canonical, 2, axis=1), 2, axis=2)[..., None]/12
    np.testing.assert_allclose(rgb.grad.numpy(), expected, atol=4e-8, rtol=2e-6)
    assert torch.count_nonzero(rgb.grad[0]) == 0
    assert torch.count_nonzero(rgb.grad[1:]) > 0
    changed = rgb.detach().clone(); changed[0] = 1-changed[0]
    torch.testing.assert_close(speech.read_speech_video(changed, CFG), result.detach(), rtol=0, atol=0)


def test_area_rational_operator_dot_product_identity():
    rng = np.random.default_rng(345)
    f = speech.frequency_weights(); r = speech.time_weights(16)
    x = rng.normal(size=(256, 16)); y = rng.normal(size=(80, 14))
    forward = f @ x @ r.T
    adjoint = f.T @ y @ r
    np.testing.assert_allclose(np.sum(forward*y), np.sum(x*adjoint), atol=2e-13, rtol=2e-13)


def test_logmel_map_has_explicit_frequency_flip_and_is_reversible():
    gray = torch.linspace(0, 1, 80)[:, None].repeat(1, 14)
    mel = speech.gray_to_logmel(gray)
    torch.testing.assert_close(mel[0], torch.full((14,), speech.LOG_MAX), atol=1e-6, rtol=0)
    torch.testing.assert_close(mel[-1], torch.full((14,), speech.LOG_MIN), atol=1e-6, rtol=0)
    torch.testing.assert_close(speech.logmel_to_gray(mel), gray, atol=1e-7, rtol=0)


@pytest.mark.parametrize("bad", [np.zeros((4, 512, 64), dtype=np.uint16),
    np.full((4, 512, 64), np.nan), np.full((4, 512, 64), 1.001),
    np.full((4, 512, 64), -.001), np.zeros((5, 512, 64))])
def test_numpy_readout_rejects_nonphysical_inputs(bad):
    with pytest.raises(ValueError):
        speech.speech_readout_numpy(bad, speech.SpeechGrayLayout.from_config(CFG))


def test_projection_descends_respects_rms_and_never_changes_input_or_anchor():
    rgb = torch.tensor(native_fixture(), dtype=torch.float32)
    saved = rgb.clone()
    initial = speech.read_speech_video(rgb, CFG)
    target = (initial+.06).clamp(0, 1)
    projected, report = speech.project_speech_native_rgb(rgb, target, CFG,
        steps=4, attempts=6, max_rms=.04, regularization=.002)
    assert report["steps_accepted"] >= 1
    assert report["final_spectral_rms"] < report["initial_spectral_rms"]
    assert report["pixel_delta_rms"] <= .04+2e-7
    assert 0 <= projected.min() <= projected.max() <= 1
    assert torch.equal(rgb, saved)
    assert torch.equal(projected[0], saved[0])
    assert not torch.equal(projected[1:], saved[1:])
    assert report["terminal_projection"] is False
    assert report["external_audio_or_spectrum_input"] is False
    accepted = [h for h in report["history"] if h["accepted"]]
    errors = [h["trials"][-1]["spectral_mse"] for h in accepted]
    assert all(b < a for a, b in zip(errors, errors[1:]))


@pytest.mark.parametrize("mutation", [
    lambda m: m.update(transcript="Unexpected hidden conditioning"),
    lambda m: m["speech_time_resampling"].update(up=442),
    lambda m: m["frequency_reduction"].update(weights_sha256_float64_le="0"*64),
    lambda m: m["log_mel"].update(log_min=-10),
    lambda m: m.update(native_conditioning_frame_included=True),
    lambda m: m.update(tail_samples_removed=0),
])
def test_layout_metadata_is_a_strict_operator_contract(mutation):
    metadata = speech.SpeechGrayLayout.from_config(CFG).metadata()
    mutation(metadata)
    with pytest.raises(ValueError):
        speech.SpeechGrayLayout.from_metadata(metadata)


def png_sequence(tmp_path, monkeypatch):
    monkeypatch.setattr(hq, "ROOT", tmp_path)
    monkeypatch.setattr(hq, "vocoder_signature", lambda: deepcopy(SIGNATURE))
    sequence = tmp_path/"frames_only"; (sequence/"frames").mkdir(parents=True)
    layout = speech.SpeechGrayLayout.from_config(CFG)
    rows = np.linspace(.25, .65, 512)[:, None]
    for i in range(4):
        gray = np.rint(np.broadcast_to(rows+.02*i, (512, 64))*65535).astype(np.uint16)
        rgb = np.repeat(gray[..., None], 3, axis=-1)
        assert cv2.imwrite(str(sequence/"frames"/f"{i:04d}.png"), rgb)
    timeline = {"schema": speech.SCHEMA, "layout": layout.metadata(),
                "audio_reconstruction": deepcopy(hq.POLICY), "vocoder": deepcopy(SIGNATURE)}
    (sequence/"timeline.json").write_text(json.dumps(timeline))
    return sequence, layout


def test_fresh_png_only_decode_needs_no_manifest_text_audio_or_generation_state(tmp_path, monkeypatch):
    sequence, layout = png_sequence(tmp_path, monkeypatch)
    # These deliberately corrupt unrelated files must not be opened by decoding.
    forbidden = {"manifest.json", "config.json", "audio.wav", "speech_state.npy", "terminal_native_rgb.npy"}
    for name in forbidden: (sequence/name).write_bytes(b"POISON: not an input to reconstruction")
    original_read_text = Path.read_text
    def guarded_read_text(path, *args, **kwargs):
        if path.name in forbidden: raise AssertionError(f"Undeclared decoder input: {path.name}")
        return original_read_text(path, *args, **kwargs)
    monkeypatch.setattr(Path, "read_text", guarded_read_text)
    calls = []
    def vocoder(mel):
        calls.append(mel.clone())
        assert mel.shape == (1, 80, layout.target_cols)
        return torch.linspace(-.5, .5, layout.target_cols*256)[None, None]
    decoded = hq.decode_speech_audio(sequence, vocoder=vocoder)
    assert len(calls) == 1
    expected = np.linspace(-.5, .5, layout.target_cols*256, dtype=np.float32)
    # Torch linspace can differ by one float32 ULP from NumPy.
    np.testing.assert_allclose(decoded["raw"], expected[:layout.audio_samples], atol=6e-8, rtol=0)
    assert decoded["raw"].shape == (3528,)
    assert layout.target_cols*256-len(decoded["raw"]) == 56
    np.testing.assert_array_equal(decoded["raw"], decoded["audio"])
    assert decoded["source"]["text_reference_image_audio_state_or_wav_read"] is False
    assert len(decoded["source"]["frames"]) == 4
    assert decoded["gain"]["combined_gain"] == 1
    assert decoded["runtime"]["device"] == "cpu"


@pytest.mark.parametrize("kind", ["rgb8", "chromatic", "missing", "extra", "timeline_text", "vocoder_hash"])
def test_png_decoder_rejects_wrong_pixels_frame_lists_and_hidden_metadata(tmp_path, monkeypatch, kind):
    sequence, _ = png_sequence(tmp_path, monkeypatch)
    first = sequence/"frames/0000.png"
    if kind == "rgb8": cv2.imwrite(str(first), np.full((512, 64, 3), 100, np.uint8))
    elif kind == "chromatic":
        pixels = cv2.imread(str(first), cv2.IMREAD_UNCHANGED); pixels[0, 0, 1] += 1
        cv2.imwrite(str(first), pixels)
    elif kind == "missing": first.unlink()
    elif kind == "extra": (sequence/"frames/9999.png").write_bytes(first.read_bytes())
    else:
        p = sequence/"timeline.json"; data = json.loads(p.read_text())
        if kind == "timeline_text": data["text"] = "A hidden transcript"
        else: data["vocoder"]["vocoder_sha256"] = "0"*64
        p.write_text(json.dumps(data))
    with pytest.raises(ValueError): hq.load_speech_spectrum(sequence)


def test_wrong_vocoder_hop_or_nonfinite_output_is_rejected(tmp_path, monkeypatch):
    sequence, layout = png_sequence(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="vocoder"):
        hq.decode_speech_audio(sequence, vocoder=lambda _: torch.zeros(layout.target_cols*160))
    with pytest.raises(ValueError, match="vocoder"):
        hq.decode_speech_audio(sequence, vocoder=lambda _: torch.full((layout.target_cols*256,), float("nan")))
