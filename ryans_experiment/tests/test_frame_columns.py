"""CPU checks for the frame-column readout experiment."""
import inspect
import json
import shutil

import cv2
import numpy as np
import pytest
import soundfile as sf
import torch

from videosthatsound import ROOT
from videosthatsound import gray_time_hq as original_hq
from videosthatsound.color_frames import read_canonical_pixels
from videosthatsound.gray_time_adapter import GrayTimeLayout
from videosthatsound import gray_time_native_view as original_view
from videosthatsound.representation import image_to_logmel

from ryans_experiment import hq
from ryans_experiment._reuse import with_globals
from ryans_experiment.frame_columns import FrameColumnLayout, readout_numpy, readout_torch
from ryans_experiment.native_view import project_native_rgb, readout_native_rgb
from ryans_experiment.sampler import validate_config


class TinyVocoder:
    """Deterministic stand-in for HiFi-GAN (same probe as tests/test_core_contracts.py)."""
    def __init__(self):
        self.calls = []

    def __call__(self, mel):
        self.calls.append(mel.clone())
        return torch.tanh(mel.mean(1)/20).repeat_interleave(160, -1)[:, None]


def test_weights_are_linear_interpolation_between_frame_centres():
    layout = FrameColumnLayout(frames=2, width=8, fps=25)
    assert layout.target_cols == 8
    rows = np.zeros((2, 256, 8)); rows[1] = 1
    actual = readout_numpy(rows, layout)[0]
    # Column centres sit at frame positions j/4 - 3/8, held at both ends.
    np.testing.assert_allclose(actual, [0, 0, .125, .375, .625, .875, 1, 1], atol=1e-7)
    weights = layout.weights
    np.testing.assert_allclose(weights.sum(0), 1, atol=0)
    assert (weights >= 0).all() and ((weights > 0).sum(0) <= 2).all()


@pytest.mark.parametrize('name', ['tiger', 'train', 'dog', 'wave'])
def test_released_configs_validate_with_four_columns_per_frame(name):
    cfg = json.loads((ROOT/'configs'/f'{name}.json').read_text())
    layout, owned = validate_config(cfg)
    assert isinstance(layout, FrameColumnLayout) and layout.width == 448
    assert owned == layout.target_cols == 500 == 4*layout.frames


def test_zero_mean_row_texture_is_silent_anywhere_in_the_row():
    layout = FrameColumnLayout(frames=3, width=64, fps=25)
    rng = np.random.default_rng(3)
    base = np.full((3, 256, 64), .5)
    texture = rng.uniform(-.4, .4, base.shape)
    texture -= texture.mean(-1, keepdims=True)
    np.testing.assert_allclose(readout_numpy(base+texture, layout), readout_numpy(base, layout), atol=1e-6)


def test_frame_change_only_affects_neighbouring_columns():
    layout = FrameColumnLayout(frames=6, width=16, fps=25)
    frames = np.full((6, 256, 16), .3); changed = frames.copy(); changed[2] = .8
    touched = np.flatnonzero(np.any(readout_numpy(changed, layout) != readout_numpy(frames, layout), axis=0))
    # Frame 2 is interpolated into columns between the centres of frames 1 and 3.
    assert touched.min() == 6 and touched.max() == 13


def test_numpy_and_torch_readouts_agree():
    layout = FrameColumnLayout(frames=5, width=32, fps=25)
    gray = np.random.default_rng(4).uniform(0, 1, (5, 256, 32))
    torch.testing.assert_close(torch.from_numpy(readout_numpy(gray, layout)),
                               readout_torch(torch.from_numpy(gray), layout).float(), atol=1e-7, rtol=0)


def test_native_readout_gradient_is_flat_across_each_row():
    layout = FrameColumnLayout(frames=3, width=8, fps=25)
    rgb = torch.full((3, 512, 16, 3), .5, dtype=torch.float64, requires_grad=True)
    readout_native_rgb(rgb, layout)[10].sum().backward()
    grad = rgb.grad
    row = grad[:, 20:22]  # canonical row 10 = native rows 20 and 21
    assert torch.all(row == row[:, :1, :1, :1]) and row.abs().sum() > 0
    assert grad[:, :20].abs().sum() == 0 and grad[:, 22:].abs().sum() == 0


def test_reused_pixel_proposal_reduces_frame_column_error_within_trust_region():
    layout = FrameColumnLayout(frames=5, width=8, fps=25)
    rgb = torch.from_numpy(np.random.default_rng(5).uniform(.2, .8, (5, 512, 16, 3))).float()
    target = torch.full((256, layout.target_cols), .3, dtype=torch.float64)
    proposed, report = project_native_rgb(rgb, target, layout, steps=6, max_rms=.25)
    assert report['final_spectral_mse'] < report['initial_spectral_mse']
    assert report['pixel_delta_rms'] <= .25+2e-7
    # The original function is untouched: it still calls the original FIR readout.
    original = inspect.unwrap(original_view.project_native_rgb)
    assert original.__globals__['readout_native_rgb'] is original_view.readout_native_rgb


def test_with_globals_rejects_unknown_names():
    with pytest.raises(NameError):
        with_globals(original_hq.load_hq_spectrogram, not_a_real_global=1)


def test_layout_metadata_round_trip_and_original_decoder_rejects_it():
    layout = FrameColumnLayout(frames=4, width=16, fps=25)
    assert FrameColumnLayout.from_metadata(layout.metadata()) == layout
    with pytest.raises(ValueError):
        GrayTimeLayout.from_metadata(layout.metadata())


def _native_source(tmp_path, monkeypatch, frames=5, width=32):
    monkeypatch.setattr(original_hq, 'ROOT', tmp_path)
    monkeypatch.setitem(hq._export.__globals__, 'ROOT', tmp_path)
    source = tmp_path/'native'; source.mkdir()
    native = np.random.default_rng(91).uniform(.1, .9, (frames, 512, width, 3)).astype(np.float32)
    np.save(source/'terminal_native_rgb.npy', native)
    hq.write_json(source/'manifest.json', {'native_to_canonical_downsample': 2,
        'config': {'fps': 25, 'frames': frames, 'height': 512, 'width': width, 'prompt': {'image': 't', 'audio': 't'}}})
    return source, native


def test_hq_export_decodes_from_pngs_with_the_frame_column_readout(tmp_path, monkeypatch):
    source, native = _native_source(tmp_path, monkeypatch)
    first = TinyVocoder(); out = tmp_path/'hq'
    report = hq.export_hq_gray_time(source, out, drop_first=1, vocoder=first, mux=False)
    assert report['layout']['schema'] == hq.SCHEMA and report['layout']['frames'] == 4
    assert 'ryans_experiment/frame_columns.py' in report['source_sha256']
    assert (out/'source_snapshot'/'ryans_experiment__frame_columns.py').is_file()
    # Independent PNG-only decode gives the identical vocoder input.
    minimal = tmp_path/'png_only'; minimal.mkdir()
    shutil.copytree(out/'frames', minimal/'frames'); shutil.copyfile(out/'timeline.json', minimal/'timeline.json')
    second = TinyVocoder(); decoded = hq.decode_hq_audio(minimal, second)
    torch.testing.assert_close(first.calls[0], second.calls[0], atol=0, rtol=0)
    np.testing.assert_array_equal(sf.read(out/'audio_float.wav', dtype='float32')[0], decoded['audio'])
    # That input is exactly row means of the 2x2-averaged PNG gray, interpolated in time.
    gray = np.stack([read_canonical_pixels(out/'frames'/f'{i:04d}.png')[..., 0] for i in range(4)]).astype(np.float64)
    effective = gray.reshape(4, 256, 2, 16, 2).sum(axis=(2, 4))/(4*65535)
    expected = image_to_logmel(torch.from_numpy(readout_numpy(effective, decoded['layout'].effective)))
    torch.testing.assert_close(decoded['mel'], expected, atol=0, rtol=0)
    assert decoded['mel'].shape == (256, 16)
    # Pixels drive the sound: darkening one frame changes it.
    changed = minimal/'frames/0000.png'; changed.chmod(0o644)
    pixels = read_canonical_pixels(changed); pixels[:] = 0; assert cv2.imwrite(str(changed), pixels)
    assert not np.array_equal(hq.decode_hq_audio(minimal, TinyVocoder())['spectrum'], decoded['spectrum'])


def test_original_and_experiment_decoders_refuse_each_others_outputs(tmp_path, monkeypatch):
    source, _ = _native_source(tmp_path, monkeypatch)
    hq.export_hq_gray_time(source, tmp_path/'experiment', drop_first=0, vocoder=TinyVocoder(), mux=False)
    original_hq.export_hq_gray_time(source, tmp_path/'original', drop_first=0, vocoder=TinyVocoder(), mux=False)
    with pytest.raises(ValueError, match='schema'):
        original_hq.decode_hq_audio(tmp_path/'experiment', TinyVocoder())
    with pytest.raises(ValueError, match='schema'):
        hq.decode_hq_audio(tmp_path/'original', TinyVocoder())
