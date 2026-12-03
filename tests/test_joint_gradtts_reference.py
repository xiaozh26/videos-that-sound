"""The speech experiment keeps two live states and never exports their audio."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from videosthatsound import ROOT, joint_reference, joint_gradtts_reference as joint, speech_gray


def fixture(tmp_path, monkeypatch):
    cfg = json.loads((ROOT/'configs/speech/professor-male.json').read_text())
    source = tmp_path/'outputs/input/reference.png'; source.parent.mkdir(parents=True)
    Image.fromarray(np.full((24, 32, 3), 128, dtype=np.uint8)).save(source)
    cfg['reference'] = {'image': str(source.relative_to(tmp_path)),
        'sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'crop_box': None, 'resize': 'lanczos'}
    monkeypatch.setattr(joint, 'ROOT', tmp_path)
    monkeypatch.setattr(joint_reference, 'ROOT', tmp_path)
    return cfg, source


@pytest.mark.parametrize('bad', ['wrong_method', 'waveform_input', 'empty_text', 'text_mismatch',
    'speaker_bool', 'temperature_nan', 'seed_bool', 'legacy_audio_width', 'wrong_frames', 'float_fps', 'uncoupled'])
def test_invalid_or_ambiguous_speech_configuration_fails(tmp_path, monkeypatch, bad):
    cfg, _ = fixture(tmp_path, monkeypatch)
    if bad == 'wrong_method': cfg['method'] = 'ordinary_tts_overlay'
    elif bad == 'waveform_input': cfg['speech']['waveform'] = 'finished.wav'
    elif bad == 'empty_text': cfg['speech']['text'] = ''
    elif bad == 'text_mismatch': cfg['prompt']['audio'] = 'Different hidden conditioning'
    elif bad == 'speaker_bool': cfg['speech']['speaker_id'] = True
    elif bad == 'temperature_nan': cfg['speech']['temperature'] = float('nan')
    elif bad == 'seed_bool': cfg['seed'] = True
    elif bad == 'legacy_audio_width': cfg['audio_width'] = 1024
    elif bad == 'wrong_frames': cfg['frames'] = 253
    elif bad == 'float_fps': cfg['fps'] = 25.
    elif bad == 'uncoupled': cfg['coupling_enabled'] = False
    with pytest.raises(ValueError): joint.validate_config(cfg)


def test_valid_readout_excludes_conditioning_frame_and_has_fixed_duration(tmp_path, monkeypatch):
    cfg, _ = fixture(tmp_path, monkeypatch)
    layout = joint.validate_config(cfg)
    assert layout.frames == 124 and layout.target_cols == 428
    assert layout.audio_samples == 109368 and layout.duration == 4.96
    pixels, provenance = joint.load_reference(cfg)
    assert pixels.shape == (1, 512, 896, 3)
    assert provenance['input_kind'] == 'user_supplied_external_conditioning_image'
    assert provenance['reference_used_as_soundtrack'] is False


@pytest.mark.parametrize('validate_only', [False, True])
def test_ordinary_cli_routes_speech_before_models_or_output_creation(tmp_path, monkeypatch, validate_only):
    import vts
    path = tmp_path/'speech.json'
    path.write_text(json.dumps({'method': 'joint_gradtts_reference_v1', 'reference': {}}))
    monkeypatch.setattr(vts, 'doctor', lambda **k: pytest.fail('Wrong CLI reached model checks'))
    monkeypatch.setattr(vts, 'new_output', lambda *a: pytest.fail('Wrong CLI created an output'))
    args = SimpleNamespace(config=str(path), demo=None, validate_only=validate_only)
    with pytest.raises(ValueError, match='scripts/generate_speech_reference.py'):
        vts.generate(args)


def test_two_step_joint_mock_updates_both_states_preserves_anchor_and_never_uses_wav(tmp_path, monkeypatch):
    cfg, source = fixture(tmp_path, monkeypatch)
    cfg.update(frames=5, width=64, steps=2, coupling_start=0., coupling_end=1., coupling_every=1)
    layout = SimpleNamespace(target_cols=4, metadata=lambda: {'test_only_geometry': True, 'retained_frames': 4})
    monkeypatch.setattr(joint, 'validate_config', lambda cfg: layout)
    monkeypatch.setattr(joint, 'snapshot_sources', lambda out: {'test': 'mock'})
    monkeypatch.setattr(joint_reference, 'install_conditioning_read_guard', lambda *a: {'test': 'mock'})
    monkeypatch.setattr(joint, 'checkpointinfo', lambda *a: {'test': 'mock fixed decoder'})
    monkeypatch.setattr(joint, 'contact', lambda *a: None)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    monkeypatch.setattr(torch.cuda, 'reset_peak_memory_stats', lambda *a: None)
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda *a: 0)
    cfg['diagnostic_video_checkpoints'] = False
    models = []; speech_states = []
    class Video:
        def __init__(self, audio_enabled):
            assert audio_enabled is False
            self.device = torch.device('cpu'); self.anchor = None; models.append(self)
            self.video = SimpleNamespace(text_context=lambda *a, **k: ('positive', 'negative'),
                prepare_denoiser=lambda: None, metadata=lambda: {'test': 'video'}, predict_velocity=self.predict)
        def encode_video(self, rgb):
            positions = [0]+list(range(4, len(rgb), 4))
            values = torch.stack([rgb[i].mean() for i in positions]).clamp(.001, .999)
            state = torch.logit(values)[None, :, None, None].expand(48, -1, 32, 4).clone()
            if len(rgb) == 1: self.anchor = state.clone()
            else: state[:, :1] += rgb[1:].mean()  # Deliberately contaminates anchor unless explicitly removed.
            return state
        def decode_video(self, state):
            assert torch.equal(state[:, :1], self.anchor)
            positions = [0]+[i for i in range(1, state.shape[1]) for _ in range(4)]
            values = torch.sigmoid(state[0, positions, 0, 0])
            return values[:, None, None, None].expand(-1, 512, 64, 3).clone()
        def predict(self, state, *a, **kwargs):
            assert torch.equal(state[:, :1], self.anchor)
            assert torch.equal(kwargs['known_prefix'], self.anchor)
            result = torch.full_like(state, .1); result[:, :1] = 999
            return result
    class Speech:
        beta_min = .05; beta_max = 20.
        def __init__(self, **kwargs): pass
        def condition(self, text, speaker, target_columns):
            assert target_columns == 4
            return SimpleNamespace(mean=torch.zeros(1, 80, 4), mask=torch.ones(1, 1, 4),
                columns=4, metadata={'test': 'explicit text conditioning'})
        def initial_state(self, condition, **kwargs):
            return torch.full_like(condition.mean, .3), torch.ones_like(condition.mean)
        def score(self, state, *args):
            speech_states.append(state.clone())
            return -state*.5
        def metadata(self): return {'test': 'speech'}
    monkeypatch.setattr(joint, 'CoupledWan', Video); monkeypatch.setattr(joint, 'GradTTSExpert', Speech)
    def read(rgb, cfg):
        return rgb[1:].mean((1, 2, 3))[None].expand(80, -1).float()
    def project(rgb, target, cfg, **kwargs):
        proposed = rgb.clone(); proposed[1:] = proposed[1:]*.9+.05
        return proposed, {'test': 'mock differentiable-pixel proposal'}
    monkeypatch.setattr(speech_gray, 'read_speech_video', read)
    monkeypatch.setattr(speech_gray, 'project_speech_native_rgb', project)
    out = tmp_path/'outputs/new/native'
    manifest = joint.run(cfg, out)
    latent = np.load(out/'final_latent.npy'); actual = np.load(out/'terminal_native_rgb.npy')
    expected = models[0].decode_video(torch.from_numpy(latent)).numpy()
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(latent[:, :1], np.load(out/'anchor_latent.npy'))
    assert len(speech_states) == 2 and not torch.equal(speech_states[0], speech_states[1])
    assert all(row['coupling_active'] and row['conditioning_first_latent_unchanged'] for row in manifest['sampling_trace'])
    assert all(row['consensus']['audio_direct_mel_feedback']['applied_rms'] > 0 for row in manifest['sampling_trace'])
    assert all(row['consensus']['video_codec_feedback']['applied_rms'] > 0 for row in manifest['sampling_trace'])
    assert manifest['finished_waveform_input'] is False and manifest['fixed_target_spectrogram_input'] is False
    assert manifest['audio_state_used_as_soundtrack'] is False
    assert not list(out.rglob('*.wav')) and not list(out.rglob('*.mp4'))
    assert hashlib.sha256(source.read_bytes()).hexdigest() == cfg['reference']['sha256']
