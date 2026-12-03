"""CPU checks for explicit external-image conditioning and joint anchor updates."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from videosthatsound import ROOT
from videosthatsound import joint_reference as reference
from videosthatsound import gray_time_native_export


def fixture(root):
    path = root/'outputs/inputs/reference.png'; path.parent.mkdir(parents=True)
    rgb = np.zeros((20, 30, 3), dtype=np.uint8)
    rgb[4:16, 8:22] = [40, 100, 180]
    Image.fromarray(rgb).save(path)
    cfg = json.loads((ROOT/'configs/dog.json').read_text())
    cfg.update(frames=5, width=64, steps=2, coupling_start=0., coupling_end=1., coupling_every=1)
    cfg['pixel_proposal'] = {'steps': 2, 'max_rms': .1, 'attempts': 3, 'regularization': .002}
    cfg['reference'] = {'image': str(path.relative_to(root)),
        'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'crop_box': [8, 4, 22, 16], 'resize': 'lanczos'}
    return cfg, path


def test_declared_crop_retains_known_pixels_and_honest_external_provenance(tmp_path, monkeypatch):
    cfg, path = fixture(tmp_path)
    monkeypatch.setattr(reference, 'ROOT', tmp_path)
    values, info = reference.load_reference(cfg)
    assert values.shape == (1, 512, 64, 3) and values.dtype == np.float32
    expected = np.array([40, 100, 180], dtype=np.float32)/255
    np.testing.assert_array_equal(values, np.broadcast_to(expected, values.shape))
    assert info['source_image_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert info['input_kind'] == 'user_supplied_external_conditioning_image'
    assert info['generated_prefix_claimed'] is False
    assert info['preprocessing']['crop_box_after_exif'] == [8, 4, 22, 16]
    assert info['anchor_rgb_float32_sha256'] == hashlib.sha256(values.tobytes()).hexdigest()
    assert path.read_bytes().startswith(b'\x89PNG')  # The declared original was not rewritten.


@pytest.mark.parametrize('kind', ['bad_hash', 'out_of_bounds', 'bool_crop', 'float_crop', 'reversed_crop',
    'bad_resize', 'extra_reference_key', 'outside_source', 'missing_source', 'uncoupled', 'continuation', 'windows'])
def test_invalid_or_mislabeled_reference_inputs_fail(tmp_path, monkeypatch, kind):
    cfg, path = fixture(tmp_path)
    monkeypatch.setattr(reference, 'ROOT', tmp_path)
    if kind == 'bad_hash': cfg['reference']['sha256'] = '0'*64
    elif kind == 'out_of_bounds': cfg['reference']['crop_box'] = [0, 0, 31, 20]
    elif kind == 'bool_crop': cfg['reference']['crop_box'][0] = True
    elif kind == 'float_crop': cfg['reference']['crop_box'][0] = 8.0
    elif kind == 'reversed_crop': cfg['reference']['crop_box'] = [10, 4, 8, 16]
    elif kind == 'bad_resize': cfg['reference']['resize'] = 'generated repaint'
    elif kind == 'extra_reference_key': cfg['reference']['generated_prefix'] = True
    elif kind == 'outside_source': cfg['reference']['image'] = str(Path(__file__).resolve())
    elif kind == 'missing_source': cfg['reference']['image'] = 'outputs/missing.png'
    elif kind == 'uncoupled': cfg['coupling_enabled'] = False
    elif kind == 'continuation': cfg['continuation'] = {}
    elif kind == 'windows': cfg['video_temporal_window'] = {}
    with pytest.raises(ValueError): reference.load_reference(cfg)


def test_changed_reference_file_cannot_reuse_old_declared_hash(tmp_path, monkeypatch):
    cfg, path = fixture(tmp_path)
    monkeypatch.setattr(reference, 'ROOT', tmp_path)
    Image.fromarray(np.full((20, 30, 3), 200, dtype=np.uint8)).save(path)
    with pytest.raises(ValueError, match='SHA256'): reference.load_reference(cfg)


def test_read_guard_labels_external_image_and_rejects_sibling_audio(tmp_path):
    script = r'''
from pathlib import Path
import sys
from videosthatsound.joint_reference import install_conditioning_read_guard
r=Path(sys.argv[1]);p=r/'outputs/inputs';p.mkdir(parents=True)
image=p/'reference.png';image.write_bytes(b'image')
(p/'unrelated.wav').write_bytes(b'wave')
out=r/'outputs/new';out.mkdir()
audit=install_conditioning_read_guard(r,out,image)
assert image.read_bytes()==b'image'
try:(p/'unrelated.wav').read_bytes()
except PermissionError:pass
else:raise AssertionError('Undeclared soundtrack was readable')
(out/'own.txt').write_text('allowed')
assert (out/'own.txt').read_text()=='allowed'
assert audit['reference_image_reads']==['outputs/inputs/reference.png']
assert 'allowed_generated_source_files' not in audit
assert audit['conditioning_input_kind'].startswith('explicit external')
assert len(audit['rejected_reads'])==1
'''
    subprocess.run([sys.executable, '-c', script, str(tmp_path)], cwd=ROOT,
        check=True, capture_output=True)


@pytest.mark.parametrize('validate_only', [False, True])
def test_standard_cli_rejects_reference_before_model_or_output_work(tmp_path, monkeypatch, validate_only):
    import vts
    path = tmp_path/'reference.json'
    path.write_text(json.dumps({'reference': {'image': 'must-not-be-read.png'}}))
    monkeypatch.setattr(vts, 'doctor', lambda **kwargs: pytest.fail('Wrong CLI reached model checks'))
    monkeypatch.setattr(vts, 'new_output', lambda *args: pytest.fail('Wrong CLI created output'))
    args = SimpleNamespace(config=str(path), demo=None, validate_only=validate_only)
    with pytest.raises(ValueError, match=r'scripts/generate_reference.py'):
        vts.generate(args)


def test_two_step_mock_keeps_image_anchor_but_changes_free_video_and_uses_joint_feedback(tmp_path, monkeypatch):
    cfg, path = fixture(tmp_path)
    monkeypatch.setattr(reference, 'ROOT', tmp_path)
    monkeypatch.setattr(reference, 'snapshot_sources', lambda out: {'test': 'mock source'})
    audits = []
    def guard(root, out, declared):
        assert declared == path
        audits.append(declared)
        return {'allowed_conditioning_image': str(path.relative_to(root)), 'generated_prefix_claimed': False}
    monkeypatch.setattr(reference, 'install_conditioning_read_guard', guard)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    monkeypatch.setattr(torch.cuda, 'reset_peak_memory_stats', lambda *a: None)
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda *a: 0)
    monkeypatch.setattr(reference, 'contact', lambda *a: None)
    audio_dir = tmp_path/'models/audio'; audio_dir.mkdir(parents=True)
    (audio_dir/'manifest.json').write_text('{}')
    monkeypatch.setattr(reference, 'model_path', lambda name: audio_dir)
    predicted = []; encoded_frames = []
    class Fake:
        def __init__(self, **kwargs):
            self.device = torch.device('cpu'); self.anchor = None
            self.video = SimpleNamespace(text_context=lambda *a, **kw: (['positive'], ['negative']),
                prepare_denoiser=lambda: None, pipeline=SimpleNamespace(model=SimpleNamespace(cpu=lambda: None)),
                metadata=lambda: {'test': 'fake'}, predict_velocity=self.predict)
            self.audio = SimpleNamespace(embeddings=lambda *a: None,
                predict=lambda a, *args: torch.zeros_like(a))
            self.audio_schedule = SimpleNamespace(alphas_cumprod=torch.linspace(.001, .999, 1000))
        def encode_video(self, rgb):
            encoded_frames.append(len(rgb))
            positions = [0]+list(range(4, len(rgb), 4))
            means = torch.stack([rgb[i].mean() for i in positions]).clamp(.001, .999)
            z = torch.logit(means)[None, :, None, None].expand(48, -1, 32, 4).clone()
            if len(rgb) == 1:
                self.anchor = z.clone()
            else:
                # Make the codec's first latent depend on free pixels too: the
                # sampler must explicitly zero feedback instead of assuming it.
                z[:, :1] += rgb.mean()*.05
            return z
        def decode_video(self, z):
            assert self.anchor is not None and torch.equal(z[:, :1], self.anchor)
            positions = [0]+[i for i in range(1, z.shape[1]) for _ in range(4)]
            values = torch.sigmoid(z[0, positions, 0, 0])
            return values[:, None, None, None].expand(-1, 512, 64, 3).clone()
        def predict(self, z, t, positive, negative, **kwargs):
            assert torch.equal(kwargs['known_prefix'], self.anchor)
            assert torch.equal(z[:, :1], self.anchor)
            predicted.append(z.clone())
            result = torch.full_like(z, .1); result[:, :1] = 999
            return result
        def decode_audio(self, a):
            return torch.sigmoid(a.mean()).expand(1, 256, 1024, 3).clone()
        def encode_audio(self, rgb):
            return torch.logit(rgb.float().mean().clamp(.001, .999)).expand(1, 4, 32, 128).clone()
    monkeypatch.setattr(reference, 'CoupledWan', Fake)
    exported = []
    def export(out, rgb, layout, *args, **kwargs):
        assert rgb.shape == (5, 512, 64, 3)
        exported.append(rgb.copy())
        return {'native_view': {'native_array_c_order_bytes_sha256': hashlib.sha256(rgb.tobytes()).hexdigest()}}
    monkeypatch.setattr(gray_time_native_export, 'export_gray_time_native', export)
    out = tmp_path/'outputs/reference/native'
    manifest = reference.run(cfg, out)
    assert len(predicted) == 2 and not torch.equal(predicted[0][:, 1:], predicted[1][:, 1:])
    assert encoded_frames == [1, 5, 5] and audits == [path]
    anchor = np.load(out/'anchor_latent.npy'); terminal = np.load(out/'final_latent.npy')
    np.testing.assert_array_equal(terminal[:, :1], anchor)
    assert all(row['conditioning_first_latent_unchanged'] for row in manifest['sampling_trace'])
    assert manifest['sampling_trace'][-1]['coupling_active']
    assert manifest['sampling_trace'][-1]['consensus']['first_video_latent_feedback_zero']
    saved = np.load(out/'terminal_native_rgb.npy')
    np.testing.assert_array_equal(saved, exported[0])
    assert not np.array_equal(saved[:1], np.load(out/'anchor_rgb.npy')), 'The supplied RGB must not be pasted into the final video'
    provenance = json.loads((out/'reference_provenance.json').read_text())
    assert provenance['input_kind'] == 'user_supplied_external_conditioning_image'
    assert provenance['generated_prefix_claimed'] is False
    assert manifest['audio_state_used_as_soundtrack'] is False
    assert manifest['terminal_spectrum_projection'] is False
    assert manifest['external_conditioning_image_used'] is True
    assert manifest['identity_review']['decoder_input'] is False
    assert manifest['identity_review']['identity_preservation_approved'] is False
    assert (out/'reference-comparison.jpg').is_file()
    assert not (out/'continuation_provenance.json').exists()


def verifier_fixture(root, monkeypatch):
    cfg, image = fixture(root)
    monkeypatch.setattr(reference, 'ROOT', root)
    pixels, info = reference.load_reference(cfg)
    sequence = root/'outputs/completed/native'; sequence.mkdir(parents=True)
    arrays = {'anchor_rgb': pixels, 'anchor_latent': np.zeros((48, 1, 32, 4), dtype=np.float32),
        'final_latent': np.zeros((48, 2, 32, 4), dtype=np.float32),
        'terminal_native_rgb': np.zeros((5, 512, 64, 3), dtype=np.float32)}
    for key, values in arrays.items():
        path = sequence/(key+'.npy'); np.save(path, values)
        if key != 'terminal_native_rgb': info[key] = str(path.relative_to(root))
        info[key+'_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    info.update(one_native_video_latent=True, generated_rgb_frames=5,
        first_frame_is_conditioning_reconstruction=True)
    (sequence/'reference_provenance.json').write_text(json.dumps(info))
    return sequence, image, info


def test_independent_verifier_reopens_original_image_without_sampler_preprocessing(tmp_path, monkeypatch):
    from scripts import verify_joint_reference as verifier
    sequence, image, expected = verifier_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(reference, 'load_reference', lambda *a: pytest.fail('Verifier must not reuse sampler preprocessing'))
    info, paths, _ = verifier.load_provenance(sequence, root=tmp_path)
    actual = verifier.independently_prepare_reference(info, paths['source_image'])
    color = np.array([40, 100, 180], dtype=np.float32)/255
    np.testing.assert_array_equal(actual, np.broadcast_to(color, (1, 512, 64, 3)))
    shape = verifier.validate_latent_geometry(info, np.load(paths['final_latent']))
    assert shape == (5, 512, 64, 3)
    assert paths['source_image'] == image


@pytest.mark.parametrize('change', ['generated_claim', 'prompt_input', 'alias_anchor', 'escape_image',
    'bad_hash', 'wrong_rows', 'bool_crop', 'wrong_frames'])
def test_reference_verifier_rejects_invalid_lineage_before_model_loading(tmp_path, monkeypatch, change):
    from scripts import verify_joint_reference as verifier
    sequence, image, info = verifier_fixture(tmp_path, monkeypatch)
    if change == 'generated_claim': info['generated_prefix_claimed'] = True
    elif change == 'prompt_input': info['prompt'] = 'must not guide this verifier'
    elif change == 'alias_anchor': info['anchor_rgb'] = str(image.relative_to(tmp_path))
    elif change == 'escape_image': info['source_image'] = '../outside.png'
    elif change == 'bad_hash': info['final_latent_sha256'] = 'not a digest'
    elif change == 'wrong_rows': info['preprocessing']['output_size_wh'][1] = 256
    elif change == 'bool_crop': info['preprocessing']['crop_box_after_exif'][0] = True
    elif change == 'wrong_frames': info['generated_rgb_frames'] = 6
    (sequence/'reference_provenance.json').write_text(json.dumps(info))
    monkeypatch.setattr(verifier, 'inspect_pinned_vae', lambda: pytest.fail('Invalid inputs reached model inspection'))
    with pytest.raises(ValueError): verifier.load_provenance(sequence, root=tmp_path)


@pytest.mark.parametrize('change', ['source_bytes', 'preprocessed_hash', 'crop_outside', 'latent_geometry'])
def test_reference_verifier_checks_actual_pixels_and_latent_geometry(tmp_path, monkeypatch, change):
    from scripts import verify_joint_reference as verifier
    sequence, image, info = verifier_fixture(tmp_path, monkeypatch)
    if change == 'source_bytes': image.write_bytes(image.read_bytes()+b'changed')
    elif change == 'preprocessed_hash': info['anchor_rgb_float32_sha256'] = '0'*64
    elif change == 'crop_outside': info['preprocessing']['crop_box_after_exif'][2] = 100
    elif change == 'latent_geometry':
        with pytest.raises(ValueError, match='geometry'):
            verifier.validate_latent_geometry(info, np.zeros((48, 3, 32, 4), dtype=np.float32))
        return
    with pytest.raises(ValueError): verifier.independently_prepare_reference(info, image)
