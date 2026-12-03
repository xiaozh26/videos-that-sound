"""Pinned native Grad-TTS speech diffusion, with no finished-audio inputs.

The speech state is an evolving natural-log mel tensor. Its text-conditioned
mean is conditioning, not a synthesized target recording. Vocoder loading is
separate so frame-only decoding never imports the text model or its checkpoint.
"""
from dataclasses import dataclass
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys

import torch

from . import ROOT

DEFAULT_MANIFEST = 'models/audio-quality/gradtts-7782c7a223dd/manifest.json'
SOURCE_REVISION = '7782c7a223dd25df47b4538698ee9756774e2924'


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _project_asset(value, allowed):
    path = Path(value)
    if path.is_absolute() or '..' in path.parts or not path.parts or path.parts[0] not in allowed:
        raise ValueError('Speech assets must be declared project-relative model/source paths')
    return ROOT/path


def read_checkpoint_manifest(manifest_path=None):
    value = manifest_path or DEFAULT_MANIFEST
    path = _project_asset(value, {'models'})
    manifest = json.loads(path.read_text())
    if manifest.get('source_revision') != SOURCE_REVISION:
        raise ValueError('Require the explicitly pinned official Grad-TTS source revision')
    source = _project_asset(manifest['source_root'], {'third_party'})
    if not source.is_dir():
        raise FileNotFoundError('Pinned Grad-TTS source is missing: '+str(source))
    return path, manifest, source


def _verified_file(manifest, name):
    item = manifest['files'][name]
    path = _project_asset(item['path'], {'models', 'third_party'})
    if (not path.is_file() or path.stat().st_size != item['bytes']
            or file_sha(path) != item['sha256']):
        raise ValueError('Speech asset does not match its recorded bytes/hash: '+name)
    return path


def checkpointinfo(manifest_path=None):
    """Hash-only decoder metadata: no speech/text model import or loading."""
    path, manifest, source = read_checkpoint_manifest(manifest_path)
    vocoder = _verified_file(manifest, 'hifigan.pt')
    config = _verified_file(manifest, 'hifigan-config.json')
    return {'manifest': str(path.relative_to(ROOT)), 'manifest_sha256': file_sha(path),
            'source_revision': SOURCE_REVISION,
            'vocoder': str(vocoder.relative_to(ROOT)), 'vocoder_sha256': file_sha(vocoder),
            'vocoder_config': str(config.relative_to(ROOT)), 'vocoder_config_sha256': file_sha(config),
            'sample_rate': 22050, 'hop_samples': 256, 'mel_bins': 80,
            'text_or_gradtts_weights_loaded': False}


def load_speech_vocoder(device='cpu', manifest_path=None):
    """Load only fixed HiFiGAN weights; accepts natural-log mel [B,80,T]."""
    _, manifest, _ = read_checkpoint_manifest(manifest_path)
    config_path = _verified_file(manifest, 'hifigan-config.json')
    checkpoint = _verified_file(manifest, 'hifigan.pt')
    from .vendor_hifigan import Generator, get_config
    cfg = get_config(config_path)
    if (cfg.num_mels, cfg.hop_size, cfg.sampling_rate) != (80, 256, 22050):
        raise ValueError('Require the native80-mel/22.05kHz Grad-TTS vocoder geometry')
    model = Generator(cfg)
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(weights['generator'], strict=True)
    model.eval().remove_weight_norm()
    return model.to(device=device, dtype=torch.float32).requires_grad_(False)


def _validate_beta(beta_min, beta_max):
    if not (math.isfinite(beta_min) and math.isfinite(beta_max) and 0 < beta_min < beta_max):
        raise ValueError('Require finite0 < beta_min < beta_max')


def coefficients(time, beta_min=.05, beta_max=20.):
    _validate_beta(beta_min, beta_max)
    t = torch.as_tensor(time)
    if not t.is_floating_point(): t = t.float()
    if not torch.isfinite(t).all() or bool(((t < 0) | (t > 1)).any()):
        raise ValueError('Grad-TTS time must lie in[0,1]')
    integral = beta_min*t + .5*(beta_max-beta_min)*t.square()
    a = torch.exp(-.5*integral)
    variance = -torch.expm1(-integral)
    return a, variance


def times_for_flow(sigmas, beta_min=.05, beta_max=20.):
    """Match the signal/noise ratio of normalized Wan flow to native speech."""
    _validate_beta(beta_min, beta_max)
    if sigmas.ndim != 1 or len(sigmas) < 2 or not torch.isfinite(sigmas).all():
        raise ValueError('Require a finite one-dimensional flow schedule')
    if bool(((sigmas < 0) | (sigmas > 1)).any()) or bool((sigmas[1:] > sigmas[:-1]).any()):
        raise ValueError('Flow sigmas must decrease within[0,1]')
    s = sigmas.double()
    alpha = (1-s).square()/((1-s).square()+s.square())
    maximum = beta_min+.5*(beta_max-beta_min)
    integral = -torch.log(alpha.clamp_min(math.exp(-maximum)))
    times = 2*integral/(beta_min+torch.sqrt(beta_min**2+2*(beta_max-beta_min)*integral))
    return times.clamp(0, 1).to(dtype=sigmas.dtype, device=sigmas.device)


def _broadcast_time(time, state):
    t = torch.as_tensor(time, dtype=state.dtype, device=state.device)
    if t.ndim == 0: t = t.expand(state.shape[0])
    if t.shape != (state.shape[0],): raise ValueError('Time must be scalar or one value per batch')
    return t[:, None, None]


def clean_from_score(state, mean, score, time, beta_min=.05, beta_max=20.):
    if state.shape != mean.shape or score.shape != state.shape or state.ndim != 3:
        raise ValueError('Speech state, mean and score must share[B,mel,time] geometry')
    a, variance = coefficients(_broadcast_time(time, state), beta_min, beta_max)
    return (state-(1-a)*mean+variance*score)/a


def score_with_clean_delta(score, delta, time, beta_min=.05, beta_max=20.):
    if score.shape != delta.shape or score.ndim != 3:
        raise ValueError('Speech score/delta geometry mismatch')
    a, variance = coefficients(_broadcast_time(time, score), beta_min, beta_max)
    if bool((variance <= 0).any()): raise ValueError('Cannot change a score at zero-noise time')
    return score+a*delta/variance


def ode_step(state, mean, score, time, step_size, mask, beta_min=.05, beta_max=20.):
    """Official deterministic reverse-ODE update with a positive backward dt."""
    t = _broadcast_time(time, state)
    coefficients(t, beta_min, beta_max)
    dt = torch.as_tensor(step_size, dtype=state.dtype, device=state.device)
    if dt.ndim or not torch.isfinite(dt) or dt < 0:
        raise ValueError('Backward speech step size must be a finite nonnegative scalar')
    if state.shape != mean.shape or state.shape != score.shape or mask.shape != (state.shape[0], 1, state.shape[-1]):
        raise ValueError('Invalid speech state/mask geometry')
    beta = beta_min+(beta_max-beta_min)*t
    return (state-.5*(mean-state-score)*beta*dt)*mask


def fit_durations(weights, valid, target_columns):
    """Official duration scaling, with a small margin before integer truncation.

The published forward uses ceil(predicted duration)*length_scale and then
truncates the total to an integer. A quarter-column margin selects exactly the
requested mask length without inventing a different token apportionment rule.
"""
    if type(target_columns) is not int or target_columns < 1:
        raise ValueError('Target speech length must be a positive integer')
    if weights.shape != valid.shape or weights.ndim != 3 or weights.shape[:2] != (1, 1):
        raise ValueError('Duration fitting supports one text with[1,1,tokens] weights')
    ids = torch.nonzero(valid[0, 0] > 0, as_tuple=False).flatten()
    if not len(ids) or target_columns < len(ids):
        raise ValueError('Speech grid is too short to allocate every text token')
    w = weights[0, 0, ids]
    if not torch.isfinite(w).all() or bool((w <= 0).any()):
        raise ValueError('Predicted duration weights must be finite and positive')
    scale = (target_columns+.25)/float(torch.ceil(w).sum())
    result = torch.ceil(weights)*valid*scale
    if int(result.sum()) != target_columns:
        raise ArithmeticError('Official scaled durations did not produce the requested speech mask')
    return result


@dataclass
class SpeechCondition:
    mean: torch.Tensor
    mask: torch.Tensor
    speaker: torch.Tensor | None
    columns: int
    metadata: dict


class GradTTSExpert:
    def __init__(self, device='cuda:0', manifest_path=None):
        self.device = torch.device(device)
        self.manifest_path, self.manifest, source = read_checkpoint_manifest(manifest_path)
        self.source = source
        checkpoint = _verified_file(self.manifest, 'grad-tts-libri-tts.pt')
        for name in ('model', 'text', 'utils', 'params'):
            old = sys.modules.get(name)
            if old is not None and getattr(old, '__file__', None) and not Path(old.__file__).resolve().is_relative_to(source.resolve()):
                raise RuntimeError('Refuse collision with an unrelated top-level module: '+name)
        dependency_path = ROOT/'third_party/gradtts-python-deps'
        if not dependency_path.is_dir():
            raise FileNotFoundError('Missing isolated Grad-TTS text-normalization dependencies')
        sys.path.insert(0, str(dependency_path))
        sys.path.insert(0, str(source))
        try:
            official = importlib.import_module('model')
            self.text_module = importlib.import_module('text')
            self.symbols = importlib.import_module('text.symbols').symbols
            self.utils = importlib.import_module('utils')
            self.model_utils = importlib.import_module('model.utils')
        finally:
            sys.path.remove(str(source))
            sys.path.remove(str(dependency_path))
        config = self.manifest['model_config']
        keys = ('n_spks', 'spk_emb_dim', 'n_enc_channels', 'filter_channels', 'filter_channels_dp',
                'n_heads', 'n_enc_layers', 'enc_kernel', 'enc_dropout', 'window_size',
                'n_feats', 'dec_dim', 'beta_min', 'beta_max', 'pe_scale')
        if config['n_spks'] != 247 or config['n_feats'] != 80 or config['pe_scale'] != 1000:
            raise ValueError('Require the official multi-speaker80-mel Grad-TTS checkpoint configuration')
        self.model = official.GradTTS(len(self.symbols)+1, **{key: config[key] for key in keys})
        self.model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
        self.model.to(self.device).eval().requires_grad_(False)
        self.dictionary = self.text_module.cmudict.CMUDict(str(source/'resources/cmu_dictionary'))
        self.beta_min, self.beta_max = config['beta_min'], config['beta_max']

    @torch.no_grad()
    def condition(self, text, speaker_id, target_columns=None, length_scale=1.):
        if not isinstance(text, str) or not text.strip(): raise ValueError('Require explicit speech text')
        if type(speaker_id) is not int or not 0 <= speaker_id < self.model.n_spks:
            raise ValueError('Invalid pretrained speaker index')
        if not math.isfinite(length_scale) or length_scale <= 0: raise ValueError('Invalid speech length scale')
        tokens = self.utils.intersperse(self.text_module.text_to_sequence(text, dictionary=self.dictionary), len(self.symbols))
        x = torch.tensor(tokens, dtype=torch.long, device=self.device)[None]
        lengths = torch.tensor([x.shape[-1]], dtype=torch.long, device=self.device)
        speaker = self.model.spk_emb(torch.tensor([speaker_id], device=self.device))
        mu_x, logw, x_mask = self.model.encoder(x, lengths, speaker)
        weights = torch.exp(logw)*x_mask
        durations = (torch.ceil(weights)*length_scale if target_columns is None
                     else fit_durations(weights, x_mask, target_columns))
        y_lengths = torch.clamp_min(torch.sum(durations, [1, 2]), 1).long()
        columns = int(y_lengths.max())
        padded = self.model_utils.fix_len_compatibility(columns)
        mask = self.model_utils.sequence_mask(y_lengths, padded).unsqueeze(1).to(x_mask.dtype)
        attention_mask = x_mask.unsqueeze(-1)*mask.unsqueeze(2)
        attention = self.model_utils.generate_path(durations.squeeze(1), attention_mask.squeeze(1)).unsqueeze(1)
        mean = torch.matmul(attention.squeeze(1).transpose(1, 2), mu_x.transpose(1, 2)).transpose(1, 2)
        return SpeechCondition(mean, mask, speaker, columns,
            {'text': text, 'speaker_id': speaker_id, 'token_count': len(tokens), 'mel_columns': columns,
             'padded_columns': padded, 'duration_mode': 'official_scaled_to_target' if target_columns is not None else 'official_predicted',
             'length_scale': ((target_columns+.25)/float((torch.ceil(weights)*x_mask).sum()) if target_columns is not None else length_scale),
             'durations': durations.cpu().tolist(), 'finished_audio_input': False})

    @torch.no_grad()
    def initial_state(self, condition, *, seed, temperature=1.5):
        if type(seed) is not int or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('Require an integer seed and positive temperature')
        generator = torch.Generator(device='cpu').manual_seed(seed)
        noise = torch.empty_like(condition.mean, device='cpu', dtype=torch.float32,
                                 memory_format=torch.preserve_format).normal_(generator=generator).to(self.device)
        return (condition.mean+noise/temperature)*condition.mask, noise

    @torch.no_grad()
    def score(self, state, time, condition):
        t = torch.as_tensor(time, dtype=state.dtype, device=self.device)
        if t.ndim == 0: t = t.expand(state.shape[0])
        coefficients(t, self.beta_min, self.beta_max)
        return self.model.decoder.estimator(state, condition.mask, condition.mean, t, condition.speaker)

    @torch.no_grad()
    def sample(self, condition, initial_state, steps=50, *, official=False):
        """Uniform-time audio-only parity path; never used as a video input."""
        if type(steps) is not int or steps < 1: raise ValueError('Require a positive speech step count')
        state = initial_state.clone()
        if official:
            return self.model.decoder.reverse_diffusion(state, condition.mask, condition.mean,
                steps, stoc=False, spk=condition.speaker)
        h = 1./steps
        for index in range(steps):
            t = torch.full((state.shape[0],), 1-(index+.5)*h, dtype=state.dtype, device=self.device)
            score = self.score(state, t, condition)
            state = ode_step(state, condition.mean, score, t, h, condition.mask, self.beta_min, self.beta_max)
        return state

    def metadata(self):
        return {'source_revision': SOURCE_REVISION, 'manifest': str(self.manifest_path.relative_to(ROOT)),
            'manifest_sha256': file_sha(self.manifest_path), 'checkpoint': self.manifest['files']['grad-tts-libri-tts.pt'],
            'source_patch_notes': self.manifest.get('source_patch_notes', []),
            'source_sha256': {str(p.relative_to(self.source)): file_sha(p) for p in sorted(self.source.rglob('*.py'))},
            'cmu_dictionary_sha256': file_sha(self.source/'resources/cmu_dictionary'),
            'native_state': 'Unbounded natural-log80-bin mel spectrogram', 'model_weights_trainable': False,
            'text_conditioning_is_finished_spectrum': False, 'new_speech_voice_is_reference_person_voice': False}
