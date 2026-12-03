"""Fixed gray-pixel readout for the isolated Grad-TTS speech experiment.

The conditioning image is excluded. Retained generated frames supply an80-row
spectral canvas: area2 gray, the existing global100-Hz FIR, vertical area
reduction, and a fixed441/512 antialiased time resampler. No text, waveform,
speaker embedding or saved audio state is a decoder input.
"""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math

import numpy as np
from scipy.signal import firwin, resample_poly
import torch

from .gray_time_adapter import GrayTimeLayout, readout_numpy, readout_torch
from .gray_time_native_view import native_gray_view

SAMPLE_RATE = 22050
HOP = 256
N_MELS = 80
LOG_MIN = math.log(1e-5)
LOG_MAX = math.log(200.)
SCHEMA = 'speech_gray_pixels_gradtts_v1'


def _digest(array):
    return hashlib.sha256(np.asarray(array, dtype='<f8').tobytes()).hexdigest()


@lru_cache(maxsize=1)
def frequency_weights():
    """Exact vertical area overlap,256image rows ->80frequency positions."""
    left = np.arange(N_MELS, dtype=np.float64)*256/N_MELS
    right = np.arange(1, N_MELS+1, dtype=np.float64)*256/N_MELS
    source = np.arange(256, dtype=np.float64)
    weights = np.maximum(0, np.minimum(right[:, None], source[None]+1)
                         - np.maximum(left[:, None], source[None]))/(256/N_MELS)
    if not np.allclose(weights.sum(1), 1, rtol=0, atol=1e-14):
        raise ArithmeticError('Frequency area weights do not preserve constant brightness')
    weights.flags.writeable = False
    return weights


@lru_cache(maxsize=1)
def speech_time_taps():
    taps = firwin(20*512+1, 1/512, window=('kaiser', 5.)).astype(np.float64)
    taps.flags.writeable = False
    return taps


@lru_cache(maxsize=12)
def time_weights(columns):
    """Explicit small linear operator; its transpose is the true adjoint.

    Constructed from SciPy's independently usable polyphase implementation.
    Reflection is at the ends of the complete retained timeline, never at
    individual frames. No fitting to a generated image or audio is involved.
    """
    if type(columns) is not int or columns < 2:
        raise ValueError('Need at least two intermediate time positions')
    weights = resample_poly(np.eye(columns, dtype=np.float64), 441, 512,
        axis=0, window=speech_time_taps().copy(), padtype='reflect')
    if weights.shape != (math.ceil(columns*441/512), columns):
        raise ArithmeticError('Unexpected rational resampling matrix shape')
    weights.flags.writeable = False
    return weights


@dataclass(frozen=True)
class SpeechGrayLayout:
    frames: int
    width: int = 896
    height: int = 512
    fps: float = 25.

    def __post_init__(self):
        if type(self.frames) is not int or self.frames < 1:
            raise ValueError('Require a positive retained frame count')
        if type(self.width) is not int or self.width < 64 or self.width % 64:
            raise ValueError('Native width must be a positive multiple of64')
        if type(self.height) is not int or self.height != 512 or isinstance(self.fps, bool) or self.fps != 25:
            raise ValueError('This explicit speech readout uses512rows and25fps')
        # Retain the existing validated100-Hz spatial/time front end.
        self.base

    @property
    def base(self):
        return GrayTimeLayout(frames=self.frames, width=self.width//2, fps=25.)

    @property
    def target_cols(self):
        return math.ceil(self.base.target_cols*441/512)

    @property
    def audio_samples(self):
        return self.frames*882  #22050samples/s divided by25frames/s.

    @property
    def duration(self):
        return self.frames/25.

    @classmethod
    def from_config(cls, cfg):
        count = cfg['frames']
        if type(count) is not int or count < 5 or (count-1) % 4:
            raise ValueError('Native speech video must have4n+1frames, with frame0 excluded')
        return cls(frames=count-1, width=cfg['width'], height=cfg['height'], fps=cfg['fps'])

    def metadata(self):
        return {'schema': SCHEMA, 'frames': self.frames, 'width': self.width,
            'height': self.height, 'fps': 25., 'duration_seconds': self.duration,
            'native_conditioning_frame_included': False,
            'base_image_readout': self.base.metadata(),
            'frequency_reduction': {'input_rows': 256, 'output_rows': 80,
                'operator': 'Exact vertical pixel-area overlaps',
                'weights_sha256_float64_le': _digest(frequency_weights())},
            'speech_time_resampling': {'up': 441, 'down': 512, 'padding': 'reflect',
                'input_columns': self.base.target_cols, 'output_columns': self.target_cols,
                'filter': 'firwin(10241,1/512,kaiser5); scipy resample_poly delay compensation',
                'taps_sha256_float64_le': _digest(speech_time_taps()),
                'matrix_sha256_float64_le': _digest(time_weights(self.base.target_cols))},
            'rounding': 'Existing base clamp/float32; area and rational stages in float64; final clamp/float32',
            'log_mel': {'bins': 80, 'log_min': LOG_MIN, 'log_max': LOG_MAX,
                'frequency_flip': 'Image top becomes highest mel frequency',
                'sample_rate': SAMPLE_RATE, 'hop_samples': HOP,
                'fft_samples': 1024, 'window_samples': 1024, 'fmin': 0, 'fmax': 8000},
            'audio_samples': self.audio_samples, 'vocoder_samples_before_trim': self.target_cols*HOP,
            'tail_samples_removed': self.target_cols*HOP-self.audio_samples,
            'per_frame_normalization': False, 'waveform_resampling': False,
            'transcript_or_audio_state_needed_for_decode': False}

    @classmethod
    def from_metadata(cls, metadata):
        layout = cls(frames=metadata['frames'], width=metadata['width'],
                     height=metadata['height'], fps=metadata['fps'])
        if layout.metadata() != metadata:
            raise ValueError('Speech timeline differs from the fixed declared pixel operator')
        return layout


def gray_to_logmel(gray):
    if not isinstance(gray, torch.Tensor) or gray.ndim != 2 or gray.shape[0] != N_MELS:
        raise ValueError('Expected80-row spectral brightness tensor')
    if not bool(torch.isfinite(gray).all()) or bool((gray < 0).any()) or bool((gray > 1).any()):
        raise ValueError('Spectral brightness must be finite and normalized')
    return gray.float().flip(0)*(LOG_MAX-LOG_MIN)+LOG_MIN


def logmel_to_gray(mel, clamp=True):
    if not isinstance(mel, torch.Tensor) or mel.ndim != 2 or mel.shape[0] != N_MELS:
        raise ValueError('Expected80-bin ascending log-mel tensor')
    if not bool(torch.isfinite(mel).all()):
        raise ValueError('Nonfinite speech prediction')
    result = ((mel-LOG_MIN)/(LOG_MAX-LOG_MIN)).flip(0)
    return result.clamp(0, 1) if clamp else result


def speech_readout_numpy(gray, layout, *, return_diagnostics=False):
    """Read retained physical grayscale pixels, F,H,W in[0,1]."""
    gray = np.asarray(gray)
    if tuple(gray.shape) != (layout.frames, layout.height, layout.width):
        raise ValueError('Wrong retained grayscale geometry')
    if not np.issubdtype(gray.dtype, np.floating) or not np.isfinite(gray).all() or gray.min()<0 or gray.max()>1:
        raise ValueError('Require finite normalized physical grayscale pixels')
    area = gray.astype(np.float64).reshape(layout.frames, 256, 2, layout.width//2, 2).mean((2, 4))
    base, base_audit = readout_numpy(area, layout.base, return_diagnostics=True)
    # Use SciPy directly here. In-generation Torch uses the independently
    # constructed linear matrix, providing a separate forward parity check.
    frequency = frequency_weights() @ base.astype(np.float64)
    raw = resample_poly(frequency, 441, 512, axis=1,
        window=speech_time_taps().copy(), padtype='reflect')
    clipped = np.clip(raw, 0, 1)
    result = clipped.astype(np.float32)
    if result.shape != (80, layout.target_cols):
        raise ArithmeticError('Unexpected speech spectrum shape')
    audit = {'base_filter': base_audit, 'pre_clamp_min': float(raw.min()),
        'pre_clamp_max': float(raw.max()), 'clipped_fraction': float(np.mean(raw != clipped)),
        'clamp_delta_rms': float(np.sqrt(np.mean((raw-clipped)**2)))}
    return (result, audit) if return_diagnostics else result


@lru_cache(maxsize=24)
@torch.inference_mode(False)
def _torch_weights(columns, device):
    return (torch.tensor(frequency_weights().copy(), dtype=torch.float64, device=device),
            torch.tensor(time_weights(columns).copy(), dtype=torch.float64, device=device))


def read_speech_video(rgb, cfg, *, return_diagnostics=False):
    layout = SpeechGrayLayout.from_config(cfg)
    if not isinstance(rgb, torch.Tensor) or tuple(rgb.shape) != (layout.frames+1, layout.height, layout.width, 3):
        raise ValueError('Expected the complete native RGB video including its conditioning frame')
    gray = native_gray_view(rgb[1:], layout.base)
    base, base_audit = readout_torch(gray, layout.base, return_diagnostics=True)
    base = base.float().double()
    f, r = _torch_weights(layout.base.target_cols, str(rgb.device))
    raw = f @ base @ r.T
    clipped = raw.clamp(0, 1)
    result = clipped.float()
    audit = {'base_filter': base_audit, 'excluded_conditioning_frames': 1,
        'retained_frames': layout.frames, 'pre_clamp_min': float(raw.detach().min()),
        'pre_clamp_max': float(raw.detach().max()),
        'clipped_fraction': float((raw.detach()!=clipped.detach()).double().mean()),
        'clamp_delta_rms': float((raw.detach()-clipped.detach()).square().mean().sqrt())}
    return (result, audit) if return_diagnostics else result


@torch.inference_mode(False)
@torch.enable_grad()
def project_speech_native_rgb(rgb, target, cfg, *, steps=12, max_rms=.25,
                             attempts=6, regularization=.002, frame_batch=4):
    """Bounded true-gradient native RGB proposal used only inside denoising."""
    layout = SpeechGrayLayout.from_config(cfg)
    if type(steps) is not int or not 1 <= steps <= 24 or type(attempts) is not int or not 1 <= attempts <= 10:
        raise ValueError('Require bounded optimization counts')
    if isinstance(max_rms, bool) or not math.isfinite(max_rms) or not 0 < max_rms <= 1:
        raise ValueError('Invalid native pixel RMS bound')
    if not math.isfinite(regularization) or regularization < 0 or frame_batch != 4:
        raise ValueError('Require nonnegative regularization and the fixed frame batch4')
    desired = torch.as_tensor(target, device=rgb.device).detach().float().clone()
    if tuple(desired.shape) != (80, layout.target_cols) or not bool(torch.isfinite(desired).all()) or bool((desired<0).any()) or bool((desired>1).any()):
        raise ValueError('Target must have the declared normalized80,Tshape')
    base = rgb.detach().float().clone(); current = base.clone()
    def rms2(x): return x.square().mean(dtype=torch.float64)
    def evaluate(x):
        data = (read_speech_video(x, cfg).double()-desired.double()).square().mean()
        return data+regularization*rms2(x-base), data
    with torch.no_grad(): _, initial = evaluate(base)
    history = []
    for iteration in range(steps):
        variable = current.detach().requires_grad_(True)
        objective, data = evaluate(variable)
        gradient, = torch.autograd.grad(objective, variable)
        gradient[0].zero_(); scale = float(rms2(gradient).sqrt())
        if not math.isfinite(scale): raise FloatingPointError('Nonfinite speech pixel gradient')
        if scale < 1e-18: break
        gradient.div_(scale); accepted = False; trials = []
        with torch.no_grad():
            for attempt in range(attempts):
                amount = max_rms/(2**attempt)
                candidate = (current-amount*gradient).clamp_(0, 1)
                delta = candidate-base; distance = float(rms2(delta).sqrt())
                if distance > max_rms: candidate = base+delta*(max_rms/distance)
                del delta
                candidate[0].copy_(base[0])
                loss, spectral = evaluate(candidate)
                trials.append({'step_rms_budget': amount, 'objective': float(loss), 'spectral_mse': float(spectral)})
                if loss < objective.detach() and spectral < data.detach():
                    current = candidate; accepted = True; break
        history.append({'iteration': iteration, 'gradient_rms': scale, 'accepted': accepted, 'trials': trials})
        del gradient, variable, objective, data
        if not accepted: break
    result = current.detach()
    with torch.no_grad():
        final_view, audit = read_speech_video(result, cfg, return_diagnostics=True)
        final = (final_view.double()-desired.double()).square().mean()
        displacement = float(rms2(result-base).sqrt())
    if displacement > max_rms+2e-7 or final > initial+1e-10 or not torch.equal(result[0], base[0]):
        raise ArithmeticError('Speech proposal violated descent, trust region or conditioning-frame invariance')
    return result, {'method': 'in_loop_native_rgb_retained_only_speech_gray_gradient',
        'history': history, 'steps_accepted': sum(x['accepted'] for x in history),
        'initial_spectral_rms': float(initial.sqrt()), 'final_spectral_rms': float(final.sqrt()),
        'pixel_delta_rms': displacement, 'pixel_delta_rms_bound': max_rms,
        'conditioning_frame_unchanged': True, 'conditioning_frame_excluded_from_readout': True,
        'retained_readout_matches_export_boundary': True, 'true_readout_gradient': True,
        'frame0_variable': False, 'terminal_projection': False,
        'external_audio_or_spectrum_input': False, 'filter_audit': audit}
