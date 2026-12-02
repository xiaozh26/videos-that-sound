"""Explicit, invertible pixel/log-mel contract matching the reference converter.

Images: channels-first RGB or 2D grayscale, high frequencies at the top, [0,1].
Log-mels: 256 bins in ascending frequency, natural-log magnitude (not dB).
Audio: floating-point mono samples at 16 kHz. No implicit peak normalization.
"""
from functools import lru_cache
import math

import numpy as np
import torch
import torch.nn.functional as F

SAMPLE_RATE = 16000
HOP = 160
N_FFT = 2048
WIN_LENGTH = 1024
N_MELS = 256
LOG_MIN = math.log(1e-5)
LOG_MAX = math.log(200.0)


def image_to_logmel(image: torch.Tensor) -> torch.Tensor:
    if image.ndim == 3:
        if image.shape[0] not in (1, 3):
            raise ValueError("Expected CHW image with 1 or 3 channels")
        image = image.mean(dim=0)
    if image.ndim != 2 or image.shape[0] != N_MELS:
        raise ValueError("Expected 256-row image")
    if not torch.isfinite(image).all() or image.min() < 0 or image.max() > 1:
        raise ValueError("Image must be finite and in [0, 1]")
    return image.flip(0) * (LOG_MAX - LOG_MIN) + LOG_MIN


def logmel_to_image(logmel: torch.Tensor, clamp: bool = False) -> torch.Tensor:
    if logmel.ndim != 2 or logmel.shape[0] != N_MELS:
        raise ValueError("Expected [256, time] log-mel tensor")
    result = ((logmel - LOG_MIN) / (LOG_MAX - LOG_MIN)).flip(0)
    return result.clamp(0, 1) if clamp else result


@lru_cache(maxsize=1)
def mel_basis():
    import librosa
    return torch.from_numpy(librosa.filters.mel(
        sr=SAMPLE_RATE, n_fft=N_FFT, n_mels=N_MELS, fmin=0, fmax=8000,
    ))


def waveform_to_logmel(waveform: torch.Tensor) -> torch.Tensor:
    """Reference STFT padding/window convention, without hidden amplitude changes."""
    if waveform.ndim != 1 or waveform.numel() <= (N_FFT - HOP) // 2:
        raise ValueError("Expected a mono waveform longer than the reflection padding")
    waveform = waveform.float()
    pad = (N_FFT - HOP) // 2
    padded = F.pad(waveform[None, None], (pad, pad), mode="reflect").flatten()
    spec = torch.stft(
        padded, N_FFT, hop_length=HOP, win_length=WIN_LENGTH,
        window=torch.hann_window(WIN_LENGTH, device=waveform.device),
        center=False, normalized=False, onesided=True, return_complex=True,
    )
    magnitude = (spec.real.square() + spec.imag.square() + 1e-9).sqrt()
    return (mel_basis().to(waveform.device) @ magnitude).clamp_min(1e-5).log()


def audio_stats(waveform: np.ndarray) -> dict:
    y = np.asarray(waveform, dtype=np.float64)
    if y.ndim != 1 or not len(y) or not np.isfinite(y).all():
        raise ValueError("Waveform must be nonempty, finite and mono")
    return {
        "samples": len(y), "sample_rate": SAMPLE_RATE, "duration_seconds": len(y) / SAMPLE_RATE,
        "peak": float(np.abs(y).max()), "rms": float(np.sqrt(np.mean(y * y))),
        "dc_offset": float(y.mean()), "clipping_fraction": float(np.mean(np.abs(y) >= 0.999)),
    }
