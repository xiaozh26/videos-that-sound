"""Time alignment and normalized overlap reconstruction for visual spectrograms."""
from dataclasses import asdict, dataclass
from fractions import Fraction

import numpy as np
import torch

from .representation import HOP, SAMPLE_RATE


@dataclass(frozen=True)
class Timeline:
    frames: int
    width: int = 992
    stride: int = 16
    playback_column: int | None = None

    def __post_init__(self):
        if self.frames < 2 or not 0 < self.stride < self.width // 2:
            raise ValueError("Need >=2 frames and stride smaller than half a window")
        if self.playback_column is not None and (not isinstance(self.playback_column,int) or not 0<=self.playback_column<=self.width-self.stride):
            raise ValueError("Readhead column must leave room for the last playback stride")

    @property
    def fps(self):
        return Fraction(SAMPLE_RATE, HOP * self.stride)

    @property
    def union_columns(self):
        return self.width + (self.frames - 1) * self.stride

    @property
    def playback_start(self):
        return (self.width // 2 if self.playback_column is None else self.playback_column) * HOP

    @property
    def playback_samples(self):
        return self.frames * self.stride * HOP

    def crop(self, audio):
        end = self.playback_start + self.playback_samples
        if len(audio) < end:
            raise ValueError("Reconstructed waveform does not cover playback interval")
        return audio[self.playback_start:end]

    def metadata(self):
        return {**asdict(self), "fps_numerator": self.fps.numerator,
                "fps_denominator": self.fps.denominator, "fps": float(self.fps),
                "sample_rate": SAMPLE_RATE, "hop_samples": HOP,
                "window_seconds": self.width * HOP / SAMPLE_RATE,
                "union_columns": self.union_columns,
                "playback_start_sample": self.playback_start,
                "playback_samples": self.playback_samples,
                "duration_seconds": self.playback_samples / SAMPLE_RATE,
                "frame_window_start_columns": [i * self.stride for i in range(self.frames)],
                "alignment": "frame k displays audio context starting at k*stride; playback begins at the recorded fixed column (center by default)"}


def synthesis_weights(width, *, device="cpu", dtype=torch.float32):
    # Positive floor avoids undefined normalization at the outer edges. A smooth
    # Hann taper gives higher confidence to the center of each acoustic context.
    return torch.hann_window(width, periodic=False, device=device, dtype=dtype).clamp_min(1e-3)


def consensus(windows, stride):
    """Weighted least-squares log-mel consensus on the common absolute timeline."""
    if windows.ndim != 3 or windows.shape[0] < 2 or not 0 < stride < windows.shape[-1]:
        raise ValueError("Expected [frames, frequencies, time] with overlapping windows")
    n, height, width = windows.shape
    total = width + (n - 1) * stride
    weights = synthesis_weights(width, device=windows.device, dtype=windows.dtype)
    result = windows.new_zeros(height, total)
    coverage = windows.new_zeros(total)
    for k in range(n):
        start = k * stride
        result[:, start:start + width] += windows[k] * weights
        coverage[start:start + width] += weights
    if (coverage <= 0).any():
        raise ValueError("Uncovered audio timeline")
    return result / coverage, coverage


def waveform_overlap_add(waves, timeline):
    if waves.shape != (timeline.frames, timeline.width * HOP):
        raise ValueError("Unexpected window waveform dimensions")
    weights = np.maximum(np.hanning(waves.shape[1]), 1e-3)
    result = np.zeros(timeline.union_columns * HOP, dtype=np.float64)
    coverage = np.zeros_like(result)
    for k, wave in enumerate(waves):
        start = k * timeline.stride * HOP
        result[start:start + len(wave)] += wave * weights
        coverage[start:start + len(wave)] += weights
    return (result / coverage).astype(np.float32)


def hard_splice(waves, timeline):
    """Fair baseline: one stride from each window's center, with no time stretching."""
    if waves.shape != (timeline.frames, timeline.width * HOP):
        raise ValueError("Unexpected window waveform dimensions")
    center = timeline.playback_start
    length = timeline.stride * HOP
    return waves[:, center:center + length].reshape(-1).copy()


def local_waveform_overlap_add(waves,timeline,crossfade_seconds=1.28,peak_limit=.95):
    """Short equal-power crossfades around each native frame's playback center."""
    if waves.shape!=(timeline.frames,timeline.width*HOP):raise ValueError('Unexpected waveform windows')
    size=round(crossfade_seconds*SAMPLE_RATE);size+=size%2
    center=timeline.playback_start
    if size//2<=timeline.stride*HOP or center-size//2<0 or center+size//2>waves.shape[1]:
        raise ValueError('Crossfade must cover the final stride and fit inside each context')
    weights=np.zeros(waves.shape[1]);weights[center-size//2:center+size//2]=np.hanning(size)
    total=np.zeros(timeline.union_columns*HOP);squares=np.zeros_like(total)
    for k,wave in enumerate(waves):
        start=k*timeline.stride*HOP
        total[start:start+len(wave)]+=wave*weights
        squares[start:start+len(wave)]+=weights**2
    total=timeline.crop(total);squares=timeline.crop(squares)
    if squares.min()<=0:raise ValueError('Uncovered playback samples')
    audio=total/np.sqrt(squares)
    gain=min(1.,peak_limit/max(float(np.abs(audio).max()),1e-8))
    return (audio*gain).astype(np.float32),{'crossfade_seconds':crossfade_seconds,
        'minimum_playback_weight_squared_sum':float(squares.min()),'peak_limit_gain':gain,
        'normalization':'equal power for overlapping waveform windows'}


def temporal_metrics(images, mels, stride):
    """Report motion AND agreement: low difference alone may mean a frozen clip."""
    delta = (images[1:] - images[:-1]).abs()
    shifted = (images[1:, :, :-stride] - images[:-1, :, stride:]).abs()
    acoustic = (mels[1:, :, :-stride] - mels[:-1, :, stride:]).abs()
    return {"adjacent_pixel_mae": float(delta.mean()),
            "shift_aligned_pixel_mae": float(shifted.mean()),
            "adjacent_logmel_overlap_mae": float(acoustic.mean()),
            "first_last_pixel_mae": float((images[-1] - images[0]).abs().mean()),
            "per_transition_pixel_mae": delta.mean((1, 2)).tolist(),
            "per_transition_logmel_overlap_mae": acoustic.mean((1, 2)).tolist(),
            "interpretation": "Difference metrics measure variation, not perceptual motion quality; compare frozen and scrolling controls."}
