"""One frame = one moment of audio.

Each 256-row grayscale frame is reduced to one spectrogram column by averaging
every row across the full frame width. Frame k is placed at its centre time,
(k + 0.5) / fps. The 25 frame columns per second are then linearly interpolated
to the vocoder's 100 columns per second, sampled at column centres
(j + 0.5) * 0.01 s. Times before the first frame centre or after the last one
hold that frame's value.

Compared with the original GrayTimeLayout, there is no frame concatenation and
no FIR filter: any row pattern that averages to zero across the frame is
silent, wherever it is. Linear interpolation keeps every output inside the
range of its two neighbouring frame values, so no clamping is ever needed.
"""
from fractions import Fraction
from functools import lru_cache
import hashlib
import math

import numpy as np
import torch

from videosthatsound.gray_time_adapter import GrayTimeLayout, _numpy_clamp_report, _validate_gray


METHOD = 'frame_row_mean_linear_time_interpolation_v1'


class FrameColumnLayout(GrayTimeLayout):
    """Same fields as GrayTimeLayout (frames, width, fps, height=256).

    Subclassing keeps the existing helpers that check
    `isinstance(layout, GrayTimeLayout)` working (area/gray view, PNG export).
    The FIR-specific properties (`down`, filter taps) are not used here.
    """

    def __post_init__(self):
        # The original checks, minus the integer FIR downsampling ratio.
        if any(type(value) is not int or value < 1 for value in [self.frames, self.width, self.height]):
            raise ValueError('Require positive integer frame count and geometry')
        if self.height != 256:
            raise ValueError('Keep the original 256 frequency rows; no implicit frequency resize')
        if isinstance(self.fps, bool) or not isinstance(self.fps, (int, float)) or not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError('Require positive finite fps')
        count = self.duration*100
        if count.denominator != 1 or count < 1:
            raise ValueError('Video duration must contain a whole number of native 10ms hops')

    @property
    def weights(self):
        return interpolation_weights(self.frames, self.target_cols, str(self.fps_fraction))

    def metadata(self):
        return {'method': METHOD,
            'frames': self.frames, 'height': self.height, 'width': self.width, 'fps': float(self.fps),
            'fps_fraction': str(self.fps_fraction), 'duration_fraction': str(self.duration),
            'video_seconds': float(self.duration), 'target_cols': self.target_cols,
            'output_column_seconds': .01, 'output_columns_per_frame': self.target_cols/self.frames,
            'audio_samples': self.target_cols*160, 'audio_sample_rate': 16000,
            'frequency_rows_unchanged': True, 'frequency_flip': 'Only downstream original image_to_logmel',
            'spatial_readout': 'Arithmetic mean of each 256-row frame across its full width -> one column per frame',
            'time_readout': {'frame_time': '(k + 0.5) / fps', 'column_time': '(j + 0.5) * 0.01 s',
                'interpolation': 'linear between the two nearest frame centres; hold first/last frame at the ends',
                'weights_sha256_float64_le': hashlib.sha256(self.weights.astype('<f8').tobytes()).hexdigest()},
            'frames_concatenated': False, 'fir_filter': False,
            'clamp_policy': 'Not needed: convex combinations of [0,1] values; canonical float32 before log-mel map',
            'limitations': ['Time resolution is one frame (40 ms at 25 fps); onsets are linearly smeared.',
                'Frame-to-frame brightness flicker becomes spectral flutter; nothing smooths it.',
                'Row means fix the spectrum; within-row detail is free only if it averages out.']}


@lru_cache(maxsize=32)
def interpolation_weights(frames, target_cols, fps_fraction):
    """Exact [frames, target_cols] float64 matrix; every column sums to 1."""
    fps = Fraction(fps_fraction)
    weights = np.zeros((frames, target_cols), dtype=np.float64)
    for column in range(target_cols):
        # Frame-index position of this column centre, computed exactly.
        position = Fraction(2*column+1, 200)*fps - Fraction(1, 2)
        position = min(max(position, Fraction(0)), Fraction(frames-1))
        low = math.floor(position)
        fraction = position-low
        high = min(low+1, frames-1)
        weights[low, column] += float(1-fraction)
        weights[high, column] += float(fraction)
    weights.flags.writeable = False
    return weights


def _check_layout(layout):
    if not isinstance(layout, FrameColumnLayout):
        raise ValueError('Require a FrameColumnLayout')


def frame_row_means_numpy(gray, layout):
    """Normalized F,256,W gray -> F,256 per-frame row means, float64."""
    _check_layout(layout)
    gray = np.asarray(gray); _validate_gray(gray, layout)
    return gray.astype(np.float64).mean(axis=2)


def readout_numpy(gray, layout, *, return_diagnostics=False):
    """Same contract as gray_time_adapter.readout_numpy: 256,T canonical float32."""
    columns = frame_row_means_numpy(gray, layout).T @ layout.weights
    if columns.shape != (256, layout.target_cols) or not np.isfinite(columns).all():
        raise ArithmeticError('Unexpected frame-column readout result')
    clipped = np.clip(columns, 0, 1)
    output = clipped.astype(np.float32)
    return (output, _numpy_clamp_report(columns, clipped)) if return_diagnostics else output


def readout_torch(gray, layout, *, return_diagnostics=False):
    """Differentiable float64 version of readout_numpy, for in-generation feedback."""
    _check_layout(layout)
    if not isinstance(gray, torch.Tensor):
        raise ValueError('Require a Torch gray tensor')
    _validate_gray(gray, layout)
    weights = torch.from_numpy(layout.weights.copy()).to(device=gray.device)
    raw = gray.double().mean(-1).T @ weights
    if raw.shape != (256, layout.target_cols) or not bool(torch.isfinite(raw).all()):
        raise ArithmeticError('Unexpected differentiable frame-column readout result')
    clipped = raw.clamp(0, 1)
    if not return_diagnostics:
        return clipped
    return clipped, {'pre_clamp_min': float(raw.detach().min()), 'pre_clamp_max': float(raw.detach().max()),
        'clipped_values': int(torch.count_nonzero(raw.detach() != clipped.detach())),
        'clipped_fraction': float((raw.detach() != clipped.detach()).double().mean()),
        'clamp_delta_rms': float((raw.detach()-clipped.detach()).square().mean().sqrt())}
