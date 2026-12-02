"""Fixed, differentiable global time readout from actual grayscale frames.

Frame pixels are a densely sampled log-spectral canvas. Concatenate them in
frame order, apply one explicit Kaiser FIR with whole-canvas reflection, decimate
to 100 columns/second, then clamp. No row averaging, gamma, frame-local padding,
audio inputs, or spectrum insertion is part of this decoder. This changes the
original Images That Sound time mapping and discards horizontal detail.

The optional RGB proposal is ONLY for in-generation clean-state feedback. It is
bounded gradient descent through this exact readout, not an exact projection.
Final export must independently read the saved gray pixels; never export the
temporary proposal as a repaired final frame.
"""
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import hashlib
import math

import numpy as np
from scipy.signal import firwin, resample_poly
import torch
import torch.nn.functional as F


@lru_cache(maxsize=16)
def _taps(down):
    value = (np.ones(1,dtype=np.float64) if down == 1 else
             firwin(20*down+1,1./down,window=('kaiser',5.)).astype(np.float64))
    value.flags.writeable = False
    return value


@dataclass(frozen=True)
class GrayTimeLayout:
    frames: int
    width: int
    fps: float = 25.
    height: int = 256

    def __post_init__(self):
        if any(type(value) is not int or value < 1 for value in [self.frames,self.width,self.height]):
            raise ValueError('Require positive integer frame count and geometry')
        if self.height != 256:
            raise ValueError('Keep the original 256 frequency rows; no implicit frequency resize')
        if isinstance(self.fps,bool) or not isinstance(self.fps,(int,float)) or not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError('Require positive finite fps')
        count = self.duration*100
        if count.denominator != 1 or count < 1:
            raise ValueError('Video duration must contain a whole number of native 10ms hops')
        if self.source_cols < 2 or self.source_cols % int(count):
            raise ValueError('This bounded adapter requires an integer downsampling factor, up=1')

    @property
    def fps_fraction(self):
        return Fraction(str(self.fps))

    @property
    def duration(self):
        return Fraction(self.frames,1)/self.fps_fraction

    @property
    def target_cols(self):
        return int(self.duration*100)

    @property
    def source_cols(self):
        return self.frames*self.width

    @property
    def down(self):
        return self.source_cols//self.target_cols

    def metadata(self):
        taps = _taps(self.down)
        return {'method':'whole_gray_canvas_polyphase_time_adapter_v1',
            'frames':self.frames,'height':self.height,'width':self.width,'fps':float(self.fps),
            'fps_fraction':str(self.fps_fraction),'duration_fraction':str(self.duration),
            'video_seconds':float(self.duration),'source_cols':self.source_cols,'target_cols':self.target_cols,
            'source_column_seconds':float(self.duration/self.source_cols),
            'output_column_seconds':.01,'output_columns_per_frame':self.target_cols/self.frames,
            'audio_samples':self.target_cols*160,'audio_sample_rate':16000,
            'frame_order':'frame0 left-to-right, then frame1 left-to-right, through final frame',
            'frequency_rows_unchanged':True,'frequency_flip':'Only downstream original image_to_logmel',
            'row_pooling':False,'gamma':1.,'original_ITS_pixel_hop_claimed':False,
            'time_resampling':{'up':1,'down':self.down,'filter':'firwin(20*down+1,1/down,kaiser5); identity if down1',
                'filter_taps':len(taps),'padding':'reflect at the two whole-canvas boundaries; no per-frame padding',
                'sample_alignment':'Output j centered at dense input j*down; symmetric FIR group delay removed',
                'half_support_seconds':float(((len(taps)-1)//2)*self.duration/self.source_cols),
                'coefficients_sha256_float64_le':hashlib.sha256(taps.astype('<f8').tobytes()).hexdigest()},
            'clamp_policy':'Clamp filtered normalized values to [0,1], then canonical float32 before original log-mel map',
            'reference':'scipy.signal.resample_poly with explicit symmetric FIR coefficients',
            'limitations':['Lossy time-axis aggregation; not literal native-hop pixel readout.',
                'FIR and vocoder context can cross frame boundaries.',
                'Pixel-only provenance and matching duration do not guarantee perceptual quality or jaw synchronization.']}

    @classmethod
    def from_metadata(cls,value):
        layout = cls(frames=value['frames'],height=value['height'],width=value['width'],fps=value['fps'])
        if layout.metadata() != value:
            raise ValueError('Decoder metadata differs from the fixed declared transform')
        return layout


def _validate_gray(gray,layout):
    if not isinstance(layout,GrayTimeLayout) or tuple(gray.shape) != (layout.frames,256,layout.width):
        raise ValueError('Expected gray F,256,W matching GrayTimeLayout')
    if isinstance(gray,torch.Tensor):
        valid = gray.is_floating_point() and bool(torch.isfinite(gray).all()) and bool((gray>=0).all()) and bool((gray<=1).all())
    else:
        valid = np.issubdtype(gray.dtype,np.floating) and np.isfinite(gray).all() and (gray>=0).all() and (gray<=1).all()
    if not valid:
        raise ValueError('Gray pixels must be finite normalized floating values in [0,1]')


def _numpy_clamp_report(raw,clipped):
    return {'pre_clamp_min':float(raw.min()),'pre_clamp_max':float(raw.max()),
        'clipped_values':int(np.count_nonzero(raw != clipped)),
        'clipped_fraction':float(np.mean(raw != clipped)),
        'clamp_delta_rms':float(np.sqrt(np.mean((raw-clipped)**2)))}


def readout_numpy(gray,layout,*,return_diagnostics=False):
    """Normalized F,256,W gray -> canonical float32 256,T, using SciPy exactly."""
    gray = np.asarray(gray); _validate_gray(gray,layout)
    canvas = gray.astype(np.float64).transpose(1,0,2).reshape(256,layout.source_cols)
    raw = resample_poly(canvas,1,layout.down,axis=1,window=_taps(layout.down),padtype='reflect')
    if raw.shape != (256,layout.target_cols) or not np.isfinite(raw).all():
        raise ArithmeticError('Unexpected global time resampling result')
    clipped = np.clip(raw,0,1)
    output = clipped.astype(np.float32)
    return (output,_numpy_clamp_report(raw,clipped)) if return_diagnostics else output


@lru_cache(maxsize=16)
@torch.inference_mode(False)
def _reflect_indices(length,half,device):
    # Same edge-exclusive reflection as scipy upfirdn; supports half >= length.
    position = torch.arange(-half,length+half,device=device,dtype=torch.long)
    period = 2*(length-1)
    folded = position.remainder(period)
    return torch.where(folded < length,folded,period-folded)


@lru_cache(maxsize=24)
@torch.inference_mode(False)
def _torch_kernel(down,device,dtype):
    return torch.tensor(_taps(down).copy(),device=device,dtype=dtype).reshape(1,1,-1)


def _torch_filter(gray,layout):
    canvas = gray.double().permute(1,0,2).reshape(256,layout.source_cols)
    if layout.down == 1:
        return canvas
    half = 10*layout.down
    indices = _reflect_indices(layout.source_cols,half,str(canvas.device))
    extended = canvas.index_select(-1,indices).unsqueeze(1)
    kernel = _torch_kernel(layout.down,str(canvas.device),canvas.dtype)
    # For symmetric FIR, cross-correlation equals the delay-compensated SciPy
    # convolution. Stride=down samples at dense centers j*down, including j=0.
    return F.conv1d(extended,kernel,stride=layout.down).squeeze(1)


def readout_torch(gray,layout,*,return_diagnostics=False):
    """Differentiable same-device float64 readout; actual clamp derivative retained.

    Canonical vocoding uses readout_numpy's explicit final float32 conversion.
    Torch double filtering matches that reference up to arithmetic roundoff.
    """
    if not isinstance(gray,torch.Tensor):
        raise ValueError('Require a Torch gray tensor')
    _validate_gray(gray,layout)
    raw = _torch_filter(gray,layout)
    if raw.shape != (256,layout.target_cols) or not bool(torch.isfinite(raw).all()):
        raise ArithmeticError('Unexpected differentiable global resampling result')
    clipped = raw.clamp(0,1)
    if not return_diagnostics:
        return clipped
    return clipped,{'pre_clamp_min':float(raw.detach().min()),'pre_clamp_max':float(raw.detach().max()),
        'clipped_values':int(torch.count_nonzero(raw.detach()!=clipped.detach())),
        'clipped_fraction':float((raw.detach()!=clipped.detach()).double().mean()),
        'clamp_delta_rms':float((raw.detach()-clipped.detach()).square().mean().sqrt())}
