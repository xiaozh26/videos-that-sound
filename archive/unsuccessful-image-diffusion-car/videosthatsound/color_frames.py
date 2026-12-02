"""Lossless canonical gray/RGB16 pixels with an explicit arithmetic-mean decoder.

OpenCV preserves16-bit RGB PNG data; Pillow would silently expose RGB8 instead.
The stored channels are generated pixels, not an independently colored overlay.
"""
from pathlib import Path
import cv2
import numpy as np


def read_canonical_pixels(path):
    raw=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    if raw is None:raise ValueError(f'Cannot read canonical PNG: {path}')
    if raw.dtype!=np.uint16 or not (raw.ndim==2 or raw.ndim==3 and raw.shape[2]==3):
        raise ValueError('Expected canonical16-bit grayscale or RGB PNG;8-bit previews are not audio sources')
    return np.ascontiguousarray(raw[:,:,::-1]) if raw.ndim==3 else raw


def canonical_mean(path):
    values=read_canonical_pixels(path).astype(np.float32)/65535.
    return values.mean(-1) if values.ndim==3 else values


def save_rgb16(path,rgb):
    values=np.asarray(rgb)
    if values.ndim!=3 or values.shape[-1]!=3 or not np.isfinite(values).all() or values.min()<0 or values.max()>1:
        raise ValueError('Expected finite HWC generated RGB in[0,1]')
    raw=np.rint(values*65535.).astype(np.uint16)
    if not cv2.imwrite(str(path),np.ascontiguousarray(raw[:,:,::-1])):raise IOError(f'Could not save RGB16 PNG: {path}')


def canonical_format(path):
    return 'rgb16' if read_canonical_pixels(path).ndim==3 else 'gray16'
