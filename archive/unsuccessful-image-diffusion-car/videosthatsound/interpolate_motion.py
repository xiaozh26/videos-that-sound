"""Optional optical-flow in-between frames; these are not diffusion samples."""
import cv2
import numpy as np


def interpolate(frames, factor=4, flow_guide='arithmetic_mean'):
    if frames.ndim != 4 or frames.shape[-1] != 3 or factor < 1:
        raise ValueError('Expected RGB frames and positive integer factor')
    if factor == 1:
        return frames.copy()
    if flow_guide not in ('arithmetic_mean','encoded_luma'):
        raise ValueError('Unknown optical-flow guide')
    cv2.setNumThreads(4)
    height, width = frames.shape[1:3]
    xx, yy = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    grid = np.stack([xx, yy], -1)
    engine = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    output = []
    for a, b in zip(frames[:-1], frames[1:]):
        weights=np.asarray([.2126,.7152,.0722],dtype=np.float32)
        ag = np.rint(((a*weights).sum(-1) if flow_guide=='encoded_luma' else a.mean(-1)).clip(0, 1)*255).astype(np.uint8)
        bg = np.rint(((b*weights).sum(-1) if flow_guide=='encoded_luma' else b.mean(-1)).clip(0, 1)*255).astype(np.uint8)
        forward = engine.calc(ag, bg, None)
        backward = engine.calc(bg, ag, None)
        output.append(a)
        for j in range(1, factor):
            t = j/factor
            ma, mb = grid - t*forward, grid - (1-t)*backward
            wa = cv2.remap(a, ma[...,0], ma[...,1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            wb = cv2.remap(b, mb[...,0], mb[...,1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            output.append((1-t)*wa+t*wb)
    # The final native sample occupies one complete native frame interval.
    output.extend([frames[-1]]*factor)
    return np.stack(output).astype(np.float32)
