"""Native Wan RGB -> existing 2x2 area/gray view -> frame-column readout.

`project_native_rgb` is the original bounded pixel correction, run unchanged
except that it calls the frame-column readout instead of the global FIR.
"""
import torch

from videosthatsound import gray_time_native_view as base
from videosthatsound.gray_time_native_view import native_gray_view, native_rgb_view  # noqa: F401  (re-exported)

from ._reuse import with_globals
from .frame_columns import readout_torch


def readout_native_rgb(rgb, layout, *, return_diagnostics=False, frame_batch=4):
    """Native FHWC RGB -> the original area/gray view -> frame-column readout."""
    return readout_torch(native_gray_view(rgb, layout, frame_batch=frame_batch), layout,
                         return_diagnostics=return_diagnostics)


project_native_rgb = torch.inference_mode(False)(torch.enable_grad()(
    with_globals(base.project_native_rgb, readout_native_rgb=readout_native_rgb)))
