"""Explicit native-resolution RGB -> area-down2 -> canonical gray PNG export.

Spatial averaging is a fixed, lossy image view, used inside generation as well
as at export. It never inserts a target spectrum. The soundtrack decoder still
requires only canonical PNGs and the existing fixed gray-time timeline; native
RGB and native_view.json are optional provenance evidence, not audio inputs.
"""
import hashlib
import json

import numpy as np
import torch

from . import gray_time_export as canonical_export
from .gray_time_adapter import GrayTimeLayout


NATIVE_VIEW_SCHEMA = 'native_rgb_area2_gray16_v1'


def _array_sha(values):
    return hashlib.sha256(memoryview(np.ascontiguousarray(values))).hexdigest()


def native_area2_rgb_numpy(native_rgb, layout):
    """Independent NumPy reference: 2x2 nonoverlapping RGB means, float64."""
    if not isinstance(layout, GrayTimeLayout):
        raise TypeError('Require the declared canonical GrayTimeLayout')
    values = (native_rgb.detach().cpu().numpy() if isinstance(native_rgb, torch.Tensor)
              else np.asarray(native_rgb))
    expected = (layout.frames, 2*layout.height, 2*layout.width, 3)
    if values.shape != expected or not np.issubdtype(values.dtype, np.floating):
        raise ValueError('Native RGB must be floating FHWC at exactly twice canonical height and width')
    if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
        raise ValueError('Native RGB must be finite in [0,1]; no implicit clipping')
    # Framewise evaluation limits peak CPU memory for the full 125-frame movie.
    canonical = np.empty((layout.frames, layout.height, layout.width, 3), dtype=np.float64)
    for index, frame in enumerate(values):
        groups = frame.astype(np.float64).reshape(layout.height, 2, layout.width, 2, 3)
        canonical[index] = groups.mean(axis=(1, 3), dtype=np.float64)
    return canonical


def native_view_metadata(native_rgb, layout, canonical_rgb=None):
    values = (native_rgb.detach().cpu().numpy() if isinstance(native_rgb, torch.Tensor)
              else np.asarray(native_rgb))
    if canonical_rgb is None:
        canonical_rgb = native_area2_rgb_numpy(values, layout)
    return {
        'schema': NATIVE_VIEW_SCHEMA,
        'downsample_factor': 2,
        'native_shape': list(values.shape),
        'canonical_rgb_shape': list(canonical_rgb.shape),
        'native_array_dtype': str(values.dtype),
        'native_array_c_order_bytes_sha256': _array_sha(values),
        'canonical_rgb_float64_le_sha256': _array_sha(canonical_rgb.astype('<f8', copy=False)),
        'operation': 'float64 2x2 nonoverlapping RGB arithmetic area mean, then arithmetic RGB mean, then ordinary round(gray*65535)',
        'mean_order': 'Spatial 2x2 mean separately for each RGB channel; then channel mean',
        'pixel_alignment': 'Canonical (y,x) uses native rows 2y,2y+1 and columns 2x,2x+1',
        'boundary_policy': 'All native pixels used exactly once; no crop, padding, or overlapping spatial blocks',
        'spatial_coefficients': [.25, .25, .25, .25],
        'gamma': 1.,
        'lossy_spatial_downsampling': True,
        'temporal_interpolation': False,
        'external_spectrum_or_audio_used': False,
        'final_spectrum_projection': False,
        'authoritative_soundtrack_source': 'Only saved canonical grayscale RGB16 PNGs, not native RGB or this declaration',
    }


def verify_native_view(native_rgb, layout, declaration):
    """Reject undeclared transforms, changed shapes, hashes, or parameters."""
    canonical = native_area2_rgb_numpy(native_rgb, layout)
    expected = native_view_metadata(native_rgb, layout, canonical)
    if declaration != expected:
        raise ValueError('Native view declaration differs from the fixed area2 operation or actual native pixels')
    return canonical


def export_gray_time_native(out, final_rgb, adapter, prompt=None, *, native_downsample=2,
                            vocoder=None, mux=True):
    """Export explicit down2 native view using the unchanged canonical exporter."""
    if type(native_downsample) is not int or native_downsample != 2:
        raise ValueError('This wrapper permits only the explicitly declared spatial factor 2')
    out = canonical_export._inside(out)
    canonical_export._require_new(out, ('native_view.json', 'native_gray_time_export.json',
                                        'frames', 'display', 'timeline.json', 'gray_time_export.json'))
    rgb = native_area2_rgb_numpy(final_rgb, adapter)
    declaration = native_view_metadata(final_rgb, adapter, rgb)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'native_view.json').write_text(json.dumps(declaration, indent=2, allow_nan=False) + '\n')
    report = canonical_export.export_gray_time(out, rgb, adapter, prompt, vocoder=vocoder, mux=mux)
    # Clarify the intermediate RGB role in the ordinary export's own records.
    # This edits only JSON produced by this call, never PNG pixels or the decoder.
    frame_report = report['frame_export']
    frame_report['grayscale_conversion'] = declaration['operation']
    frame_report['source_rgb_role'] = 'Fixed 2x2 area view of the retained full native RGB decode'
    frame_report['native_view'] = declaration
    report['native_view'] = declaration
    report['native_rgb_is_direct_canonical_shape'] = False
    report['canonical_rgb_view_is_lossy'] = True
    for name, value in (('gray_frame_export.json', frame_report),
                        ('gray_time_export.json', report), ('native_gray_time_export.json', report)):
        (out / name).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    return report
