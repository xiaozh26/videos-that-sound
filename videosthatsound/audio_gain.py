"""Recorded constant playback gain; sound identity is not modified."""
import math
import numpy as np
from .audio_level import calibrate_audio_level
from .representation import audio_stats

def _apply_recorded_gain(raw, spec):
    peak = float(np.abs(raw).max())
    limit = spec.get('peak_limit')
    attenuation = 1.
    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, (float, int)) or not math.isfinite(limit) or not 0 < limit <= 1:
            raise ValueError('Recorded peak_limit must be finite and in(0,1]')
        attenuation = min(1., float(limit) / peak) if peak else 1.
    limited = raw if attenuation == 1. else (raw.astype(np.float64) * attenuation).astype(np.float32)
    selected, level = calibrate_audio_level(limited, spec.get('level_calibration'))
    gain = {'peak_limit_recorded': limit, 'peak_attenuation_gain': attenuation,
            'peak_attenuation_gain_db': float(20 * math.log10(attenuation)),
            'input_peak': peak, 'input_rms': audio_stats(raw)['rms'],
            'level_calibration': level,
            'combined_gain': attenuation * (level['gain'] if level else 1.),
            'output_peak': float(np.abs(selected).max()), 'output_rms': audio_stats(selected)['rms'],
            'interpretation': 'Explicit constant waveform gain only; does not repair sound identity or make vocoder reanalysis exact.'}
    return selected, gain
