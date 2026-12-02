"""Optional reproducible playback gain for audio decoded from generated pixels.

This applies one scalar to the complete waveform. It cannot repair sound identity,
noise, dynamics, missing events, or quiet portions within a loud clip.
"""
import math

import numpy as np


def calibrate_audio_level(waveform, specification=None):
    """Boost a quiet mono waveform, bounded by gain and available peak headroom.

    None preserves the original object and behavior exactly. The peak limit bounds
    added amplification; this boost-only operation never attenuates existing peaks.
    No reference waveform, random signal, compressor or sample clipping is used.
    """
    if specification is None:
        return waveform, None
    if not isinstance(specification, dict):
        raise ValueError("level_calibration must be an object")
    unknown = set(specification) - {"target_rms", "max_gain", "peak_limit"}
    if unknown:
        raise ValueError("Unknown level calibration fields: " + ", ".join(sorted(unknown)))
    settings = {"target_rms": .08, "max_gain": 100., "peak_limit": .95}
    settings.update(specification)
    for key, value in settings.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(key + " must be finite and numeric")
    if not 0 < settings["target_rms"] <= 1:
        raise ValueError("target_rms must be in (0,1]")
    if settings["max_gain"] < 1:
        raise ValueError("max_gain must be at least one")
    if not 0 < settings["peak_limit"] <= 1:
        raise ValueError("peak_limit must be in (0,1]")
    source = np.asarray(waveform)
    if source.ndim != 1 or not len(source) or not np.issubdtype(source.dtype, np.floating):
        raise ValueError("Level calibration requires nonempty floating-point mono audio")
    if not np.isfinite(source).all():
        raise ValueError("Level calibration requires finite audio")
    values = source.astype(np.float64)
    peak = float(np.abs(values).max())
    # Scaling before squaring avoids overflow and underflow in diagnostic RMS.
    rms = float(peak * np.sqrt(np.mean((values / peak) ** 2))) if peak else 0.
    gain = 1.
    if rms == 0:
        reason = "silence_unchanged"
    elif rms >= settings["target_rms"]:
        reason = "already_at_or_above_target"
    elif peak >= settings["peak_limit"]:
        reason = "no_peak_headroom"
    else:
        bounds = {"target_rms": settings["target_rms"] / rms,
                  "max_gain": settings["max_gain"],
                  "peak_limit": settings["peak_limit"] / peak}
        reason = min(bounds, key=bounds.get)
        gain = max(1., min(bounds.values()))
    result = source if gain == 1. else (values * gain).astype(source.dtype)
    actual = result.astype(np.float64)
    output_peak = float(np.abs(actual).max())
    output_rms = float(output_peak * np.sqrt(np.mean((actual / output_peak) ** 2))) if output_peak else 0.
    details = {"method": "deterministic_global_gain_boost_only", **settings,
               "gain": float(gain), "gain_db": float(20 * math.log10(gain)),
               "input_rms": rms, "output_rms": output_rms,
               "input_peak": peak, "output_peak": output_peak,
               "limiting_condition": reason,
               "source": "only the waveform decoded from the saved frame pixels",
               "interpretation": "Playback level only; does not improve or approve sound identity."}
    return result, details
