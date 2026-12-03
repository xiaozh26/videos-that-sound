"""HQ grayscale PNG export and pixel-only decoding with the frame-column readout.

Every function here is the original videosthatsound.gray_time_hq function with
the layout class, schema names and readout swapped (see _reuse.with_globals).
The experiment uses its own timeline schema, so the original decoder refuses
experiment outputs instead of decoding them with the wrong readout, and vice
versa.
"""
import hashlib
import json
from pathlib import Path

import torch

from videosthatsound import gray_time_hq as base
from videosthatsound.gray_time_hq import mux_hq_video, write_json  # noqa: F401  (re-exported)

from ._reuse import with_globals
from .frame_columns import FrameColumnLayout, readout_numpy

SCHEMA = 'ryans_experiment_hq_gray_area2_frame_columns_v1'
METHOD = 'actual_hq_gray16_area2_frame_row_mean_linear_time_original_hifigan_once_v1'
POLICY = {**json.loads(json.dumps(base.POLICY)), 'method': METHOD}
EXPERIMENT_ROOT = Path(__file__).resolve().parent


class FrameColumnHQLayout(base.HQGrayLayout):
    """Physical 512-row HQ frames whose 2x2 view uses FrameColumnLayout."""

    @property
    def effective(self):
        return FrameColumnLayout(frames=self.frames, height=256, width=self.width//2, fps=self.fps)

    def metadata(self):
        value = super().metadata()
        value['schema'] = SCHEMA
        return value


_load = with_globals(base.load_hq_spectrogram, SCHEMA=SCHEMA, POLICY=POLICY,
                     HQGrayLayout=FrameColumnHQLayout, readout_numpy=readout_numpy)


def load_hq_spectrogram(sequence):
    layout, spectrum, mel, source, audit = _load(sequence)
    audit = {**audit, 'filter_crosses_frame_boundaries': False, 'frames_concatenated': False,
             'time_readout': 'Per-frame full-width row means, linear interpolation between frame centres',
             'linear_interpolation_blends_adjacent_frames': True}
    return layout, spectrum, mel, source, audit


decode_hq_audio = torch.inference_mode()(
    with_globals(base.decode_hq_audio, load_hq_spectrogram=load_hq_spectrogram, POLICY=POLICY))
write_hq_audio = with_globals(base.write_hq_audio, METHOD=METHOD)
_export = with_globals(base.export_hq_gray_time, HQGrayLayout=FrameColumnHQLayout, SCHEMA=SCHEMA,
                       POLICY=POLICY, METHOD=METHOD, decode_hq_audio=decode_hq_audio,
                       write_hq_audio=write_hq_audio)


def export_hq_gray_time(source, out, *, drop_first=1, drop_last=0, vocoder=None, mux=True):
    """Original HQ export, then the report is corrected to describe this readout."""
    report = _export(source, out, drop_first=drop_first, drop_last=drop_last, vocoder=vocoder, mux=mux)
    out = Path(out).resolve()
    provenance = report['provenance']
    provenance['source_generation_readout'] = (f"{provenance['source_native_shape'][0]}-frame native RGB area2, "
        'gray, per-frame row means and linear time interpolation (ryans_experiment)')
    provenance['changed_readout_reasons'] = [
        'HQ gray quantization precedes decoder area2.',
        'Trimmed frames change which frames sit at the two interpolation end holds.']
    hashes = {}
    for path in sorted(EXPERIMENT_ROOT.glob('*.py')):
        data = path.read_bytes()
        (out/'source_snapshot'/f'ryans_experiment__{path.name}').write_bytes(data)
        hashes[f'ryans_experiment/{path.name}'] = hashlib.sha256(data).hexdigest()
    report['source_sha256'].update(hashes)
    report['experiment'] = 'ryans_experiment: one frame = one spectrogram moment'
    write_json(out/'hq_export.json', report)
    write_json(out/'manifest.json', report)
    return report
