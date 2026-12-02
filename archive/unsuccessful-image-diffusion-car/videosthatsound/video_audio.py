"""Reconstruct one soundtrack from the actual saved frame pixels."""
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .overlap import Timeline, consensus, hard_splice, waveform_overlap_add,local_waveform_overlap_add
from .recover_audio import load_spectrogram_png
from .representation import HOP, SAMPLE_RATE, audio_stats, waveform_to_logmel
from .audio_level import calibrate_audio_level


def load_frames(sequence):
    spec = json.loads((sequence / "timeline.json").read_text())
    timeline = Timeline(spec["frames"], spec["width"], spec["stride"],spec.get('playback_column'))
    paths = sorted((sequence / "frames").glob("*.png"))
    if len(paths) != timeline.frames:
        raise ValueError("Frame count differs from timeline")
    expected=spec.get('canonical_pixel_format')
    if expected is not None:
        from .color_frames import canonical_format
        if any(canonical_format(p)!=expected for p in paths):raise ValueError('Canonical pixel format differs from timeline')
    windows = torch.stack([load_spectrogram_png(p) for p in paths])
    if windows.shape != (timeline.frames, 256, timeline.width):
        raise ValueError("Frame dimensions differ from timeline")
    return timeline, windows


@torch.inference_mode()
def decode_consensus(windows, timeline, vocoder, device):
    mel, coverage = consensus(windows, timeline.stride)
    waveform = vocoder(mel[None].to(device)).flatten().float().cpu().numpy()
    if len(waveform) != timeline.union_columns * HOP:
        raise ValueError("Unexpected vocoder output duration")
    return mel, waveform, coverage


@torch.inference_mode()
def decode_selected_audio(sequence,vocoder,device):
    selected_spec=json.loads((sequence/'timeline.json').read_text()).get('audio_reconstruction',{})
    if selected_spec.get('method')=='shared_spectrogram_single_vocoder':
        from .shared_audio import decode_shared_audio
        return decode_shared_audio(sequence,vocoder,device)
    timeline,windows=load_frames(sequence)
    metadata=json.loads((sequence/'timeline.json').read_text())
    spec=metadata.get('audio_reconstruction',{'method':'spectral_consensus'})
    if spec['method']=='spectral_consensus':
        _,full,_=decode_consensus(windows,timeline,vocoder,device)
        audio=timeline.crop(full)
        return calibrate_audio_level(audio,spec.get('level_calibration'))[0]
    if spec['method']!='local_waveform_overlap_add':raise ValueError('Unknown audio reconstruction')
    factor=spec['frame_subsample']
    native=windows[::factor]
    timing=Timeline(len(native),timeline.width,timeline.stride*factor,timeline.playback_column)
    if timing.playback_samples!=timeline.playback_samples:raise ValueError('Native duration differs')
    waves=np.stack([vocoder(w[None].to(device)).flatten().float().cpu().numpy() for w in native])
    audio,_=local_waveform_overlap_add(waves,timing,spec['crossfade_seconds'],spec.get('peak_limit',.95))
    return calibrate_audio_level(audio,spec.get('level_calibration'))[0]


def boundary_stats(waveform, timeline):
    positions = np.arange(1, timeline.frames) * timeline.stride * HOP
    jumps = np.abs(waveform[positions] - waveform[positions - 1])
    return {"mean_boundary_jump": float(jumps.mean()), "max_boundary_jump": float(jumps.max()),
            "boundary_jump_over_rms": float(jumps.mean() / max(audio_stats(waveform)["rms"], 1e-8)),
            "note": "Sample jumps are diagnostics, not a perceptual click detector."}


@torch.inference_mode()
def save_audio(sequence, vocoder, device, alternatives=True):
    selected_spec=json.loads((sequence/'timeline.json').read_text()).get('audio_reconstruction',{})
    if selected_spec.get('method')=='shared_spectrogram_single_vocoder':
        from .shared_audio import save_shared_audio
        return save_shared_audio(sequence,vocoder,device)
    timeline, windows = load_frames(sequence)
    spec=json.loads((sequence/'timeline.json').read_text()).get('audio_reconstruction',{'method':'spectral_consensus'})
    if spec['method'] not in {'spectral_consensus','local_waveform_overlap_add'}:
        raise ValueError('Unknown audio reconstruction')
    mel, full, coverage = decode_consensus(windows, timeline, vocoder, device)
    audio = timeline.crop(full)
    primary,level_details=(calibrate_audio_level(audio,spec.get('level_calibration'))
                           if spec['method']=='spectral_consensus' else (audio,None))
    sf.write(sequence / "audio_float.wav", primary, SAMPLE_RATE, subtype="FLOAT")
    sf.write(sequence / "audio.wav", primary, SAMPLE_RATE, subtype="PCM_16")
    sf.write(sequence / "context_consensus.wav", full, SAMPLE_RATE, subtype="FLOAT")
    np.save(sequence / "consensus_logmel.npy", mel.numpy())
    analyzed = waveform_to_logmel(torch.from_numpy(full))
    np.save(sequence / "audio_reanalysis.npy", analyzed.numpy())
    frame_errors = []
    for k, target in enumerate(windows):
        measured = analyzed[:, k * timeline.stride:k * timeline.stride + timeline.width]
        frame_errors.append(float((target[:, 8:-8] - measured[:, 8:-8]).abs().mean()))
    metrics = {"consensus": {**audio_stats(audio), **boundary_stats(audio, timeline)},
               "consensus_reanalysis_logmel_mae": float((mel[:, 8:-8] - analyzed[:, 8:-8]).abs().mean()),
               "frame_to_final_audio_logmel_mae": float(np.mean(frame_errors)),
               "per_frame_audio_logmel_mae": frame_errors,
               "minimum_overlap_coverage": float(coverage.min()),
               "reconstruction_source": "saved 16-bit grayscale or RGB frame means, fixed timeline, pretrained vocoder"}
    if level_details is not None:
        metrics['level_calibration']=level_details
        metrics['selected_reconstruction']={'method':spec['method'],
            'level_calibration':level_details,**audio_stats(primary),**boundary_stats(primary,timeline)}
        metrics['consensus_reanalysis_reference']='unscaled consensus waveform; playback gain is recorded separately'
    if alternatives or spec['method']=='local_waveform_overlap_add':
        wave_list = []
        inspection_indices={0,len(windows)//2,len(windows)-1}
        if alternatives:(sequence/'frame_audio').mkdir(exist_ok=True)
        for index,window in enumerate(windows):
            y = vocoder(window[None].to(device)).flatten().float().cpu().numpy()
            wave_list.append(y)
            if alternatives and index in inspection_indices:
                sf.write(sequence/'frame_audio'/f'{index:04d}.wav',y,SAMPLE_RATE,subtype='FLOAT')
        waves = np.stack(wave_list)
        for name, result in ({
            "overlap_add": timeline.crop(waveform_overlap_add(waves, timeline)),
            "hard_splice": hard_splice(waves, timeline),
        } if alternatives else {}).items():
            assert len(result) == timeline.playback_samples
            sf.write(sequence / f"audio_{name}.wav", result, SAMPLE_RATE, subtype="FLOAT")
            metrics[name] = {**audio_stats(result), **boundary_stats(result, timeline)}
        if spec['method']=='local_waveform_overlap_add':
            factor=spec['frame_subsample'];native=waves[::factor]
            native_timing=Timeline(len(native),timeline.width,timeline.stride*factor,timeline.playback_column)
            selected,details=local_waveform_overlap_add(native,native_timing,spec['crossfade_seconds'],spec.get('peak_limit',.95))
            selected,level_details=calibrate_audio_level(selected,spec.get('level_calibration'))
            if level_details is not None:
                details['level_calibration']=level_details
                metrics['level_calibration']=level_details
            sf.write(sequence/'audio_consensus.wav',audio,SAMPLE_RATE,subtype='FLOAT')
            sf.write(sequence/'audio_float.wav',selected,SAMPLE_RATE,subtype='FLOAT')
            sf.write(sequence/'audio.wav',selected,SAMPLE_RATE,subtype='PCM_16')
            np.save(sequence/'selected_audio_reanalysis.npy',waveform_to_logmel(torch.from_numpy(selected)).numpy())
            metrics['selected_reconstruction']={'method':spec['method'],**details,**audio_stats(selected),**boundary_stats(selected,timeline)}
    return metrics
