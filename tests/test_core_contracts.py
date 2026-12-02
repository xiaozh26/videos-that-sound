"""CPU checks of the current coupling and saved-pixel decoder contracts."""
import json
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
import pytest
import soundfile as sf
import torch

from videosthatsound import ROOT
from videosthatsound import gray_time_hq as hq
from videosthatsound.color_frames import read_canonical_pixels
from videosthatsound.gray_time_adapter import GrayTimeLayout, readout_numpy, readout_torch
from videosthatsound.gray_time_wan_native import validate_config
from videosthatsound.joint_helpers import project_audio_rgb, epsilon_with_clean_delta, clean_from_epsilon, transport_metrics
from videosthatsound.models import load_scheduler


class TinyVocoder:
    """A deterministic call-boundary probe, not an audio quality model."""
    def __init__(self):
        self.calls = []

    def __call__(self, mel):
        self.calls.append(mel.clone())
        return torch.tanh(mel.mean(1)/20).repeat_interleave(160,-1)[:,None]


@pytest.mark.parametrize('name',['tiger','train','dog','wave'])
def test_released_prompt_geometry_and_time_scale(name):
    cfg=json.loads((ROOT/'configs'/f'{name}.json').read_text())
    layout,owned=validate_config(cfg)
    assert layout.frames==125 and layout.width==448 and layout.down==112
    assert owned==500 and float(layout.duration)==5
    assert cfg['prompt']['image'] and cfg['prompt']['audio']
    assert cfg['coupling_enabled']


def test_small_pinned_schedule_preserves_the_original_noise_levels():
    actual=load_scheduler()
    betas=torch.linspace(.00085**.5,.012**.5,1000,dtype=torch.float32)**2
    expected=torch.cumprod(1-betas,dim=0)
    torch.testing.assert_close(actual.alphas_cumprod,expected,atol=0,rtol=0)
    assert actual.config.prediction_type=='epsilon' and not actual.config.clip_sample


def test_native_clean_feedback_reaches_requested_clean_forecast():
    z=torch.tensor([.1,.4,.8]);e=torch.tensor([-.2,.3,.1]);delta=torch.tensor([.01,-.02,.03])
    alpha=torch.tensor(.7)
    clean=clean_from_epsilon(z,e,alpha)
    corrected=epsilon_with_clean_delta(e,alpha,delta)
    torch.testing.assert_close(clean_from_epsilon(z,corrected,alpha),clean+delta,atol=1e-7,rtol=0)
    metrics=transport_metrics(clean,clean+delta,clean+delta)
    assert metrics['requested_rms']>0 and metrics['residual_rms']==0


def test_audio_clean_proposal_has_exact_means_and_bounded_channels():
    rgb=torch.tensor([[[[.1,.4,.9],[.2,.4,.6],[.3,.5,.8]]]],dtype=torch.float32)
    initial=rgb.clone();target=torch.tensor([[[.2,0.,1.]]],dtype=torch.float64)
    result=project_audio_rgb(rgb,target)
    torch.testing.assert_close(result.mean(-1),target,atol=2e-12,rtol=0)
    assert result.min()>=0 and result.max()<=1 and torch.equal(rgb,initial)
    assert torch.equal(result[0,0,1],torch.zeros(3,dtype=torch.float64))
    assert torch.equal(result[0,0,2],torch.ones(3,dtype=torch.float64))


def test_global_filter_crosses_frame_boundaries_and_matches_torch():
    layout=GrayTimeLayout(frames=4,width=16,fps=25)
    frames=np.full((4,256,16),.2,np.float64);frames[1,:,1]=.9
    actual=readout_numpy(frames,layout)
    torch.testing.assert_close(torch.from_numpy(actual),readout_torch(torch.from_numpy(frames),layout).float(),atol=0,rtol=0)
    # A boundary pixel affects the preceding frame's time interval through FIR context.
    baseline=readout_numpy(np.full_like(frames,.2),layout)
    assert np.any(actual[:,:4]!=baseline[:,:4])


def test_hq_spatial_mean_retains_quarter_integer_precision():
    layout=hq.HQGrayLayout(frames=1,width=16)
    pixels=np.zeros((512,16,3),np.uint16);pixels[0::2,0::2]=1
    sums=hq.gray_area_sums(pixels,layout)
    np.testing.assert_array_equal(sums,np.ones((256,8),np.uint32))
    assert (sums/(4*65535)).min()>0
    assert np.rint(sums/4).max()==0


def test_hq_audio_comes_from_only_retained_pngs_and_not_old_media(tmp_path,monkeypatch):
    monkeypatch.setattr(hq,'ROOT',tmp_path)
    source=tmp_path/'native';source.mkdir()
    native=np.random.default_rng(91).uniform(.1,.9,(5,512,32,3)).astype(np.float32)
    np.save(source/'terminal_native_rgb.npy',native)
    hq.write_json(source/'manifest.json',{'native_to_canonical_downsample':2,
        'config':{'fps':25,'frames':5,'height':512,'width':32,'prompt':{'image':'test','audio':'test'}}})
    (source/'audio_raw.wav').write_bytes(b'Not a valid input waveform')
    first=TinyVocoder();out=tmp_path/'hq'
    report=hq.export_hq_gray_time(source,out,drop_first=1,vocoder=first,mux=False)
    assert report['layout']['frames']==4 and report['provenance']['final_video_seconds']==.16
    expected=np.rint(native[1:].astype(np.float64).mean(-1)*65535).astype(np.uint16)
    for i in range(4):
        actual=read_canonical_pixels(out/'frames'/f'{i:04d}.png')
        np.testing.assert_array_equal(actual[...,0],expected[i])
    minimal=tmp_path/'png_only';minimal.mkdir()
    shutil.copytree(out/'frames',minimal/'frames')
    shutil.copyfile(out/'timeline.json',minimal/'timeline.json')
    second=TinyVocoder();decoded=hq.decode_hq_audio(minimal,second)
    assert len(first.calls)==len(second.calls)==1
    torch.testing.assert_close(first.calls[0],second.calls[0],atol=0,rtol=0)
    np.testing.assert_array_equal(sf.read(out/'audio_float.wav',dtype='float32')[0],decoded['audio'])
    assert not decoded['source']['saved_audio_spectrum_latent_or_source_video_read']
    changed=minimal/'frames/0001.png';changed.chmod(0o644)
    pixels=read_canonical_pixels(changed);pixels[:,:16]=0;assert cv2.imwrite(str(changed),pixels)
    modified=hq.decode_hq_audio(minimal,TinyVocoder())
    assert not np.array_equal(decoded['spectrum'],modified['spectrum'])
    assert not np.array_equal(decoded['raw'],modified['raw'])


@pytest.mark.skipif(shutil.which('ffmpeg') is None,reason='FFmpeg is not installed')
def test_hq_lossless_archive_keeps_pixels_and_audio(tmp_path,monkeypatch):
    monkeypatch.setattr(hq,'ROOT',tmp_path)
    source=tmp_path/'native';source.mkdir()
    rgb=np.random.default_rng(13).uniform(.1,.9,(2,512,32,3)).astype(np.float32)
    np.save(source/'terminal_native_rgb.npy',rgb)
    hq.write_json(source/'manifest.json',{'native_to_canonical_downsample':2,
        'config':{'fps':25,'frames':2,'height':512,'width':32,'prompt':{}}})
    out=tmp_path/'hq';hq.export_hq_gray_time(source,out,drop_first=0,vocoder=TinyVocoder())
    archive=out/'video_exact.mkv'
    recovered=subprocess.check_output(['ffmpeg','-v','error','-i',str(archive),'-map','0:v:0','-f','rawvideo','-pix_fmt','rgb48le','pipe:1'])
    actual=np.frombuffer(recovered,dtype='<u2').reshape(2,512,32,3)
    expected=np.stack([read_canonical_pixels(out/'frames'/f'{i:04d}.png') for i in range(2)])
    np.testing.assert_array_equal(actual,expected)
    pcm=subprocess.check_output(['ffmpeg','-v','error','-i',str(archive),'-map','0:a:0','-f','f32le','pipe:1'])
    np.testing.assert_array_equal(np.frombuffer(pcm,dtype='<f4'),sf.read(out/'audio_float.wav',dtype='float32')[0])
