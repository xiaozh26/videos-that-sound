import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT=Path(__file__).resolve().parents[3]


def load(name):
    path=ROOT/'scripts/baselines'/name
    spec=importlib.util.spec_from_file_location('baseline_'+path.stem,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_global_interpolation_centers_and_frame_boundary():
    module=load('compose_train.py')
    spectrum=np.repeat((np.arange(8,dtype=np.float64)/10)[None],256,axis=0)
    expanded=module.expand_spectrum(spectrum,frames=2)
    strip=expanded.transpose(1,0,2).reshape(256,-1)
    assert np.array_equal(strip[:,::112],spectrum)
    assert strip[0,392]==.35  # Interpolates across the frame boundary, not frame-local padding.
    assert strip[0,448]==.4
    assert strip[0,-1]==.7
    video=np.full((512,896,3),.2,dtype=np.float32)
    assert np.allclose(module.blended_gray(video,expanded[0],0),.2)
    assert np.array_equal(module.blended_gray(video,expanded[0],1)[::2,::2],expanded[0])


@pytest.mark.parametrize('double_capture',[False,True])
def test_final_audio_capture_preserves_returned_tensor(monkeypatch,tmp_path,double_capture):
    module=load('generate_independent_train.py')
    cfg=json.loads((ROOT/'configs/train.json').read_text())
    (tmp_path/'configs').mkdir();(tmp_path/'configs/train.json').write_text(json.dumps(cfg))
    cfg['coupling_enabled']=False
    config_path=tmp_path/'independent.json';config_path.write_text(json.dumps(cfg))
    out=tmp_path/'outputs/capture-test'
    module.REPO=tmp_path
    decoded=torch.full((1,256,1024,3),.25)
    code=torch.full((1,4,32,128),.125,dtype=torch.float16)
    class FakeWan:
        def decode_audio(self,value):
            assert value is code
            return decoded
    original=FakeWan.decode_audio
    def fake_run(config,native):
        native.mkdir(parents=True);(native/'source_snapshot').mkdir()
        (native/'config.json').write_text(json.dumps(config))
        for name in ['terminal_native_rgb.npy','final_latent.npy','initial_video_noise.npy','initial_audio_noise.npy']:
            np.save(native/name,np.zeros(1,dtype=np.float32))
        model=FakeWan()
        assert model.decode_audio(code) is decoded
        if double_capture:model.decode_audio(code)
        return {'sampling_trace':[{'coupling_active':False,'consensus':None} for _ in range(50)],
                'method':'mock independent sampler','source_sha256':{}}
    import videosthatsound
    monkeypatch.setattr(videosthatsound,'gray_time_wan_native',SimpleNamespace(run=fake_run,validate_config=lambda _:None),raising=False)
    monkeypatch.setitem(sys.modules,'videosthatsound.joint_helpers',SimpleNamespace(CoupledWan=FakeWan))
    monkeypatch.setitem(sys.modules,'vts',SimpleNamespace(doctor=lambda cpu:None))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','0')
    monkeypatch.setattr(sys,'argv',['capture','--config',str(config_path),'--out',str(out)])
    if double_capture:
        with pytest.raises(RuntimeError,match='Expected one final audio decode'):module.main()
    else:
        module.main()
        native=out/'native';report=json.loads((native/'independent_capture.json').read_text())
        assert report['final_capture_count']==1 and report['feedback_inactive']
        assert np.array_equal(np.load(native/'independent_audio_latent.npy'),code.numpy())
        assert np.array_equal(np.load(native/'independent_audio_spectrum.npy'),np.full((256,1024),.25))
        assert report['physical_gpu']=='0'  # Portable selection, no machine-specific GPU1 restriction.
    assert FakeWan.decode_audio is original


def test_unverified_archive_is_rejected(tmp_path):
    module=load('decode_demo.py');path=tmp_path/'wrong.mkv';path.write_bytes(b'not the pinned archive')
    with pytest.raises(ValueError,match='pinned size/hash'):
        module.checked_asset(path,{'bytes':path.stat().st_size,'sha256':'0'*64})
