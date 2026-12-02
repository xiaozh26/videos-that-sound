"""CPU contracts for declared generated inputs and the I2V continuation loop."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from videosthatsound import ROOT
from videosthatsound.gray_time_adapter import GrayTimeLayout, readout_numpy
from videosthatsound import joint_continuation as continuation
from videosthatsound import gray_time_native_export
from videosthatsound.wan_native import SOURCE_REVISION, WEIGHT_REVISION


def source_fixture(root):
    source=root/'outputs/source/native';source.mkdir(parents=True)
    values=np.empty((9,512,64,3),dtype=np.float32)
    for i in range(9):values[i]=.2+.01*i
    np.save(source/'terminal_native_rgb.npy',values)
    np.save(source/'final_latent.npy',np.zeros((48,3,32,4),dtype=np.float32))
    cfg=json.loads((ROOT/'configs/tiger.json').read_text())
    cfg.update(frames=9,width=64,steps=2,coupling_start=0.,coupling_end=1.,coupling_every=1,
               diagnostic_video_checkpoints=False)
    cfg['pixel_proposal']={'steps':2,'max_rms':.1,'attempts':3,'regularization':.002}
    source_cfg=deepcopy(cfg)
    metadata={'config':source_cfg,'persistent_native_states':2,'native_to_canonical_downsample':2,
        'terminal_spectrum_projection':False,'audio_state_used_as_soundtrack':False,
        'sampling_trace':[{'coupling_active':True}], 'terminal_latent':'final_latent.npy',
        'models':{'wan':{'source_revision':SOURCE_REVISION,'weight_revision':WEIGHT_REVISION}},
        'export':{'native_view':{'native_array_c_order_bytes_sha256':hashlib.sha256(memoryview(values)).hexdigest()}}}
    (source/'manifest.json').write_text(json.dumps(metadata))
    cfg['continuation']={'prefix_native':'outputs/source/native','prefix_frames':5,'generated_frames':5}
    return cfg,values,source,metadata


def test_fixed_interior_uses_declared_filter_support_and_preserves_join_context():
    layout=GrayTimeLayout(frames=253,width=448,fps=25)
    assert continuation.fixed_interior_columns(layout,125)==490
    small=GrayTimeLayout(frames=9,width=8,fps=25)
    count=continuation.fixed_interior_columns(small,5)
    assert count==10
    a=np.full((9,256,8),.2);b=a.copy();b[5:]=.8
    ra,rb=readout_numpy(a,small),readout_numpy(b,small)
    np.testing.assert_array_equal(ra[:,:count],rb[:,:count])
    assert np.max(np.abs(ra[:,count:]-rb[:,count:]))>.1


def test_source_requires_actual_joint_provenance_and_matching_raw_hash(tmp_path,monkeypatch):
    cfg,values,source,metadata=source_fixture(tmp_path)
    monkeypatch.setattr(continuation,'ROOT',tmp_path)
    prefix,_,lineage=continuation.load_generated_prefix(cfg)
    np.testing.assert_array_equal(prefix,values[:5])
    assert lineage['lineage']==[{'segment':'A','start':0,'stop':5},{'segment':'B','start':1,'stop':5}]
    for change in ('uncoupled','never_active','changed_pixels','wrong_fps'):
        modified=deepcopy(metadata)
        if change=='uncoupled':modified['config']['coupling_enabled']=False
        elif change=='never_active':modified['sampling_trace']=[{'coupling_active':False}]
        elif change=='changed_pixels':modified['export']['native_view']['native_array_c_order_bytes_sha256']='incorrect'
        else:modified['config']['fps']=20
        (source/'manifest.json').write_text(json.dumps(modified))
        with pytest.raises(ValueError):continuation.load_generated_prefix(cfg)
    cfg['coupling_enabled']=False
    with pytest.raises(ValueError,match='coupling'):continuation.validate_config(cfg)


def test_guard_allows_only_declared_generated_files_not_their_siblings(tmp_path):
    script=r'''
from pathlib import Path
import sys
from videosthatsound.inference_inputs import install_reference_read_guard
r=Path(sys.argv[1]);s=r/'outputs/source';s.mkdir(parents=True)
for name in ['manifest.json','terminal_native_rgb.npy','unrelated.wav']:(s/name).write_bytes(b'x')
o=r/'outputs/new';o.mkdir()
state=install_reference_read_guard(r,o,allowed_generated_sources=[s/'manifest.json',s/'terminal_native_rgb.npy'])
assert (s/'manifest.json').read_bytes()==b'x'
assert (s/'terminal_native_rgb.npy').read_bytes()==b'x'
try:(s/'unrelated.wav').read_bytes()
except PermissionError:pass
else:raise AssertionError('An unlisted sibling was readable')
assert len(state['generated_source_reads'])==2 and len(state['rejected_reads'])==1
'''
    subprocess.run([sys.executable,'-c',script,str(tmp_path)],cwd=ROOT,check=True,capture_output=True)


@pytest.mark.parametrize('validate_only',[False,True])
def test_standard_cli_rejects_continuation_before_gpu_or_output_work(tmp_path,monkeypatch,validate_only):
    import vts
    path=tmp_path/'continuation.json'
    # Deliberately omit ordinary generation fields: routing must fail first.
    path.write_text(json.dumps({'continuation':{'prefix_native':'not-read'}}))
    monkeypatch.setattr(vts,'doctor',lambda **kwargs:pytest.fail('Wrong CLI reached GPU checks'))
    monkeypatch.setattr(vts,'new_output',lambda *args:pytest.fail('Wrong CLI reached output creation'))
    args=SimpleNamespace(config=str(path),demo=None,validate_only=validate_only)
    with pytest.raises(ValueError,match=r'Use scripts/continue_joint.py'):
        vts.generate(args)


def test_two_step_mocked_continuation_preserves_prefix_anchor_and_lineage(tmp_path,monkeypatch):
    cfg,source_rgb,source,_=source_fixture(tmp_path)
    monkeypatch.setattr(continuation,'ROOT',tmp_path)
    monkeypatch.setattr(continuation,'snapshot_sources',lambda out:{'mock':'source hash'})
    audits=[]
    def guard(root,out,*,allowed_generated_sources):
        assert set(allowed_generated_sources)=={source/'manifest.json',source/'terminal_native_rgb.npy'}
        audits.append(True);return {'allowed_generated_source_files':[str(p) for p in allowed_generated_sources]}
    monkeypatch.setattr(continuation,'install_reference_read_guard',guard)
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(torch.cuda,'empty_cache',lambda:None)
    monkeypatch.setattr(torch.cuda,'reset_peak_memory_stats',lambda *a:None)
    monkeypatch.setattr(torch.cuda,'max_memory_allocated',lambda *a:0)
    monkeypatch.setattr(continuation,'contact',lambda *a:None)
    audio_dir=tmp_path/'audio-model';audio_dir.mkdir();(audio_dir/'manifest.json').write_text('{}')
    monkeypatch.setattr(continuation,'model_path',lambda name:audio_dir)
    calls=[];encoded_frames=[]
    class Fake:
        def __init__(self,**kwargs):
            self.device=torch.device('cpu');self.anchor=None
            self.video=SimpleNamespace(text_context=lambda *a,**k:(['positive'],['negative']),
                prepare_denoiser=lambda:None,pipeline=SimpleNamespace(model=SimpleNamespace(cpu=lambda:None)),
                metadata=lambda:{'source_revision':SOURCE_REVISION,'weight_revision':WEIGHT_REVISION},
                predict_velocity=self.predict)
            self.audio=SimpleNamespace(embeddings=lambda *a:None,predict=lambda a,*args:torch.zeros_like(a))
            self.audio_schedule=SimpleNamespace(alphas_cumprod=torch.linspace(.001,.999,1000))
        def encode_video(self,rgb):
            encoded_frames.append(len(rgb))
            positions=[0]+list(range(4,len(rgb),4))
            means=torch.stack([rgb[i].mean() for i in positions]).clamp(.001,.999)
            z=torch.logit(means)[None,:,None,None].expand(48,-1,32,4).clone()
            if len(rgb)==1:self.anchor=z.clone()
            return z
        def decode_video(self,z):
            assert self.anchor is not None and torch.equal(z[:,:1],self.anchor)
            positions=[0]+[i for i in range(1,z.shape[1]) for _ in range(4)]
            values=torch.sigmoid(z[0,positions,0,0])
            return values[:,None,None,None].expand(-1,512,64,3).clone()
        def predict(self,z,t,positive,negative,**kwargs):
            assert torch.equal(kwargs['known_prefix'],self.anchor)
            assert torch.equal(z[:,:1],self.anchor)
            calls.append(float(t))
            out=torch.full_like(z,.1);out[:,:1]=999
            return out
        def decode_audio(self,a):
            return torch.sigmoid(a.mean()).expand(1,256,1024,3).clone()
        def encode_audio(self,rgb):
            return torch.logit(rgb.float().mean().clamp(.001,.999)).expand(1,4,32,128).clone()
    monkeypatch.setattr(continuation,'CoupledWan',Fake)
    exported=[]
    def export(out,rgb,layout,*args,**kwargs):
        np.testing.assert_array_equal(rgb[:5],source_rgb[:5])
        exported.append(rgb.copy())
        return {'native_view':{'native_array_c_order_bytes_sha256':hashlib.sha256(memoryview(rgb)).hexdigest()}}
    monkeypatch.setattr(gray_time_native_export,'export_gray_time_native',export)
    out=tmp_path/'outputs/continuation/native'
    manifest=continuation.run(cfg,out)
    assert len(calls)==2 and len(exported)==1 and audits==[True]
    assert encoded_frames==[1,5,5], 'Only standalone anchor and B, never concatenated global9, may enter the video encoder'
    saved=np.load(out/'terminal_native_rgb.npy');np.testing.assert_array_equal(saved[:5],source_rgb[:5])
    anchor=np.load(out/'anchor_latent.npy');z=np.load(out/'continuation_latent.npy')
    np.testing.assert_array_equal(z[:,:1],anchor)
    assert not (out/'final_latent.npy').exists()
    assert manifest['sampling_trace'][-1]['coupling_active'] is True
    assert manifest['sampling_trace'][-1]['consensus']['fixed_audio_target_columns']==[0,10]
    assert manifest['source_prefix_rgb_bitexact'] and manifest['conditioning_rgb_in_timeline'] is False
    provenance=json.loads((out/'continuation_provenance.json').read_text())
    assert provenance['schema_version']==1 and provenance['source_frames_used']==5
    assert 'source_config' not in provenance and 'prompt' not in provenance
    np.testing.assert_array_equal(np.load(out/'anchor_rgb.npy'),source_rgb[4:5])
