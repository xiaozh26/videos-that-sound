"""CPU native-color export and frame-only decoding for the published speech demos."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

if os.environ.get('CUDA_VISIBLE_DEVICES', ''):
    raise RuntimeError('Speech color export is CPU-only; set CUDA_VISIBLE_DEVICES=""')
os.environ['CUDA_VISIBLE_DEVICES'] = ''
ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = ROOT if (ROOT/'videosthatsound/speech_gray.py').is_file() else ROOT/'release/videos-that-sound'
sys.path.insert(0, str(CODE_ROOT))

import cv2
import numpy as np
from PIL import Image, ImageDraw
import soundfile as sf
import torch

from scripts.color.export_native_color import quantize_native_color, exact_gray16
from videosthatsound.audio_gain import _apply_recorded_gain
from videosthatsound.color_frames import read_canonical_pixels
from videosthatsound.speech_gray import SpeechGrayLayout, speech_readout_numpy, gray_to_logmel, SAMPLE_RATE, HOP
from videosthatsound.speech_gray_hq import POLICY
from videosthatsound.vendor_hifigan import Generator, get_config

SCHEMA = 'native_speech_color_exact_rgb_mean_v1'
COLOR_RULE = {'operator': 'Arithmetic RGB mean, not weighted luminance',
    'integer_rule': 'Sum uint16 RGB channels as uint32; require sum divisible by 3; divide exactly by 3',
    'next_step': 'Unchanged speech grayscale area2, global FIR, 80-row frequency reduction, 441/512 time resampling and pinned speech HiFi-GAN',
    'weighted_luma_or_gamma_conversion': False}
MIN_FREE = 8*1024**3
VOCODER_FILES = {
    'hifigan.pt': {'bytes':55788858,'sha256':'64aa99598e561596c69cb86f738890a8400fac97d367159ba6ee1bbb9e348cde',
        'url':'https://drive.google.com/uc?export=download&id=15AeZO2Zo4NBl7PG8oGgfQk0J1PpjaOgI'},
    'hifigan-config.json': {'bytes':795,'sha256':'cd6e191e81b217328429e4802ed738a7f623f3d7d84919a9289c54522b6215a3',
        'url':'https://raw.githubusercontent.com/huawei-noah/Speech-Backbones/7782c7a223dd25df47b4538698ee9756774e2924/Grad-TTS/checkpts/hifigan-config.json'},
}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(16*1024**2),b''): h.update(chunk)
    return h.hexdigest()


def array_sha(value,dtype):
    return hashlib.sha256(np.asarray(value).astype(dtype,copy=False).tobytes()).hexdigest()


def vocoder_signature():
    return {'model':'official_gradtts_hifigan_80mel_22050',
        'vocoder_sha256':VOCODER_FILES['hifigan.pt']['sha256'],
        'vocoder_config_sha256':VOCODER_FILES['hifigan-config.json']['sha256']}


def speech_vocoder_directory():
    for directory in (CODE_ROOT/'models/audio-quality/gradtts-7782c7a223dd',ROOT/'models/native-color-speech-vocoder'):
        if all((directory/name).is_file() and (directory/name).stat().st_size==spec['bytes']
               and sha(directory/name)==spec['sha256'] for name,spec in VOCODER_FILES.items()):
            return directory
    raise FileNotFoundError('Pinned speech vocoder missing; run the explicit color demo setup/decode command first')


def ensure_speech_vocoder():
    """Explicit setup only: fetch two pinned files, never the speech/text model."""
    try: return speech_vocoder_directory()
    except FileNotFoundError: pass
    from scripts.setup_speech import download
    destination=ROOT/'models/native-color-speech-vocoder'
    free_guard(sum(s['bytes'] for s in VOCODER_FILES.values()))
    destination.mkdir(parents=True,exist_ok=True)
    for name,spec in VOCODER_FILES.items():
        path=destination/name
        if path.exists():
            if path.stat().st_size!=spec['bytes'] or sha(path)!=spec['sha256']:
                raise ValueError('Existing speech decoder asset differs; it was not replaced: '+str(path))
        else: download(spec,path)
    return speech_vocoder_directory()


def load_color_speech_vocoder():
    directory=speech_vocoder_directory()
    config=get_config(directory/'hifigan-config.json')
    if (config.num_mels,config.hop_size,config.sampling_rate)!=(80,256,22050):
        raise ValueError('Pinned speech vocoder geometry changed')
    model=Generator(config)
    model.load_state_dict(torch.load(directory/'hifigan.pt',map_location='cpu',weights_only=True)['generator'],strict=True)
    model.eval().remove_weight_norm()
    return model.float().requires_grad_(False)


def inside(path):
    path=Path(path).resolve()
    if not path.is_relative_to(ROOT.resolve()): raise ValueError('Keep artifacts inside this project')
    return path


def free_guard(extra=0):
    free=shutil.disk_usage(ROOT).free
    if free < MIN_FREE+extra:
        raise OSError(f'Preserving 8 GiB free space; currently {free/1024**3:.2f} GiB')


def write_json(path,value):
    path=Path(path)
    if path.exists(): raise FileExistsError(path)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def read_speech_color_spectrum(sequence):
    """Read only actual color PNGs, fixed timeline, and pinned vocoder identity."""
    sequence=inside(sequence);timeline=json.loads((sequence/'timeline.json').read_text())
    if set(timeline) != {'schema','color_reduction','reconstructed_grayscale_layout','audio_reconstruction','vocoder'}:
        raise ValueError('Unexpected speech-color timeline fields')
    if timeline['schema'] != SCHEMA or timeline['color_reduction'] != COLOR_RULE or timeline['audio_reconstruction'] != POLICY:
        raise ValueError('Unknown speech-color representation or gain policy')
    if timeline['vocoder'] != vocoder_signature(): raise ValueError('Speech vocoder identity changed')
    layout=SpeechGrayLayout.from_metadata(timeline['reconstructed_grayscale_layout'])
    paths=sorted((sequence/'frames').glob('*.png'))
    if [p.name for p in paths] != [f'{i:04d}.png' for i in range(layout.frames)]:
        raise ValueError('Incorrect canonical frame count or ordering')
    gray=np.empty((layout.frames,layout.height,layout.width),dtype=np.float64)
    rgb_hash=hashlib.sha256();gray_hash=hashlib.sha256();files=[]
    for i,path in enumerate(paths):
        rgb=read_canonical_pixels(path)
        if rgb.shape != (layout.height,layout.width,3): raise ValueError('Incorrect speech frame geometry')
        values=exact_gray16(rgb)
        gray[i]=values.astype(np.float64)/65535.
        rgb_hash.update(rgb.astype('<u2',copy=False).tobytes());gray_hash.update(values.astype('<u2',copy=False).tobytes())
        files.append({'path':str(path.relative_to(sequence)),'sha256':sha(path)})
    spectrum,audit=speech_readout_numpy(gray,layout,return_diagnostics=True)
    mel=gray_to_logmel(torch.from_numpy(spectrum))
    report={'schema':SCHEMA,'inputs':['actual RGB16 color PNGs','fixed speech-color timeline','pinned 80-mel speech HiFi-GAN'],
        'text_reference_image_native_rgb_audio_state_or_saved_waveform_used':False,
        'timeline_sha256':sha(sequence/'timeline.json'),'frames':files,
        'ordered_rgb16_pixels_sha256':rgb_hash.hexdigest(),'ordered_reconstructed_gray16_sha256':gray_hash.hexdigest(),
        'spectrum_float32_sha256':array_sha(spectrum,'<f4'),'logmel_float32_sha256':array_sha(mel.numpy(),'<f4'),
        'speech_readout':audit,'color_reduction':COLOR_RULE}
    return layout,spectrum,mel,report


@torch.inference_mode()
def decode_speech_color(sequence,out):
    out=inside(out);out.mkdir(parents=True,exist_ok=True)
    for name in ('audio_raw.wav','audio_float.wav','audio.wav','audio_diagnostics.json','spectrogram.png'):
        if (out/name).exists(): raise FileExistsError(out/name)
    free_guard(4*1024**2);torch.set_num_threads(4)
    layout,spectrum,mel,report=read_speech_color_spectrum(sequence)
    vocoder=load_color_speech_vocoder()
    complete=vocoder(mel[None]).flatten().float().numpy()
    if complete.shape != (layout.target_cols*HOP,) or not np.isfinite(complete).all(): raise ArithmeticError('Invalid decoded speech waveform')
    raw=complete[:layout.audio_samples].copy()
    audio,gain=_apply_recorded_gain(raw,POLICY)
    sf.write(out/'audio_raw.wav',raw,SAMPLE_RATE,subtype='FLOAT')
    sf.write(out/'audio_float.wav',audio,SAMPLE_RATE,subtype='FLOAT')
    sf.write(out/'audio.wav',audio,SAMPLE_RATE,subtype='PCM_16')
    Image.fromarray(np.rint(spectrum*65535).astype(np.uint16)).save(out/'spectrogram.png')
    report.update(vocoder_calls=1,vocoder_device='cpu',sample_rate=SAMPLE_RATE,audio_samples=len(raw),
        tail_samples_removed=len(complete)-len(raw),waveform_resampling=False,gain=gain,
        text_model_or_speech_diffusion_weights_loaded=False)
    write_json(out/'audio_diagnostics.json',report)
    return layout,spectrum,report


def mux(out,layout,lossless=False):
    free_guard(layout.frames*layout.height*layout.width*6 if lossless else 32*1024**2)
    name='video_exact.mkv' if lossless else 'video.mp4'
    command=['ffmpeg','-v','error','-nostdin','-n','-framerate','25',
        '-i',str(out/('frames/%04d.png' if lossless else 'display/%04d.png')),
        '-i',str(out/('audio_float.wav' if lossless else 'audio.wav')),'-map','0:v:0','-map','1:a:0']
    command+=(['-c:v','ffv1','-level','3','-pix_fmt','gbrp16le','-c:a','pcm_f32le'] if lossless else
        ['-c:v','libx264','-crf','16','-preset','veryfast','-pix_fmt','yuv420p','-c:a','aac','-b:a','192k','-movflags','+faststart'])
    command+=['-threads','2',str(out/name)]
    subprocess.run(command,check=True,capture_output=True)
    return {'file':name,'sha256':sha(out/name),'bytes':(out/name).stat().st_size,'command':command,
        'role':'Lossless RGB16/float PCM archive; independent readback required' if lossless else 'Lossy viewing copy; MP4 pixels and AAC are not exact decode inputs',
        'exactness_independently_verified':False}


def export_speech_color(source,baseline,out,published_manifest,published_video):
    started=time.monotonic();source,baseline,out,published_manifest,published_video=map(inside,(source,baseline,out,published_manifest,published_video))
    if out.exists(): raise FileExistsError(out)
    free_guard(1024**3)
    original=json.loads((source/'manifest.json').read_text());cfg=json.loads((source/'config.json').read_text())
    previous=json.loads((baseline/'manifest.json').read_text());old_timeline=json.loads((baseline/'timeline.json').read_text())
    published=json.loads(published_manifest.read_text());provenance=previous['provenance']
    if original.get('method') != 'joint_gradtts_reference_v1' or original['config'] != cfg: raise ValueError('Not the completed speech joint source')
    if published['video']['sha256'] != sha(published_video) or sha(baseline/'video.mp4') != published['video']['sha256']:
        raise ValueError('Selected baseline is not the published speech clip')
    if cfg['prompt'] != published['prompt'] or previous['prompt'] != cfg['prompt']: raise ValueError('Published speech prompt differs')
    if sha(source/'manifest.json') != provenance['source_generation_manifest_sha256']: raise ValueError('Native manifest changed')
    native_path=source/'terminal_native_rgb.npy';native_hash=sha(native_path)
    if native_hash != provenance['source_native_rgb_sha256']: raise ValueError('Native RGB changed')
    if sha(source/'reference_provenance.json') != provenance['source_reference_provenance_sha256']: raise ValueError('Reference lineage changed')
    layout=SpeechGrayLayout.from_metadata(old_timeline['layout'])
    if old_timeline['audio_reconstruction'] != POLICY or old_timeline['vocoder'] != vocoder_signature(): raise ValueError('Original speech decoder changed')
    native=np.load(native_path,mmap_mode='r',allow_pickle=False)
    if native.dtype != np.float32 or native.shape != (layout.frames+1,layout.height,layout.width,3): raise ValueError('Native speech geometry changed')
    indices=list(range(provenance['source_start_frame'],provenance['source_stop_frame_exclusive']))
    if indices != list(range(1,layout.frames+1)): raise ValueError('Changed speech conditioning-frame exclusion')
    out.mkdir(parents=True);(out/'frames').mkdir();(out/'display').mkdir()
    records=[];maximum=0.;gray_digest=hashlib.sha256()
    for index,source_index in enumerate(indices):
        free_guard(4*1024**2)
        frame=native[source_index].astype(np.float64)
        old_path=baseline/'frames'/f'{index:04d}.png';old=read_canonical_pixels(old_path)
        if sha(old_path) != previous['canonical_pngs'][index]['sha256']: raise ValueError('Original PNG changed')
        if not np.array_equal(old[...,0],old[...,1]) or not np.array_equal(old[...,0],old[...,2]): raise ValueError('Baseline not grayscale')
        expected=np.rint(frame.mean(-1)*65535).astype(np.uint16)
        if not np.array_equal(expected,old[...,0]): raise ValueError('Source and gray frame alignment differ')
        rgb=quantize_native_color(frame,expected);path=out/'frames'/old_path.name
        if not cv2.imwrite(str(path),np.ascontiguousarray(rgb[...,::-1])): raise IOError(path)
        reread=read_canonical_pixels(path)
        if not np.array_equal(reread,rgb) or not np.array_equal(exact_gray16(reread),expected): raise ArithmeticError('Color PNG changed gray values')
        maximum=max(maximum,float(np.abs(rgb.astype(np.float64)/65535-frame).max()))
        gray_digest.update(expected.astype('<u2',copy=False).tobytes())
        Image.fromarray(np.rint(rgb.astype(np.float64)/257).astype(np.uint8)).save(out/'display'/path.name)
        records.append({'path':str(path.relative_to(out)),'source_frame_index':source_index,'sha256':sha(path),'baseline_gray_png_sha256':sha(old_path)})
    timeline={'schema':SCHEMA,'color_reduction':COLOR_RULE,'reconstructed_grayscale_layout':layout.metadata(),
        'audio_reconstruction':POLICY,'vocoder':old_timeline['vocoder']}
    write_json(out/'timeline.json',timeline)
    _,_,audio_report=decode_speech_color(out,out)
    # Original waveform files are read only after new PNG-only synthesis finishes.
    old_audio=json.loads((baseline/'speech_audio_diagnostics.json').read_text())
    comparison={'reference_audio_opened_only_after_new_synthesis':True,
        'all_reconstructed_gray16_pixels_bitexact':gray_digest.hexdigest()==audio_report['ordered_reconstructed_gray16_sha256'],
        'spectrum_float32_bitexact':audio_report['spectrum_float32_sha256']==old_audio['source']['spectrum_sha256_float32_le'],
        'logmel_float32_bitexact':audio_report['logmel_float32_sha256']==old_audio['source']['logmel_sha256_float32_le'],
        'gain_policy_identical':audio_report['gain']==old_audio['gain'],'waveforms':{}}
    for name,dtype in [('audio_raw.wav','float32'),('audio_float.wav','float32'),('audio.wav','int16')]:
        new,rate=sf.read(out/name,dtype=dtype);old,old_rate=sf.read(baseline/name,dtype=dtype)
        if rate!=old_rate or new.shape!=old.shape: raise ArithmeticError('Speech duration changed')
        error=new.astype(np.float64)-old
        comparison['waveforms'][name]={'bitexact':bool(np.array_equal(new,old)),'max_abs_error':float(np.abs(error).max()),'rmse':float(np.sqrt(np.mean(error**2)))}
    comparison['passed']=all(comparison[k] for k in ['all_reconstructed_gray16_pixels_bitexact','spectrum_float32_bitexact','logmel_float32_bitexact','gain_policy_identical']) and all(v['bitexact'] for v in comparison['waveforms'].values())
    write_json(out/'baseline-comparison.json',comparison)
    if not comparison['passed']: raise ArithmeticError('Speech audio changed; not eligible for publication')
    preview=mux(out,layout);lossless=mux(out,layout,True)
    sheet=Image.new('RGB',(layout.width*2,(layout.height+24)*3),'white');draw=ImageDraw.Draw(sheet)
    for panel,index in enumerate(np.linspace(0,layout.frames-1,6).round().astype(int)):
        x=(panel%2)*layout.width;y=(panel//2)*(layout.height+24)
        draw.text((x+10,y+5),f'Original generated color / frame {index}',fill='black')
        with Image.open(out/'display'/f'{index:04d}.png') as image: sheet.paste(image,(x,y+24))
    sheet.save(out/'contact-sheet.jpg',quality=93)
    snapshots=out/'source_snapshot';snapshots.mkdir();hashes={}
    paths=[Path(__file__),Path(__file__).with_name('export_native_color.py')]+[CODE_ROOT/'videosthatsound'/name for name in
        ('speech_gray.py','speech_gray_hq.py','gradtts_expert.py','gray_time_adapter.py','audio_gain.py','audio_level.py','vendor_hifigan.py','color_frames.py')]
    for path in paths:
        shutil.copyfile(path,snapshots/path.name);hashes[str(path.relative_to(ROOT))]=sha(path)
    manifest={'schema':SCHEMA,'method':'Recover existing jointly generated native speech RGB with exact grayscale-preserving quantization',
        'generation_is_new':False,'new_training':False,'external_colorizer_used':False,'external_spectrum_overlay':False,
        'new_spectral_target_projection':False,'native_video_model_output_reused':True,'source_generation_method':original['method'],
        'source_native':str(source.relative_to(ROOT)),'source_native_rgb_sha256':native_hash,
        'source_generation_manifest_sha256':sha(source/'manifest.json'),'source_reference_provenance_sha256':sha(source/'reference_provenance.json'),
        'baseline_gray_sequence':str(baseline.relative_to(ROOT)),'baseline_manifest_sha256':sha(baseline/'manifest.json'),
        'baseline_timeline_sha256':sha(baseline/'timeline.json'),'published_gray_video':{'path':str(published_video.relative_to(ROOT)),'sha256':sha(published_video)},
        'published_gray_manifest':{'path':str(published_manifest.relative_to(ROOT)),'sha256':sha(published_manifest)},
        'prompt':cfg['prompt'],'speech_generation_conditioning':cfg['speech'],'source_config':cfg,'source_indices':indices,'layout':timeline,
        'quantization':{'maximum_channel_error_from_native_float':maximum,'maximum_gray16_integer_error':0,'saturation_or_contrast_adjustment':False},
        'canonical_pngs':records,'audio':audio_report,'comparison':comparison,'preview':preview,'lossless':lossless,'source_sha256':hashes,
        'duration_seconds':layout.duration,'seconds':time.monotonic()-started,'quality_approved':False,
        'voice':published.get('voice'),'lip_synchronization_claimed':False,
        'limitations':['Existing generated RGB, not a newly sampled color model.','Arithmetic RGB mean is required; weighted luminance is a different readout.',
            'MP4 is a lossy viewing copy; exact reconstruction uses RGB16 PNGs or verified lossless MKV.','The generic pretrained voice is not a clone of the reference person.']}
    write_json(out/'manifest.json',manifest)
    print(json.dumps({'complete':str(out),'comparison_passed':True,'seconds':manifest['seconds']}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    create=sub.add_parser('export')
    for name in ('source','baseline','out','published-manifest','published-video'): create.add_argument('--'+name,type=Path,required=True)
    decode=sub.add_parser('decode');decode.add_argument('--sequence',type=Path,required=True);decode.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.command=='export': export_speech_color(args.source,args.baseline,args.out,args.published_manifest,args.published_video)
    else: decode_speech_color(args.sequence,args.out)


if __name__=='__main__': main()
