#!/usr/bin/env python3
"""Generate videos that sound, or reconstruct a demo soundtrack from its pixels."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
for key, suffix in {
    'HF_HOME':'huggingface', 'TORCH_HOME':'torch', 'TMPDIR':'tmp',
    'CUDA_CACHE_PATH':'cuda', 'TRITON_CACHE_DIR':'triton',
    'NUMBA_CACHE_DIR':'numba', 'MPLCONFIGDIR':'matplotlib',
}.items():
    location = ROOT/'.cache'/suffix
    location.mkdir(parents=True,exist_ok=True)
    os.environ[key] = str(location)
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')


def sha(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(16*1024*1024),b''):
            result.update(block)
    return result.hexdigest()


def new_output(value):
    path=Path(value)
    path=(ROOT/path).resolve() if not path.is_absolute() else path.resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('Choose an output directory inside this repository.')
    if path.exists():
        raise FileExistsError(f'{path} already exists. Choose a new output name to preserve earlier runs.')
    return path


def nonnegative_int(value):
    number=int(value)
    if number<0:
        raise argparse.ArgumentTypeError('Use a nonnegative integer.')
    return number


def doctor(cpu=False):
    import torch
    checks={'python_3_11':sys.version_info[:2]==(3,11),
            'ffmpeg':bool(shutil.which('ffmpeg')),'ffprobe':bool(shutil.which('ffprobe')),
            'torch_2_4_1':torch.__version__.split('+')[0]=='2.4.1'}
    for package,version in [('numpy','1.26.4'),('scipy','1.14.1'),('diffusers','0.35.2'),
                            ('transformers','4.51.3')]:
        checks[package+'_'+version]=importlib.metadata.version(package)==version
    if not cpu:
        checks['cuda_available']=torch.cuda.is_available()
        try:
            import flash_attn
            checks['flash_attention_2_7_4']=flash_attn.__version__=='2.7.4.post1'
        except ImportError:
            checks['flash_attention_2_7_4']=False
    print(json.dumps({'checks':checks,'passed':all(checks.values()),
        'github_cli_available':bool(shutil.which('gh')),
        'note':'Public demo downloads need no login. Private repositories can use authenticated GitHub CLI.'},indent=2))
    if not all(checks.values()):
        raise RuntimeError('Environment check failed. Run bash scripts/setup.sh '+('--cpu' if cpu else '--gpu'))


def generate(args):
    config_path=Path(args.config) if args.config else ROOT/'configs'/f'{args.demo}.json'
    config=json.loads(config_path.read_text())
    if 'continuation' in config:
        raise ValueError('This is a continuation configuration. Use scripts/continue_joint.py --config PATH --out OUTPUT, not vts.py generate.')
    if config.get('method') == 'joint_gradtts_reference_v1':
        raise ValueError('This is a speech/reference configuration. Use scripts/generate_speech_reference.py --config PATH --out OUTPUT.')
    if 'reference' in config:
        raise ValueError('This is a reference-image configuration. Use scripts/generate_reference.py --config PATH --out OUTPUT, not vts.py generate.')
    from videosthatsound.gray_time_wan_native import run, validate_config
    if args.visual_prompt:
        if 'video_temporal_window' in config:
            raise ValueError('--visual-prompt cannot override a windowed run; edit video_temporal_window.prompts explicitly.')
        config['prompt']['image']=args.visual_prompt
    if args.audio_prompt:config['prompt']['audio']=args.audio_prompt
    if args.seed is not None:config['seed']=args.seed
    if args.audio_seed is not None:config['audio_noise_seed']=args.audio_seed
    layout,columns=validate_config(config)
    if args.drop_first+args.drop_last>=config['frames']:
        raise ValueError('Trimming must retain at least one native frame')
    if args.validate_only:
        print(json.dumps({'valid':True,'generated_frames':config['frames'],
                          'seconds':float(layout.duration),'spectral_columns':columns},indent=2))
        return
    doctor(cpu=False)
    out=new_output(args.out or f'outputs/{args.demo}-new')
    print('Generating both native states from noise, with feedback during denoising.',flush=True)
    run(config,out/'native')
    print('Exporting the retained HQ frames and decoding their soundtrack.',flush=True)
    # The sampler's process-wide audit hook intentionally blocks reads from
    # unrelated outputs. Export in a fresh process, retaining that strict guard.
    subprocess.run([sys.executable,str(ROOT/'vts.py'),'export-hq',
                    '--source',str(out/'native'),'--out',str(out/'result'),
                    '--drop-first',str(args.drop_first),'--drop-last',str(args.drop_last)],check=True)
    print(f"Ready: {out/'result/video.mp4'}",flush=True)


def fetch_asset(asset,metadata):
    destination=ROOT/'.cache'/'demo-assets'/asset['filename']
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.is_file() and destination.stat().st_size==asset['bytes'] and sha(destination)==asset['sha256']:
        return destination
    print(f"Downloading {asset['filename']} from the GitHub release.",flush=True)
    partial=destination.with_name(destination.name+'.part')
    try:
        request=urllib.request.Request(asset['url'],headers={'User-Agent':'Videos-That-Sound/1.0'})
        with urllib.request.urlopen(request,timeout=60) as response,partial.open('wb') as output:
            shutil.copyfileobj(response,output,length=1024*1024)
        if partial.stat().st_size!=asset['bytes'] or sha(partial)!=asset['sha256']:
            raise ValueError(f'Download checksum mismatch: {partial}')
        partial.replace(destination)
    except (urllib.error.URLError,TimeoutError) as error:
        partial.unlink(missing_ok=True)
        if not shutil.which('gh'):
            raise RuntimeError('Could not download the release asset. Check the connection. For a private repository, install GitHub CLI and run gh auth login with repository access.') from error
        print('Trying authenticated GitHub CLI access.',flush=True)
        subprocess.run(['gh','release','download',metadata['release_tag'],'--repo',metadata['repository'],
                        '--pattern',asset['filename'],'--dir',str(destination.parent),'--clobber'],check=True)
    if destination.stat().st_size!=asset['bytes'] or sha(destination)!=asset['sha256']:
        raise ValueError(f'Download checksum mismatch: {destination}')
    return destination


def reconstruct(sequence,out):
    from videosthatsound.gray_time_hq import decode_hq_audio,write_hq_audio
    from PIL import Image
    import numpy as np
    decoded=decode_hq_audio(sequence)
    report=write_hq_audio(out,decoded)
    Image.fromarray(np.rint(np.clip(decoded['spectrum'],0,1)*255).astype('uint8')).save(out/'spectrogram.png')
    return decoded,report


def decode_demo(args):
    import numpy as np
    from videosthatsound.color_frames import read_canonical_pixels
    from scripts.download_models import download
    metadata=json.loads((ROOT/'demos/canonical-assets.json').read_text())
    demo=metadata['demos'][args.demo]
    out=new_output(args.out or f'outputs/{args.demo}-decoded')
    download('vocoder')
    archive=fetch_asset(demo['video'],metadata)
    timeline=fetch_asset(demo['timeline'],metadata)
    source=out/'input'
    frames=source/'frames'
    frames.mkdir(parents=True)
    shutil.copyfile(timeline,source/'timeline.json')
    print('Extracting the lossless video stream only; the archived audio is not a decoder input.',flush=True)
    subprocess.run(['ffmpeg','-v','error','-nostdin','-n','-i',str(archive),
                    '-map','0:v:0','-an','-vsync','0','-pix_fmt','rgb48be',
                    '-start_number','0',str(frames/'%04d.png')],check=True)
    digest=hashlib.sha256()
    paths=sorted(frames.glob('*.png'))
    if len(paths)!=demo['expected']['frames']:raise ValueError('Extracted frame count differs from the release manifest.')
    for path in paths:digest.update(read_canonical_pixels(path).astype('<u2',copy=False).tobytes())
    if digest.hexdigest()!=demo['expected']['rgb48le_sha256']:
        raise ValueError('Extracted grayscale pixels differ from the canonical release.')
    decoded,report=reconstruct(source,out/'decoded')
    # Read the reference audio only AFTER independent synthesis from PNG pixels.
    reference_bytes=subprocess.check_output(['ffmpeg','-v','error','-i',str(archive),
                                            '-map','0:a:0','-f','f32le','pipe:1'])
    reference=np.frombuffer(reference_bytes,dtype='<f4')
    actual=decoded['audio'].astype('<f4',copy=False)
    if actual.shape!=reference.shape:raise ValueError('Decoded waveform duration differs from the archive.')
    difference=actual.astype(np.float64)-reference
    maximum=float(np.abs(difference).max())
    verification={'canonical_pixel_stream_sha256':digest.hexdigest(),'pixels_bitexact':True,
        'frame_count':len(paths),'sample_count':len(actual),'reference_read_after_reconstruction':True,
        'raw_waveform_sha256':hashlib.sha256(decoded['raw'].astype('<f4').tobytes()).hexdigest(),
        'playback_waveform_sha256':hashlib.sha256(actual.tobytes()).hexdigest(),
        'waveform_bitexact':bool(np.array_equal(actual,reference)),
        'max_absolute_waveform_error':maximum,'waveform_rmse':float(np.sqrt(np.mean(difference**2))),
        'numerical_tolerance':1e-5,'within_numerical_tolerance':maximum<=1e-5,
        'note':'CPU kernels may differ across hardware. Pixel equality is exact; numerical tolerance is reported separately.'}
    (out/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    if maximum>1e-5:raise ArithmeticError('Pixel recovery passed, but waveform tolerance failed. See verification.json.')
    subprocess.run(['ffmpeg','-v','error','-nostdin','-n','-i',str(archive),'-i',str(out/'decoded/audio.wav'),
                    '-map','0:v:0','-map','1:a:0','-c:v','libx264','-preset','veryfast','-crf','18',
                    '-pix_fmt','yuv420p','-c:a','aac','-b:a','192k','-movflags','+faststart',
                    '-threads','2',str(out/'redecoded.mp4')],check=True)
    print(json.dumps({'sound':str(out/'decoded/audio.wav'),'video':str(out/'redecoded.mp4'),
                      'verification':verification},indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('doctor',help='Check the pinned environment and tools.')
    p.add_argument('--cpu',action='store_true')
    p=sub.add_parser('download-models',help='Download and verify pinned pretrained weights and Wan source.')
    p.add_argument('--only',choices=['all','vocoder','wan'],default='all')
    p=sub.add_parser('generate',help='Generate a new joint video and its frame-derived soundtrack.')
    p.add_argument('--demo',choices=['tiger','train','dog','wave'],default='tiger')
    p.add_argument('--config',type=Path,help='Use a custom JSON config instead of a bundled demo.')
    p.add_argument('--out',help='New output directory; default outputs/DEMO-new.')
    p.add_argument('--visual-prompt');p.add_argument('--audio-prompt')
    p.add_argument('--seed',type=int);p.add_argument('--audio-seed',type=int)
    p.add_argument('--drop-first',type=nonnegative_int,default=1,help='HQ export trims one flawed opening frame by default.')
    p.add_argument('--drop-last',type=nonnegative_int,default=0,help='HQ export trims this many ending frames, then decodes fresh audio.')
    p.add_argument('--validate-only',action='store_true',help='Check the config without loading weights.')
    p=sub.add_parser('decode-demo',help='Reconstruct a released demo from lossless frame pixels; CPU works.')
    p.add_argument('demo',choices=['tiger','train','dog','wave'])
    p.add_argument('--out',help='New output directory; default outputs/NAME-decoded.')
    p=sub.add_parser('decode',help='Decode a generated HQ frames/ + timeline.json directory.')
    p.add_argument('--sequence',type=Path,required=True);p.add_argument('--out',required=True)
    p=sub.add_parser('export-hq',help='Export HQ grayscale frames from a completed native generation.')
    p.add_argument('--source',type=Path,required=True);p.add_argument('--out',required=True)
    p.add_argument('--drop-first',type=nonnegative_int,default=1)
    p.add_argument('--drop-last',type=nonnegative_int,default=0,help='Trim ending frames before decoding fresh audio.')
    args=parser.parse_args()
    if args.command=='doctor':doctor(args.cpu)
    elif args.command=='download-models':
        from scripts.download_models import download
        download(args.only)
    elif args.command=='generate':generate(args)
    elif args.command=='decode-demo':decode_demo(args)
    elif args.command=='decode':
        out=new_output(args.out)
        reconstruct(args.sequence.resolve(),out)
        print(f"Ready: {out/'audio.wav'}")
    elif args.command=='export-hq':
        from videosthatsound.gray_time_hq import export_hq_gray_time
        out=new_output(args.out)
        export_hq_gray_time(args.source.resolve(),out,drop_first=args.drop_first,drop_last=args.drop_last)
        print(f"Ready: {out/'video.mp4'}")


if __name__=='__main__':
    try:
        main()
    except subprocess.CalledProcessError as error:
        tool=Path(str(error.cmd[0])).name if isinstance(error.cmd,(list,tuple)) else 'command'
        hint=' Check gh auth status and confirm your account has repository access.' if tool=='gh' else ' See the command output above for details.'
        raise SystemExit(f'Error: {tool} exited with status {error.returncode}.{hint}') from None
    except (ValueError,RuntimeError,FileNotFoundError,FileExistsError,ArithmeticError) as error:
        raise SystemExit(f'Error: {error}') from error
