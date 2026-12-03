#!/usr/bin/env python3
"""Recover a released train comparison from lossless frame pixels on CPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def checked_asset(path, record):
    if path.stat().st_size != record['bytes'] or sha(path) != record['sha256']:
        raise ValueError('Asset differs from its pinned size/hash: '+str(path))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('demo', choices=['025','050','075','joint-train'])
    parser.add_argument('--out', help='New directory inside this checkout')
    parser.add_argument('--local-archive', type=Path, help='Use an existing MKV; pinned hash is still required')
    parser.add_argument('--local-timeline', type=Path, help='Use existing decoder metadata; pinned hash is still required')
    args = parser.parse_args()
    from vts import fetch_asset, new_output
    from scripts.download_models import download
    from scripts.verification_paths import repository_path
    from videosthatsound.color_frames import read_canonical_pixels
    from videosthatsound.gray_time_hq import decode_hq_audio, write_hq_audio
    import numpy as np

    catalog_path = ROOT/('demos/canonical-assets.json' if args.demo=='joint-train' else 'demos/baselines/canonical-assets.json')
    catalog = json.loads(catalog_path.read_text())
    entry = catalog['demos']['train' if args.demo=='joint-train' else args.demo]
    out = new_output(args.out or ('outputs/baselines/joint-train' if args.demo=='joint-train' else f'outputs/baselines/decoded-{args.demo}'))
    download('vocoder')
    archive = (repository_path(args.local_archive, must_exist=True) if args.local_archive else fetch_asset(entry['video'], catalog))
    checked_asset(archive, entry['video'])
    if args.local_timeline:
        timeline = repository_path(args.local_timeline, must_exist=True)
    elif entry['timeline'].get('path'):
        timeline = repository_path(entry['timeline']['path'], must_exist=True)
    else:
        timeline = fetch_asset(entry['timeline'], catalog)
    checked_asset(timeline, entry['timeline'])
    frames = out/'frames'; frames.mkdir(parents=True)
    shutil.copyfile(timeline, out/'timeline.json')
    print('Extracting only video pixels. The archived audio is not a decoder input.', flush=True)
    subprocess.run(['ffmpeg','-v','error','-nostdin','-n','-i',str(archive),'-map','0:v:0',
        '-an','-sn','-dn','-vsync','0','-pix_fmt','rgb48be','-start_number','0',str(frames/'%04d.png')], check=True)
    paths = sorted(frames.glob('*.png')); digest = hashlib.sha256(); entries=[]
    if len(paths) != entry['expected']['frames']:
        raise ValueError('Wrong extracted frame count')
    for path in paths:
        digest.update(read_canonical_pixels(path).astype('<u2', copy=False).tobytes())
        entries.append({'path':str(path.relative_to(out)),'sha256':sha(path)})
    if digest.hexdigest() != entry['expected']['rgb48le_sha256']:
        raise ValueError('Extracted pixels differ from the pinned release')
    decoded = decode_hq_audio(out)
    audio_report = write_hq_audio(out, decoded)
    # Only now read archived PCM as evidence, after complete PNG-only synthesis.
    reference_bytes = subprocess.check_output(['ffmpeg','-v','error','-i',str(archive),'-map','0:a:0','-f','f32le','pipe:1'])
    reference = np.frombuffer(reference_bytes,dtype='<f4'); actual=decoded['audio']
    if actual.shape != reference.shape or len(actual) != entry['expected']['audio_samples']:
        raise ValueError('Unexpected decoded duration')
    error = actual.astype(np.float64)-reference.astype(np.float64)
    raw_hash = hashlib.sha256(decoded['raw'].astype('<f4').tobytes()).hexdigest()
    playback_hash = hashlib.sha256(actual.astype('<f4').tobytes()).hexdigest()
    proof = {'pixels_bitexact':True,'pixel_stream_sha256':digest.hexdigest(),
        'raw_waveform_sha256':raw_hash,'playback_waveform_sha256':playback_hash,
        'raw_waveform_matches_pinned_hash':raw_hash==entry['expected']['raw_audio_f32le_sha256'],
        'playback_waveform_matches_pinned_hash':playback_hash==entry['expected']['playback_audio_f32le_sha256'],
        'waveform_bitexact':bool(np.array_equal(actual,reference)),
        'maximum_waveform_error':float(np.abs(error).max()),'waveform_rmse':float(np.sqrt(np.mean(error**2))),
        'numerical_tolerance':1e-5,'within_numerical_tolerance':bool(np.abs(error).max()<=1e-5),
        'archive_audio_read_after_pixel_only_synthesis':True,'gpu_used':False,
        'note':'Pixels must match exactly; small CPU-kernel waveform differences are reported separately.'}
    (out/'verification.json').write_text(json.dumps(proof,indent=2)+'\n')
    if not proof['within_numerical_tolerance']:
        raise ArithmeticError('Waveform recovery exceeded the documented tolerance')
    os.link(archive, out/'video_exact.mkv')
    if args.demo=='joint-train':
        # Preserve the existing joint display movie, while its audio is verified above.
        shutil.copyfile(ROOT/'demos/train.mp4', out/'video.mp4')
    else:
        subprocess.run(['ffmpeg','-v','error','-nostdin','-n','-i',str(archive),'-i',str(out/'audio.wav'),
            '-map','0:v:0','-map','1:a:0','-c:v','libx264','-preset','veryfast','-crf','18',
            '-pix_fmt','yuv420p','-c:a','aac','-b:a','192k','-threads','2','-movflags','+faststart',str(out/'video.mp4')],check=True)
    manifest={'method':'Release video pixels extracted, then fixed HQ PNG-only decoding',
        'canonical_release_verified':True,'layout':decoded['layout'].metadata(),'canonical_pngs':entries,
        'provenance':{'source_sequence':None,'kind':'verified_canonical_release_archive',
            'release_tag':catalog['release_tag'],'archive_sha256':sha(archive),'catalog_sha256':sha(catalog_path)},
        'audio':audio_report,'verification':proof,'quality_approved':False}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'sequence':str(out),'video':str(out/'video.mp4'),'verification':proof},indent=2),flush=True)


if __name__=='__main__':
    main()
