"""Fetch only the pinned model files needed by the current pipeline."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(16*1024*1024), b''):
            result.update(block)
    return result.hexdigest()


def download(which='all'):
    from huggingface_hub import snapshot_download
    lock = json.loads((ROOT/'models.lock.json').read_text())
    if which not in ('all', 'vocoder', 'wan'):
        raise ValueError('Choose all, vocoder, or wan')
    selected = (['auffusion'] if which == 'vocoder' else
                ['wan22_ti2v5b'] if which == 'wan' else list(lock['models']))
    for name in selected:
        model = lock['models'][name]
        files = {k:v for k,v in model['files'].items()
                 if which != 'vocoder' or k.startswith('vocoder/') or k == 'README.md'}
        destination = ROOT/'models'/name
        valid = all((destination/k).is_file() and (destination/k).stat().st_size == v['bytes']
                    and digest(destination/k) == v['sha256'] for k,v in files.items())
        if not valid:
            print(f"Downloading {name} at {model['revision']} ({sum(v['bytes'] for v in files.values())/1e9:.2f} GB)",flush=True)
            snapshot_download(repo_id=model['repo'],revision=model['revision'],
                              allow_patterns=list(files),local_dir=destination,max_workers=4)
        for filename, record in files.items():
            path = destination/filename
            if path.stat().st_size != record['bytes'] or digest(path) != record['sha256']:
                raise ValueError(f'Checksum mismatch: {path}. Remove that file and retry.')
        # A partial vocoder-only install is explicit; generation needs --all.
        manifest_path = destination/model['manifest_name']
        existing = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        combined = existing.get('files', {}) if existing.get('revision') == model['revision'] else {}
        combined.update(files)
        manifest_path.write_text(json.dumps({'repo':model['repo'],'revision':model['revision'],
                                            'files':combined},indent=2)+'\n')
        print(f'Verified {name}: {len(files)} files.',flush=True)
    if which in ('all', 'wan'):
        source = lock['wan_source']
        destination = ROOT/source['directory']
        if not destination.exists():
            destination.mkdir(parents=True)
            subprocess.run(['git','init',str(destination)],check=True)
            subprocess.run(['git','-C',str(destination),'remote','add','origin',source['url']],check=True)
        current = subprocess.run(['git','-C',str(destination),'rev-parse','HEAD'],
                                 capture_output=True,text=True)
        if current.returncode != 0:
            if not (destination/'.git').exists():
                raise ValueError('Incomplete Wan source directory. Move it aside, then retry download-models.')
            subprocess.run(['git','-C',str(destination),'fetch','--depth','1','origin',source['revision']],check=True)
            subprocess.run(['git','-C',str(destination),'checkout','--detach','FETCH_HEAD'],check=True)
        actual = subprocess.check_output(['git','-C',str(destination),'rev-parse','HEAD'],text=True).strip()
        if actual != source['revision']:
            raise ValueError('Wan source revision differs from models.lock.json; use a fresh third_party/Wan2.2 directory.')
        print('Verified pinned Wan source.',flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--only',choices=['all','vocoder','wan'],default='all')
    download(p.parse_args().only)
