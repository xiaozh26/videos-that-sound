#!/usr/bin/env python3
"""Download a registered lossless color demo and reconstruct its sound on CPU."""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.color.decode_lossless import decode_lossless, SCHEMA, SPEECH_SCHEMA
from scripts.color.export_native_color import output_path, sha
from vts import fetch_asset


def ensure_environment_vocoder():
    """Reuse verified weights without rewriting an existing model manifest."""
    lock = json.loads((ROOT / 'models.lock.json').read_text())['models']['auffusion']
    destination = ROOT / 'models/auffusion'
    selected = {name: entry for name, entry in lock['files'].items()
                if name.startswith('vocoder/') or name == 'README.md'}
    manifest = destination / lock['manifest_name']
    if (manifest.is_file() and all((destination/name).is_file()
            and (destination/name).stat().st_size == entry['bytes']
            and sha(destination/name) == entry['sha256'] for name,entry in selected.items())):
        return
    from scripts.download_models import download
    download('vocoder')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo', required=True)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    metadata = json.loads((ROOT / 'demos/color/canonical-assets.json').read_text())
    if args.demo not in metadata['demos']:
        parser.error('Choose a registered demo: ' + ', '.join(metadata['demos']))
    demo = metadata['demos'][args.demo]
    out = output_path(args.out or ROOT / 'outputs' / (args.demo + '-color-decoded'))
    if out.exists():
        raise FileExistsError(out)
    archive = fetch_asset(demo['video'], metadata)
    timeline = fetch_asset(demo['timeline'], metadata)
    schema = json.loads(timeline.read_text()).get('schema')
    if schema == SCHEMA:
        ensure_environment_vocoder()
    elif schema == SPEECH_SCHEMA:
        # Speech weights have a different mel grid and sample rate. Do not
        # silently use the environmental vocoder or download a speech generator.
        from scripts.color.export_native_color_speech import ensure_speech_vocoder
        ensure_speech_vocoder()
    else:
        raise ValueError('Unknown release color schema')
    report = decode_lossless(archive, timeline, out, expected=demo['expected'],
                             compare_archive_audio=True)
    print(json.dumps({'video': str(out / 'redecoded.mp4'),
                      'sound': str(out / 'decoded/audio.wav'), 'verification': report}, indent=2))


if __name__ == '__main__':
    main()
