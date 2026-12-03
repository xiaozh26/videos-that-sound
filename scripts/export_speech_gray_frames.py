"""Export a completed native joint speech/video run as physical gray frames."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.verification_paths import repository_path
from videosthatsound.speech_gray_hq import export_speech_hq


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    source = repository_path(args.source, must_exist=True)
    out = repository_path(args.out)
    report = export_speech_hq(source, out)
    print(json.dumps({'output': str(out), 'frames': report['layout']['frames'],
        'seconds': report['layout']['duration_seconds'], 'quality_approved': False}), flush=True)


if __name__ == '__main__':
    main()
