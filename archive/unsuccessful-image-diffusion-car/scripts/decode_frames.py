"""Recover the legacy waveform from a new run's canonical PNGs and timeline."""
import argparse
from pathlib import Path

import soundfile as sf

from videosthatsound import ROOT
from videosthatsound.models import load_vocoder
from videosthatsound.video_audio import decode_selected_audio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    sequence, output = args.sequence.resolve(), args.output.resolve()
    if not sequence.is_relative_to(ROOT) or not output.is_relative_to(ROOT):
        parser.error("Keep the input and output inside this archive directory.")
    if output.exists():
        parser.error("Choose a new waveform output path.")
    waveform = decode_selected_audio(sequence, load_vocoder(args.device), args.device)
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output, waveform, 16000, subtype="FLOAT")
    print(output)


if __name__ == "__main__":
    main()
