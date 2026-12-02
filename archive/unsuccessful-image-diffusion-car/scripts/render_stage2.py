"""Encode generated frames with their recovered soundtrack; export fps repeats frames."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def render(path):
    record = json.loads(path.read_text())
    folder, timing = path.parent, record["timeline"]
    output = folder / "video.mp4"
    if output.exists():
        probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(output)], capture_output=True, text=True)
        if probe.returncode == 0 and abs(float(json.loads(probe.stdout)["format"]["duration"]) - timing["duration_seconds"]) < .02:
            return
    temporary = folder / "video.rendering.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-nostdin", "-y", "-framerate",
        f"{timing['fps_numerator']}/{timing['fps_denominator']}",
        "-i", str(folder / "display/%04d.png"), "-i", str(folder / "audio.wav"),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-threads", "2", "-r", "25", "-c:a", "aac", "-b:a", "128k",
        "-t", str(timing["duration_seconds"]), "-movflags", "+faststart", str(temporary),
    ], check=True)
    temporary.replace(output)
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "outputs/stage2")
    args = parser.parse_args()
    if not args.runs.resolve().is_relative_to(ROOT):
        parser.error("Outputs must stay inside project")
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(render, sorted(args.runs.glob("*/*/manifest.json"))))


if __name__ == "__main__":
    main()
