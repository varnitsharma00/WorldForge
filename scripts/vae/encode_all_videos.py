import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
DATASET = Path("data/raw/minecraft/sample-10")
OUTPUT = Path("data/processed/latents")

videos = sorted(DATASET.glob("*.mp4"))

if len(videos) != 10:
    raise RuntimeError(f"Expected 10 videos, found {len(videos)}")

for index, video in enumerate(videos, start=1):
    output_folder = OUTPUT / video.stem
    output_folder.mkdir(parents=True, exist_ok=True)

    print(f"\nVIDEO {index}/10: {video.name}", flush=True)

    command = [
        sys.executable,
        str(PROJECT / "scripts/vae/encode_video.py"),
        "--input", str(video),
        "--output-dir", str(output_folder),
        "--window-size", "17",
        "--stride", "16",
        "--fp16"
    ]

    result = subprocess.run(command, cwd=PROJECT)

    if result.returncode != 0:
        raise RuntimeError(f"Encoding failed: {video.name}")

print("ALL 10 VIDEOS PROCESSED!")