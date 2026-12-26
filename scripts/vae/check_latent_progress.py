import json
from pathlib import Path
from collections import defaultdict

MAPPING_FILE = Path("data/processed/latent_action_mapping.jsonl")
LATENT_DIR = Path("data/processed/latents")

if not MAPPING_FILE.exists():
    raise FileNotFoundError(f"Mapping file not found: {MAPPING_FILE}")

progress = defaultdict(lambda: {"complete": 0, "missing": 0})
total = 0
complete = 0
missing = 0

with open(MAPPING_FILE, "r") as file:
    for line in file:
        window = json.loads(line)

        video = window["video_name"]
        window_id = window["window_id"]

        folder = LATENT_DIR / video
        tensor_file = folder / f"{window_id}.pt"
        metadata_file = folder / f"{window_id}.json"

        total += 1

        if tensor_file.exists() and metadata_file.exists():
            complete += 1
            progress[video]["complete"] += 1
        else:
            missing += 1
            progress[video]["missing"] += 1

print("\nLATENT DATASET PROGRESS")
print("-" * 45)

for video in sorted(progress):
    print(
        f"{video}: "
        f"{progress[video]['complete']} complete, "
        f"{progress[video]['missing']} missing"
    )

print("-" * 45)
print("Total expected windows:", total)
print("Complete windows:", complete)
print("Missing windows:", missing)

if missing == 0:
    print("STATUS: All latent windows are present.")
else:
    print("STATUS: Latent generation is still incomplete.")