import json
import torch
from pathlib import Path

ROOT = Path("data/processed/latents")
MAPPING = Path("data/processed/latent_action_mapping.jsonl")

manifest = [json.loads(line) for line in MAPPING.read_text().splitlines() if line.strip()]

complete = 0
missing = []
invalid = []

for item in manifest:
    folder = ROOT / item["video_name"]
    if "window_id" in item:
        name = str(item["window_id"])
    else:
        name = f"window_{item['window_index']:03d}"

    pt_file = folder / f"{name}.pt"
    json_file = folder / f"{name}.json"

    if not pt_file.exists() or not json_file.exists():
        missing.append(f"{item['video_name']}/{name}")
        continue

    try:
        latent = torch.load(pt_file, map_location="cpu", weights_only=True)
        metadata = json.loads(json_file.read_text())

        if list(latent.shape) != [1, 16, 5, 32, 32]:
            raise ValueError("Incorrect latent shape")

        if not torch.isfinite(latent).all():
            raise ValueError("Non-finite latent values")

        if metadata.get("normalized") is not True:
            raise ValueError("Latent is not marked normalized")

        complete += 1

    except Exception as error:
        invalid.append(f"{item['video_name']}/{name}: {error}")

print("Expected windows:", len(manifest))
print("Valid windows:", complete)
print("Missing windows:", len(missing))
print("Invalid windows:", len(invalid))
print("First missing:", missing[:5])
print("First invalid:", invalid[:5])

if complete == len(manifest) and not missing and not invalid:
    print("LATENT DATASET VALIDATION PASSED!")
else:
    print("LATENT DATASET IS INCOMPLETE.")
