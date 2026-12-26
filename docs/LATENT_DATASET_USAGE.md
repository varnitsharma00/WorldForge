# WorldForge Latent Dataset Loader

## Overview

The `WorldForgeLatentDataset` class loads pre-generated Wan 2.1 VAE latent tensors and their corresponding action metadata.

## File

`scripts/dataset/latent_dataset.py`

## Usage

```python
from scripts.dataset.latent_dataset import WorldForgeLatentDataset

dataset = WorldForgeLatentDataset(
    latent_root="data/processed/latents",
    mapping_file="data/processed/latent_action_mapping.jsonl"
)

sample = dataset[0]

latent = sample["latent"]
actions = sample["actions"]

print("Dataset length:", len(dataset))
print("Latent shape:", latent.shape)
print("Video:", sample["video_name"])
print("Window:", sample["window_id"])
print("Action entries:", len(actions))
```

## Expected latent shape

`[1, 16, 5, 32, 32]`

## Returned information

- `latent`: Normalized VAE latent tensor.
- `video_name`: Source video name.
- `window_id`: Latent window identifier.
- `frame_indices`: Original video frame indices.
- `actions`: Corresponding action metadata for the 17 input frames.

## Validation

- Total latent windows: 1,250.
- Videos: 10.
- Windows per video: 125.
- Action synchronization errors: 0.
- Expected action entries per window: 17.

**Note:** The action metadata retains the original dataset fields. DiT-specific action encoding must be agreed upon with Member 2.