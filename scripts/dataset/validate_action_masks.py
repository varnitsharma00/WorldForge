
import sys
from pathlib import Path
import torch

# Add repository root to Python import path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.dataset.grouped_action_adapter import (
    WorldForgeGroupedActionAdapter
)

mapping_file = ROOT / "data/processed/latent_action_mapping.jsonl"

adapter = WorldForgeGroupedActionAdapter(mapping_file)

total_windows = 0
total_groups = 0
padded_groups = 0
valid_groups = 0
errors = []

for i in range(len(adapter)):
    try:
        sample = adapter[i]

        features = sample["action_features"]
        valid_mask = sample["action_valid_mask"]
        padding_mask = sample["padding_mask"]

        assert features.shape == (4, 10)
        assert valid_mask.shape == (4,)
        assert padding_mask.shape == (4,)
        assert torch.isfinite(features).all()

        for group_idx in range(4):
            start, end = adapter.GROUPS[group_idx]

            entries = sample["meta"]["original_actions"][start:end + 1]

            real_actions = [
                entry for entry in entries
                if entry["action"] is not None
            ]

            has_padding = any(
                entry["is_padding"] for entry in entries
            )

            assert len(real_actions) > 0
            assert valid_mask[group_idx].item()
            assert padding_mask[group_idx].item() == has_padding

            valid_groups += 1
            total_groups += 1

            if has_padding:
                padded_groups += 1

        total_windows += 1

    except Exception as e:
        errors.append((i, str(e)))

print("========== MASK VALIDATION ==========")
print("Total windows:", total_windows)
print("Total action groups:", total_groups)
print("Valid groups:", valid_groups)
print("Groups containing padding:", padded_groups)
print("Validation errors:", len(errors))

if errors:
    print("\nFirst errors:")
    for error in errors[:5]:
        print(error)

if not errors and total_windows == 1250:
    print("\nACTION MASK VALIDATION: PASSED!")
else:
    print("\nACTION MASK VALIDATION: FAILED!")
