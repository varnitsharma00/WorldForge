from pathlib import Path

import torch

from scripts.dataset.latent_dataset import WorldForgeLatentDataset
from scripts.dataset.grouped_action_adapter import (
    WorldForgeGroupedActionAdapter,
)
from scripts.dataset.action_feature_preprocessor import (
    WorldForgeActionFeaturePreprocessor,
)


class WorldForgeCombinedDataset:
    """Align latent windows with preprocessed grouped action features."""

    def __init__(self, latent_root, mapping_file, stats_file=None):
        self.latent_dataset = WorldForgeLatentDataset(
            latent_root, mapping_file
        )
        self.action_dataset = WorldForgeGroupedActionAdapter(
            mapping_file
        )

        if len(self.latent_dataset) != len(self.action_dataset):
            raise ValueError("Dataset lengths do not match")

        if stats_file is None:
            stats_file = (
                Path(__file__).resolve().parents[2]
                / "data"
                / "processed"
                / "action_feature_stats.json"
            )

        self.preprocessor = WorldForgeActionFeaturePreprocessor(
            stats_file
        )

    def __len__(self):
        return len(self.latent_dataset)

    def __getitem__(self, index):
        latent_sample = self.latent_dataset[index]
        action_sample = self.action_dataset[index]
        meta = action_sample["meta"]

        if latent_sample["video_name"] != meta["video_name"]:
            raise ValueError("Video alignment mismatch")

        if latent_sample["window_id"] != meta["window_id"]:
            raise ValueError("Window alignment mismatch")

        latent = latent_sample["latent"]

        if latent.ndim == 5 and latent.shape[0] == 1:
            latent = latent.squeeze(0)

        if tuple(latent.shape) != (16, 5, 32, 32):
            raise ValueError(
                f"Expected latent [16,5,32,32], got {tuple(latent.shape)}"
            )

        raw_features = action_sample["action_features"]
        valid_mask = action_sample["action_valid_mask"]
        padding_mask = action_sample["padding_mask"]
        camera_valid_mask = action_sample["camera_valid_mask"]

        processed_features = self.preprocessor(
            raw_features,
            valid_mask,
            camera_valid_mask,
        )

        if tuple(processed_features.shape) != (4, 18):
            raise ValueError(
                f"Expected processed actions [4,18], "
                f"got {tuple(processed_features.shape)}"
            )

        return {
            "latent": latent,
            "raw_action_features": raw_features,
            "action_features": processed_features,
            "action_valid_mask": valid_mask,
            "padding_mask": padding_mask,
            "camera_valid_mask": camera_valid_mask,
            "meta": meta,
        }


def worldforge_collate_fn(samples):
    return {
        "latent": torch.stack([s["latent"] for s in samples]),
        "raw_action_features": torch.stack(
            [s["raw_action_features"] for s in samples]
        ),
        "action_features": torch.stack(
            [s["action_features"] for s in samples]
        ),
        "action_valid_mask": torch.stack(
            [s["action_valid_mask"] for s in samples]
        ),
        "padding_mask": torch.stack(
            [s["padding_mask"] for s in samples]
        ),
        "camera_valid_mask": torch.stack([
            s.get(
                "camera_valid_mask",
                torch.zeros_like(
                    s["action_valid_mask"], dtype=torch.bool
                ),
            )
            for s in samples
        ]),
        "meta": [s["meta"] for s in samples],
    }
