
from scripts.dataset.latent_dataset import WorldForgeLatentDataset
from scripts.dataset.grouped_action_adapter import (
    WorldForgeGroupedActionAdapter
)


class WorldForgeCombinedDataset:

    def __init__(self, latent_root, mapping_file):
        self.latent_dataset = WorldForgeLatentDataset(
            latent_root, mapping_file
        )
        self.action_dataset = WorldForgeGroupedActionAdapter(
            mapping_file
        )

        if len(self.latent_dataset) != len(self.action_dataset):
            raise ValueError("Dataset lengths do not match")

    def __len__(self):
        return len(self.latent_dataset)

    def __getitem__(self, index):
        latent_sample = self.latent_dataset[index]
        action_sample = self.action_dataset[index]

        if latent_sample["video_name"] != action_sample["meta"]["video_name"]:
            raise ValueError("Video alignment mismatch")

        if latent_sample["window_id"] != action_sample["meta"]["window_id"]:
            raise ValueError("Window alignment mismatch")

        latent = latent_sample["latent"]

        if latent.ndim == 5 and latent.shape[0] == 1:
            latent = latent.squeeze(0)

        return {
            "latent": latent,
            "action_features": action_sample["action_features"],
            "action_valid_mask": action_sample["action_valid_mask"],
            "padding_mask": action_sample["padding_mask"],
            "meta": action_sample["meta"]
        }


def worldforge_collate_fn(samples):
    import torch

    return {
        "latent": torch.stack([s["latent"] for s in samples]),
        "action_features": torch.stack(
            [s["action_features"] for s in samples]
        ),
        "action_valid_mask": torch.stack(
            [s["action_valid_mask"] for s in samples]
        ),
        "padding_mask": torch.stack(
            [s["padding_mask"] for s in samples]
        ),
        "meta": [s["meta"] for s in samples]
    }
