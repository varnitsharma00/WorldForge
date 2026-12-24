
from pathlib import Path
import json


class WorldForgeLatentDataset:

    def __init__(self, latent_root, mapping_file):
        self.latent_root = Path(latent_root)

        mapping_path = Path(mapping_file)

        self.records = [
            json.loads(line)
            for line in mapping_path.read_text().splitlines()
            if line.strip()
        ]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        import torch

        record = self.records[index]

        video = record["video_name"]
        window = record["window_id"]

        latent_path = (
            self.latent_root / video / f"{window}.pt"
        )

        latent = torch.load(
            latent_path,
            map_location="cpu",
            weights_only=True
        )

        return {
            "latent": latent,
            "video_name": video,
            "window_id": window,
            "frame_indices": record["input_frame_indices"],
            "actions": record["aligned_actions"]
        }


if __name__ == "__main__":
    print("WorldForge Latent Dataset Loader")
    print("Loader imported successfully!")
