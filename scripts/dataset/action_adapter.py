from pathlib import Path
import json
import torch


class WorldForgeActionAdapter:
    """
    Loads original action sequences aligned with latent windows.
    Does not convert raw actions into DiT action IDs.
    """

    def __init__(self, mapping_file):
        mapping_file = Path(mapping_file)
        self.records = [
            json.loads(line)
            for line in mapping_file.read_text().splitlines()
            if line.strip()
        ]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        entries = record["aligned_actions"]

        actions = []
        action_valid_mask = []
        padding_mask = []

        for entry in entries:
            action = entry["action"]

            action_valid_mask.append(action is not None)
            padding_mask.append(entry["is_padding"])

            if action is None:
                actions.append([0.0] * 10)
            else:
                actions.append([
                    float(action["ws"]),
                    float(action["ad"]),
                    float(action["scs"]),
                    float(action["pre_pitch"]),
                    float(action["pre_yaw"]),
                    float(action["pitch_delta"]),
                    float(action["yaw_delta"]),
                    float(action["pos_x"]),
                    float(action["pos_y"]),
                    float(action["pos_z"]),
                ])

        return {
            "actions": torch.tensor(actions, dtype=torch.float32),
            "action_valid_mask": torch.tensor(
                action_valid_mask, dtype=torch.bool
            ),
            "padding_mask": torch.tensor(
                padding_mask, dtype=torch.bool
            ),
            "video_name": record["video_name"],
            "window_id": record["window_id"],
            "frame_indices": record["input_frame_indices"],
        }
