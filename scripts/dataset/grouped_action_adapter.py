
from pathlib import Path
from collections import Counter
import json
import torch


class WorldForgeGroupedActionAdapter:
    """
    Groups 17 frame-level actions into 4 latent-transition actions.

    Proposed aggregation:
    - ws, ad, scs: mode
    - pitch_delta, yaw_delta: sum
    - pre_pitch, pre_yaw, pos_x, pos_y, pos_z: last valid value

    Original actions are preserved in metadata.
    """

    GROUPS = [(1, 4), (5, 8), (9, 12), (13, 16)]

    def __init__(self, mapping_file):
        self.records = [
            json.loads(line)
            for line in Path(mapping_file).read_text().splitlines()
            if line.strip()
        ]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        entries = record["aligned_actions"]

        action_vectors = []
        valid_masks = []
        padding_masks = []

        for start, end in self.GROUPS:
            selected = entries[start:end + 1]

            valid = [
                e["action"] for e in selected
                if e["action"] is not None
            ]

            padded = any(e["is_padding"] for e in selected)

            if not valid:
                raise ValueError(
                    f"No valid actions in group {start}-{end}"
                )

            ws = Counter(a["ws"] for a in valid).most_common(1)[0][0]
            ad = Counter(a["ad"] for a in valid).most_common(1)[0][0]
            scs = Counter(a["scs"] for a in valid).most_common(1)[0][0]

            last = valid[-1]

            pitch_delta = sum(float(a["pitch_delta"]) for a in valid)
            yaw_delta = sum(float(a["yaw_delta"]) for a in valid)

            vector = [
                float(ws),
                float(ad),
                float(scs),
                float(last["pre_pitch"]),
                float(last["pre_yaw"]),
                pitch_delta,
                yaw_delta,
                float(last["pos_x"]),
                float(last["pos_y"]),
                float(last["pos_z"]),
            ]

            action_vectors.append(vector)
            valid_masks.append(len(valid) > 0)
            padding_masks.append(padded)

        return {
            "action_features": torch.tensor(
                action_vectors, dtype=torch.float32
            ),
            "action_valid_mask": torch.tensor(
                valid_masks, dtype=torch.bool
            ),
            "padding_mask": torch.tensor(
                padding_masks, dtype=torch.bool
            ),
            "meta": {
                "video_name": record["video_name"],
                "window_id": record["window_id"],
                "frame_indices": record["input_frame_indices"],
                "original_actions": entries,
            }
        }
