from pathlib import Path
from collections import Counter
import json
import torch


class WorldForgeGroupedActionAdapter:
    """
    Groups 17 frame-level actions into 4 latent-transition actions.

    Aggregation:
    - ws, ad, scs: mode
    - pitch_delta, yaw_delta: sum
    - camera angles and position: last valid value

    camera_valid_mask is False if any real action in a group
    lacks pre_pitch or pre_yaw.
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

    @staticmethod
    def _position(action):
        if "pos" in action:
            pos = action["pos"]
            if not isinstance(pos, (list, tuple)) or len(pos) != 3:
                raise ValueError("Action 'pos' must contain exactly 3 values.")
            return [float(value) for value in pos]

        keys = ("pos_x", "pos_y", "pos_z")
        if all(key in action for key in keys):
            return [float(action[key]) for key in keys]

        raise ValueError(
            "Action must contain either 'pos' or pos_x, pos_y, pos_z."
        )

    def __getitem__(self, index):
        record = self.records[index]
        entries = record["aligned_actions"]

        action_vectors = []
        valid_masks = []
        padding_masks = []
        camera_valid_masks = []

        for start, end in self.GROUPS:
            selected = entries[start:end + 1]

            valid = [
                entry["action"] for entry in selected
                if entry["action"] is not None
            ]

            padded = any(
                entry.get("is_padding", False) for entry in selected
            )

            if not valid:
                raise ValueError(
                    f"No valid actions in group {start}-{end}"
                )

            ws = Counter(a["ws"] for a in valid).most_common(1)[0][0]
            ad = Counter(a["ad"] for a in valid).most_common(1)[0][0]
            scs = Counter(a["scs"] for a in valid).most_common(1)[0][0]

            last = valid[-1]

            # Camera data is usable only when every real action in
            # this transition group provides both camera-angle fields.
            camera_available = all(
                "pre_pitch" in action and "pre_yaw" in action
                for action in valid
            )

            if camera_available:
                pre_pitch = float(last["pre_pitch"])
                pre_yaw = float(last["pre_yaw"])
            else:
                # Neutral placeholders only. The validity mask prevents
                # these placeholders from being treated as real data.
                pre_pitch = 0.0
                pre_yaw = 0.0

            pitch_delta = sum(
                float(action.get("pitch_delta", 0.0))
                for action in valid
            )
            yaw_delta = sum(
                float(action.get("yaw_delta", 0.0))
                for action in valid
            )

            pos_x, pos_y, pos_z = self._position(last)

            vector = [
                float(ws),
                float(ad),
                float(scs),
                pre_pitch,
                pre_yaw,
                pitch_delta,
                yaw_delta,
                pos_x,
                pos_y,
                pos_z,
            ]

            action_vectors.append(vector)
            valid_masks.append(True)
            padding_masks.append(padded)
            camera_valid_masks.append(camera_available)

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
            "camera_valid_mask": torch.tensor(
                camera_valid_masks, dtype=torch.bool
            ),
            "meta": {
                "video_name": record["video_name"],
                "window_id": record["window_id"],
                "frame_indices": record["input_frame_indices"],
                "original_actions": entries,
            }
        }
