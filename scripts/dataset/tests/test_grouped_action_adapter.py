import json
import tempfile
import unittest
from pathlib import Path

from scripts.dataset.grouped_action_adapter import (
    WorldForgeGroupedActionAdapter,
)


def make_action(schema="new", index=0):
    action = {
        "ws": 2,
        "ad": 1,
        "scs": 0,
        "pitch_delta": 0.1,
        "yaw_delta": 0.2,
        "pos": [float(index), 70.0, 100.0],
    }

    if schema == "new":
        action["pre_pitch"] = 10.0
        action["pre_yaw"] = 20.0
    else:
        action["pitch"] = 0.0
        action["yaw"] = 0.0

    return action


def make_record(schema="new", mixed_group=None):
    entries = []

    for index in range(17):
        selected_schema = schema
        if mixed_group is not None and 1 <= index <= 4:
            selected_schema = (
                "new" if index % 2 == 0 else "old"
            )

        entries.append({
            "action": make_action(selected_schema, index),
            "is_padding": False,
        })

    return {
        "video_name": "test_video.mp4",
        "window_id": 0,
        "input_frame_indices": list(range(17)),
        "aligned_actions": entries,
    }


class TestGroupedActionAdapter(unittest.TestCase):

    def load_adapter(self, record):
        temp = tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonl", encoding="utf-8", delete=False
        )
        self.addCleanup(lambda: Path(temp.name).unlink(missing_ok=True))

        temp.write(json.dumps(record) + "\n")
        temp.close()

        return WorldForgeGroupedActionAdapter(temp.name)

    def test_new_schema_camera_is_valid(self):
        item = self.load_adapter(make_record("new"))[0]

        self.assertEqual(tuple(item["action_features"].shape), (4, 10))
        self.assertTrue(item["camera_valid_mask"].all().item())
        self.assertTrue(item["action_valid_mask"].all().item())

    def test_old_schema_camera_is_invalid(self):
        item = self.load_adapter(make_record("old"))[0]

        self.assertFalse(item["camera_valid_mask"].any().item())
        self.assertEqual(
            item["action_features"][:, 3:5].abs().sum().item(), 0.0
        )

    def test_mixed_schema_group_camera_is_invalid(self):
        item = self.load_adapter(
            make_record("new", mixed_group=True)
        )[0]

        self.assertFalse(item["camera_valid_mask"][0].item())
        self.assertTrue(item["camera_valid_mask"][1:].all().item())

    def test_original_position_array_is_preserved(self):
        item = self.load_adapter(make_record("new"))[0]

        # Group 1 uses entries 1 through 4; last position is entry 4.
        self.assertEqual(
            item["action_features"][0, 7:].tolist(),
            [4.0, 70.0, 100.0],
        )

    def test_padding_mask_remains_available(self):
        record = make_record("new")
        record["aligned_actions"][4]["is_padding"] = True

        item = self.load_adapter(record)[0]

        self.assertTrue(item["padding_mask"][0].item())
        self.assertTrue(item["action_valid_mask"].all().item())


if __name__ == "__main__":
    unittest.main()
