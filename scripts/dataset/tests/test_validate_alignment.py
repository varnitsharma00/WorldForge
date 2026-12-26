import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from scripts.dataset.validate_alignment import validate


def make_record():
    actions = [
        {
            "action": {
                "ws": 0,
                "ad": 0,
                "scs": 0,
                "pos": [0, 0, 0]
            },
            "is_padding": False
        }
        for _ in range(17)
    ]
    return {
        "video_name": "video_001",
        "window_id": 0,
        "input_frame_indices": list(range(17)),
        "aligned_actions": actions
    }


class TestAlignmentValidator(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.mapping = self.root / "mapping.jsonl"

    def tearDown(self):
        self.temp.cleanup()

    def write_records(self, records):
        self.mapping.write_text(
            "\n".join(json.dumps(r) for r in records),
            encoding="utf-8"
        )

    def run_validator(self, *args):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = validate(str(self.mapping), *args)
        return result, output.getvalue()

    def test_valid_mapping_passes(self):
        self.write_records([make_record()])
        result, output = self.run_validator()
        self.assertEqual(result, 0)

    def test_duplicate_mapping_fails(self):
        record = make_record()
        self.write_records([record, record])
        result, output = self.run_validator()
        self.assertEqual(result, 1)
        self.assertIn("Duplicate mapping", output)

    def test_invalid_frame_order_fails(self):
        record = make_record()
        record["input_frame_indices"][5] = 2
        self.write_records([record])
        result, output = self.run_validator()
        self.assertEqual(result, 1)
        self.assertIn("strictly increasing", output)

    def test_null_action_without_padding_fails(self):
        record = make_record()
        record["aligned_actions"][3]["action"] = None
        self.write_records([record])
        result, output = self.run_validator()
        self.assertEqual(result, 1)
        self.assertIn("not marked as padding", output)

    def test_missing_latent_is_warning(self):
        self.write_records([make_record()])
        latent_root = self.root / "latents"
        latent_root.mkdir()
        result, output = self.run_validator(str(latent_root))
        self.assertEqual(result, 0)
        self.assertIn("Latent file missing", output)

    def test_wrong_action_count_fails(self):
        record = make_record()
        record["aligned_actions"].pop()
        self.write_records([record])
        result, output = self.run_validator()
        self.assertEqual(result, 1)
        self.assertIn("Expected 17 action entries", output)



    def test_negative_frame_index_fails(self):
        record = make_record()
        record["input_frame_indices"][0] = -1
        self.write_records([record])
        result, output = self.run_validator()
        self.assertEqual(result, 1)
        self.assertIn("cannot be negative", output)

    def test_invalid_padding_type_fails(self):
        record = make_record()
        record["aligned_actions"][2]["is_padding"] = "false"
        self.write_records([record])
        result, output = self.run_validator()
        self.assertEqual(result, 1)
        self.assertIn("is_padding must be boolean", output)

    def test_missing_action_fields_fails(self):
        record = make_record()
        del record["aligned_actions"][2]["action"]["ws"]
        self.write_records([record])
        result, output = self.run_validator()
        self.assertEqual(result, 1)
        self.assertIn("missing action fields", output)

    def test_missing_position_fails(self):
        record = make_record()
        del record["aligned_actions"][2]["action"]["pos"]
        self.write_records([record])
        result, output = self.run_validator()
        self.assertEqual(result, 1)
        self.assertIn("missing position", output)

    def test_reserved_entry_zero_null_unpadded_passes(self):
        record = make_record()
        record["aligned_actions"][0] = {
            "input_position": 0,
            "video_frame_index": 0,
            "action_frame_number": None,
            "is_padding": False,
            "action": None,
        }
        self.write_records([record])
        result, output = self.run_validator()
        self.assertEqual(result, 0)

    def test_repeated_trailing_padded_frame_passes(self):
        record = make_record()
        record["input_frame_indices"][16] = record["input_frame_indices"][15]
        record["aligned_actions"][16] = {
            "input_position": 16,
            "video_frame_index": record["input_frame_indices"][16],
            "action_frame_number": None,
            "is_padding": True,
            "action": None,
        }
        self.write_records([record])
        result, output = self.run_validator()
        self.assertEqual(result, 0)

    def test_repeated_unpadded_frame_fails(self):
        record = make_record()
        record["input_frame_indices"][16] = record["input_frame_indices"][15]
        self.write_records([record])
        result, output = self.run_validator()
        self.assertEqual(result, 1)
        self.assertIn("strictly increasing", output)

    def test_decreasing_padded_frame_fails(self):
        record = make_record()
        record["input_frame_indices"][16] = record["input_frame_indices"][10]
        record["aligned_actions"][16] = {
            "input_position": 16,
            "video_frame_index": record["input_frame_indices"][16],
            "action_frame_number": None,
            "is_padding": True,
            "action": None,
        }
        self.write_records([record])
        result, output = self.run_validator()
        self.assertEqual(result, 1)
        self.assertIn("strictly increasing", output)

    def test_bool_false_video_frame_index_at_entry_zero_fails(self):
        record = make_record()
        record["aligned_actions"][0] = {
            "input_position": 0,
            "video_frame_index": False,
            "action_frame_number": None,
            "is_padding": False,
            "action": None,
        }
        self.write_records([record])
        result, output = self.run_validator()
        self.assertEqual(result, 1)
        self.assertIn("not marked as padding", output)

    def test_padding_followed_by_non_padding_fails(self):
        record = make_record()
        record["input_frame_indices"][15] = record["input_frame_indices"][14]
        record["input_frame_indices"][16] = record["input_frame_indices"][14] + 1
        record["aligned_actions"][15] = {
            "input_position": 15,
            "video_frame_index": record["input_frame_indices"][15],
            "action_frame_number": None,
            "is_padding": True,
            "action": None,
        }
        self.write_records([record])
        result, output = self.run_validator()
        self.assertEqual(result, 1)
        self.assertIn("follows padding", output)

if __name__ == "__main__":
    unittest.main()
