import json
import tempfile
import unittest
from pathlib import Path

import torch

from scripts.dataset.action_feature_preprocessor import (
    WorldForgeActionFeaturePreprocessor,
)
from scripts.dataset.combined_dataset import worldforge_collate_fn


class TestCameraMaskPipeline(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.stats_path = Path(self.temp.name) / "stats.json"
        self.stats_path.write_text(json.dumps({
            "mean": [0, 0, 0, 0, 0],
            "std": [1, 1, 1, 1, 1],
            "pre_pitch_scale": 90
        }))
        self.preprocessor = WorldForgeActionFeaturePreprocessor(
            self.stats_path
        )
        self.features = torch.tensor([
            [2, 1, 0, 45, 90, 0.1, 0.2, 1, 2, 3]
        ] * 4, dtype=torch.float32)

    def test_output_dimension_remains_18(self):
        result = self.preprocessor(self.features)
        self.assertEqual(tuple(result.shape), (4, 18))

    def test_invalid_camera_features_are_zeroed(self):
        mask = torch.tensor([False, False, False, False])
        result = self.preprocessor(
            self.features, camera_valid_mask=mask
        )
        self.assertTrue(torch.equal(
            result[:, 10:15], torch.zeros(4, 5)
        ))

    def test_valid_camera_features_are_preserved(self):
        mask = torch.tensor([True, True, True, True])
        result = self.preprocessor(
            self.features, camera_valid_mask=mask
        )
        self.assertTrue(torch.all(result[:, 10:15] != 0))

    def test_mixed_camera_mask(self):
        mask = torch.tensor([True, False, True, False])
        result = self.preprocessor(
            self.features, camera_valid_mask=mask
        )
        self.assertTrue(torch.equal(
            result[1, 10:15], torch.zeros(5)
        ))
        self.assertTrue(torch.equal(
            result[3, 10:15], torch.zeros(5)
        ))
        self.assertTrue(torch.all(result[0, 10:15] != 0))

    def test_invalid_actions_are_zeroed(self):
        action_mask = torch.tensor([True, False, True, True])
        result = self.preprocessor(
            self.features, action_valid_mask=action_mask
        )
        self.assertTrue(torch.equal(
            result[1], torch.zeros(18)
        ))

    def test_collate_preserves_camera_mask(self):
        sample = {
            "latent": torch.zeros(16, 5, 32, 32),
            "raw_action_features": self.features,
            "action_features": torch.zeros(4, 18),
            "action_valid_mask": torch.ones(4, dtype=torch.bool),
            "padding_mask": torch.zeros(4, dtype=torch.bool),
            "camera_valid_mask": torch.tensor(
                [True, False, True, False]
            ),
            "meta": {"window_id": 0},
        }
        batch = worldforge_collate_fn([sample, sample])
        self.assertEqual(
            tuple(batch["camera_valid_mask"].shape), (2, 4)
        )
        self.assertFalse(batch["camera_valid_mask"][0, 1].item())


if __name__ == "__main__":
    unittest.main()
