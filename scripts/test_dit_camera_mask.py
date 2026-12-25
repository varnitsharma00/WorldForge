import unittest
import torch

from models.dit.dit_model import ActionConditionedDiT


class TestDiTCameraMask(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(123)
        self.model = ActionConditionedDiT(
            latent_size=8,
            hidden_dim=32,
            num_layers=1,
            num_heads=4,
        )
        self.model.eval()

        self.features = torch.randn(2, 4, 18)
        self.action_mask = torch.ones(2, 4, dtype=torch.bool)

        self.camera_mask = torch.tensor([
            [True, False, True, False],
            [False, True, False, True],
        ])

    def encode(self, features, camera_mask):
        return self.model.encode_actions(
            action_ids=None,
            action_features=features,
            action_valid_mask=self.action_mask,
            batch_size=2,
            device=torch.device("cpu"),
            camera_valid_mask=camera_mask,
        )

    def test_masked_encoding_matches_manual_zeroing(self):
        manually_masked = self.features.clone()
        manually_masked[..., 10:15] *= (
            self.camera_mask.unsqueeze(-1).float()
        )

        actual = self.encode(self.features, self.camera_mask)
        expected = self.encode(manually_masked, None)

        torch.testing.assert_close(actual, expected)

    def test_invalid_camera_values_cannot_change_conditioning(self):
        changed = self.features.clone()
        invalid = ~self.camera_mask
        changed[..., 10:15][invalid] = (
            torch.randn_like(changed[..., 10:15][invalid]) * 1000
        )

        original_encoding = self.encode(self.features, self.camera_mask)
        changed_encoding = self.encode(changed, self.camera_mask)

        torch.testing.assert_close(original_encoding, changed_encoding)

    def test_valid_camera_features_remain_active(self):
        changed = self.features.clone()
        changed[0, 0, 10:15] += 10.0

        original_encoding = self.encode(self.features, self.camera_mask)
        changed_encoding = self.encode(changed, self.camera_mask)

        self.assertFalse(torch.allclose(original_encoding, changed_encoding))

    def test_invalid_mask_shape_and_dtype_are_rejected(self):
        with self.assertRaises(ValueError):
            self.encode(self.features, torch.ones(2, 3, dtype=torch.bool))

        with self.assertRaises(ValueError):
            self.encode(self.features, torch.ones(2, 4, dtype=torch.float32))


if __name__ == "__main__":
    unittest.main()
