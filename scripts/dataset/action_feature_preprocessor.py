from pathlib import Path
import json

import torch
import torch.nn.functional as F


class WorldForgeActionFeaturePreprocessor:

    def __init__(self, stats_file):
        with Path(stats_file).open("r") as f:
            stats = json.load(f)

        self.mean = torch.tensor(stats["mean"], dtype=torch.float32)
        self.std = torch.tensor(stats["std"], dtype=torch.float32)
        self.pre_pitch_scale = float(stats["pre_pitch_scale"])

        if self.mean.shape != (5,) or self.std.shape != (5,):
            raise ValueError("Expected five continuous statistics")
        if not torch.isfinite(self.mean).all():
            raise ValueError("Non-finite normalization means")
        if not torch.isfinite(self.std).all():
            raise ValueError("Non-finite normalization standard deviations")
        if (self.std <= 0).any():
            raise ValueError("Standard deviations must be positive")
        if self.pre_pitch_scale <= 0:
            raise ValueError("Pitch scale must be positive")

    def __call__(
        self,
        action_features,
        action_valid_mask=None,
        camera_valid_mask=None,
    ):
        if action_features.ndim not in (2, 3):
            raise ValueError(
                "Expected action features [4,10] or [B,4,10]"
            )
        if action_features.shape[-2:] != (4, 10):
            raise ValueError("Expected final action dimensions [4,10]")

        original_ndim = action_features.ndim

        if original_ndim == 2:
            action_features = action_features.unsqueeze(0)
            if action_valid_mask is not None:
                action_valid_mask = action_valid_mask.unsqueeze(0)
            if camera_valid_mask is not None:
                camera_valid_mask = camera_valid_mask.unsqueeze(0)

        x = action_features.to(dtype=torch.float32)

        if not torch.isfinite(x).all():
            raise ValueError("Input actions contain non-finite values")

        for name, mask in (
            ("Action", action_valid_mask),
            ("Camera", camera_valid_mask),
        ):
            if mask is not None and mask.shape != x.shape[:2]:
                raise ValueError(f"{name} mask must match [B,4]")

        if action_valid_mask is not None:
            action_valid_mask = action_valid_mask.to(
                device=x.device, dtype=torch.bool
            )

        if camera_valid_mask is not None:
            camera_valid_mask = camera_valid_mask.to(
                device=x.device, dtype=torch.bool
            )

        ws = x[..., 0].long()
        ad = x[..., 1].long()
        scs = x[..., 2].long()

        if ((ws < 0) | (ws > 2)).any():
            raise ValueError("Invalid ws category")
        if ((ad < 0) | (ad > 2)).any():
            raise ValueError("Invalid ad category")
        if ((scs < 0) | (scs > 3)).any():
            raise ValueError("Invalid scs category")

        ws_onehot = F.one_hot(ws, num_classes=3).float()
        ad_onehot = F.one_hot(ad, num_classes=3).float()
        scs_onehot = F.one_hot(scs, num_classes=4).float()

        pre_pitch = x[..., 3:4] / self.pre_pitch_scale
        yaw_radians = torch.deg2rad(x[..., 4:5])

        pre_yaw = torch.cat(
            [torch.sin(yaw_radians), torch.cos(yaw_radians)],
            dim=-1,
        )

        continuous = x[..., 5:10]
        mean = self.mean.to(device=x.device, dtype=x.dtype)
        std = self.std.to(device=x.device, dtype=x.dtype)
        continuous = (continuous - mean) / std

        processed = torch.cat(
            [
                ws_onehot,
                ad_onehot,
                scs_onehot,
                pre_pitch,
                pre_yaw,
                continuous,
            ],
            dim=-1,
        )

        # Camera-related features: output indices 10 through 14.
        if camera_valid_mask is not None:
            processed[..., 10:15] = processed[..., 10:15].masked_fill(
                ~camera_valid_mask.unsqueeze(-1), 0.0
            )

        if action_valid_mask is not None:
            processed = processed.masked_fill(
                ~action_valid_mask.unsqueeze(-1), 0.0
            )

        if not torch.isfinite(processed).all():
            raise ValueError("Processed actions contain non-finite values")

        if original_ndim == 2:
            processed = processed.squeeze(0)

        return processed
