import torch

from scripts.dataset.action_feature_preprocessor import (
    WorldForgeActionFeaturePreprocessor,
)
from scripts.dataset.combined_dataset import worldforge_collate_fn
from models.dit.dit_model import ActionConditionedDiT


def main():
    torch.manual_seed(42)

    print("1. Testing action preprocessing...")

    preprocessor = WorldForgeActionFeaturePreprocessor(
        "data/processed/action_feature_stats.json"
    )

    raw_actions = torch.tensor([
        [0, 1, 2, 30, 45, 0.1, 0.2, 10, 20, 30],
        [1, 0, 1, 40, 90, 0.2, 0.3, 11, 21, 31],
        [2, 2, 3, 50, 180, 0.3, 0.4, 12, 22, 32],
        [1, 1, 0, 60, 270, 0.4, 0.5, 13, 23, 33],
    ], dtype=torch.float32)

    valid_mask = torch.tensor(
        [True, True, True, True], dtype=torch.bool
    )
    padding_mask = torch.tensor(
        [False, False, False, True], dtype=torch.bool
    )

    processed = preprocessor(raw_actions, valid_mask)

    assert processed.shape == (4, 18), processed.shape
    assert torch.isfinite(processed).all()

    print("Raw actions:", tuple(raw_actions.shape))
    print("Processed actions:", tuple(processed.shape))

    print("\n2. Testing batch collation...")

    sample = {
        "latent": torch.randn(16, 5, 32, 32),
        "raw_action_features": raw_actions,
        "action_features": processed,
        "action_valid_mask": valid_mask,
        "padding_mask": padding_mask,
        "meta": {"video_name": "synthetic", "window_id": 0},
    }

    batch = worldforge_collate_fn([sample])

    assert batch["latent"].shape == (1, 16, 5, 32, 32)
    assert batch["action_features"].shape == (1, 4, 18)
    assert batch["action_valid_mask"].shape == (1, 4)
    assert batch["padding_mask"].shape == (1, 4)

    print("Batched latent:", tuple(batch["latent"].shape))
    print("Batched actions:", tuple(batch["action_features"].shape))
    print("Validity mask:", batch["action_valid_mask"].tolist())
    print("Padding mask:", batch["padding_mask"].tolist())

    print("\n3. Testing default DiT forward pass on CPU...")

    model = ActionConditionedDiT()
    model.eval()

    latent_history = batch["latent"][:, :, :4, :, :]
    noisy_target = batch["latent"][:, :, 4:5, :, :]
    timesteps = torch.tensor([10], dtype=torch.long)

    with torch.no_grad():
        prediction = model(
            noisy_target=noisy_target,
            latent_history=latent_history,
            action_ids=None,
            timesteps=timesteps,
            action_features=batch["action_features"],
            action_valid_mask=batch["action_valid_mask"],
        )

    expected = (1, 16, 1, 32, 32)

    assert tuple(prediction.shape) == expected, (
        f"Expected {expected}, got {tuple(prediction.shape)}"
    )
    assert torch.isfinite(prediction).all()

    print("Prediction:", tuple(prediction.shape))
    print("Prediction finite: YES")
    print("\nALL SYNTHETIC SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
