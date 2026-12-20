# WorldForge: VAE-to-DiT Integration Specifications

## 1. Purpose

This document records the interface specifications between Member 1's Wan 2.1 VAE and Member 2's Action-Conditioned DiT.

## 2. VAE Output (Member 1)

Sample file: `window_000.pt`

Metadata file: `window_000.json`

- Model: Wan-AI/Wan2.1-T2V-1.3B-Diffusers
- Input shape: [1, 3, 17, 256, 256]
- Latent shape: [1, 16, 5, 32, 32]
- Tensor dtype: torch.float32
- Normalization: Applied
- Window size: 17 frames
- Stride: 16 frames
- Padding frames in sample: 0

The actual sample tensor was inspected. Its shape and dtype match the JSON metadata. All values were finite.

## 3. DiT Input (Member 2)

Implementation: `models/dit/dit_model.py`

Class: `ActionConditionedDiT`

The model expects:

- noisy_target: [B, C, 1, H, W]
- latent_history: [B, C, T, H, W]
- action_ids: [B]
- timesteps: [B]

Default configuration:

- in_channels: 16
- latent_size: 32
- patch_size: 2
- hidden_dim: 256
- num_layers: 4
- num_heads: 4
- num_actions: 4
- max_temporal_len: 16

## 4. Expected Output

One DiT forward pass returns:

[B, 16, 1, 32, 32]

The prediction represents one next latent frame.

## 5. Shared Action Vocabulary

| Action | ID |
|---|---:|
| MOVE_FORWARD | 0 |
| TURN_LEFT | 1 |
| TURN_RIGHT | 2 |
| PICK_OBJECT | 3 |

## 6. Normalization Requirements

Member 1's sample metadata declares normalized=true.

Therefore, already-normalized latent history must be passed with normalize_input=False when using predict_next_latent().

The output should remain normalized during DiT prediction. Set denormalize_output=True only when raw latents are required for VAE decoding.

## 7. Compatibility Assessment

The VAE output shape [1, 16, 5, 32, 32] matches the DiT history interface [B, 16, T, 32, 32].

The DiT implementation supports variable temporal history lengths. Five latent positions fit its configured temporal limit.

The interface is compatible at the documented tensor-shape level. Runtime integration has not yet been tested.

## 8. Pending Validation

1. Load the actual VAE tensor in a suitable PyTorch environment.
2. Initialize the DiT model.
3. Run a forward-pass shape test using five latent history positions.
4. Verify the predicted output shape.
5. Validate action conditioning.
6. Verify normalization and VAE decoding compatibility.

## 9. Current Limitations

- PyTorch is not installed in the current local Windows environment.
- Runtime VAE-to-DiT integration remains pending.
- No trained DiT checkpoint has been verified.
- The current denoising procedure is a prototype placeholder.
- Meaningful video generation has not been demonstrated.

Runtime validation is planned in Google Colab or another suitable PyTorch environment.
