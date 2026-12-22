# WorldForge Combined Latent-Action Dataset

## Purpose
Combines VAE latent tensors and grouped action features.

## Dataset
- 10 source videos
- 125 windows per video
- 1,250 total samples

## Individual sample shapes
- latent: [16, 5, 32, 32], float32
- action_features: [4, 10], float32
- action_valid_mask: [4], bool
- padding_mask: [4], bool
- meta: metadata dictionary

## Batch shapes (batch size 2)
- latent: [2, 16, 5, 32, 32]
- action_features: [2, 4, 10]
- action_valid_mask: [2, 4]
- padding_mask: [2, 4]
- meta: list of metadata dictionaries

## Action aggregation
- ws, ad, scs: mode
- pitch_delta, yaw_delta: sum
- pre_pitch, pre_yaw, pos_x, pos_y, pos_z: last valid value

## Validation
- 1,250 samples checked
- 5,000 action groups represented
- Zero validation errors
- Batch dimensions verified
- Original metadata preserved

## Integration status
Member 1 dataset-side interface.
DiT model compatibility still requires testing.
