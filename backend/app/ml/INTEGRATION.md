# WorldForge ML Integration Contract

## 1. Project ML Architecture

WorldForge uses an action-conditioned generative world model.

Pipeline:
1. Input video is preprocessed into frames.
2. Wan 2.1 VAE encodes frames into latent representations.
3. Latent history and action IDs are passed to the DiT.
4. DiT predicts the next latent representation.
5. VAE decoder reconstructs video frames from predicted latents.

## 2. VAE Configuration (Member 1)

- Model: Wan-AI/Wan2.1-T2V-1.3B-Diffusers
- Latent channels: 16
- Spatial dimensions: 32 x 32 for 256 x 256 input.
- Tensor layout: [B, C, T, H, W]
- 17-frame input window produces [1, 16, 5, 32, 32].
- Temporal window stride: 16 frames.
- Latents are normalized by the VAE encoding pipeline.

Reusable implementation:
- scripts/vae/vae_utils.py
- scripts/vae/video_preprocessing.py
- scripts/vae/encode_video.py

VAE integration was developed and tested on Google Colab with a
NVIDIA Tesla T4 GPU.

The local backend environment does not currently include PyTorch
or Diffusers. Full VAE inference requires a suitable ML environment.

## 3. DiT Configuration (Member 2)

Implementation branch: feature/dit-model-stub

File:
- models/dit/dit_model.py

Architecture:
- in_channels: 16
- latent_size: 32
- patch_size: 2
- hidden_dim: 256
- num_layers: 4
- num_heads: 4
- num_actions: 4
- max_temporal_len: 16

Expected input:
- noisy_target: [B, 16, 1, 32, 32]
- latent_history: [B, 16, T_lat, 32, 32]
- action_ids: [B]
- timesteps: [B]

Expected prediction:
- [B, 16, 1, 32, 32]

The current implementation is a prototype. Its interface and
shape validation are available, but meaningful trained inference
has not yet been verified.

No trained checkpoint or training script was found in the
inspected feature/dit-model-stub branch.

## 4. Backend Action Mapping

Current backend action IDs:

| Action | ID |
|---|---:|
| MOVE_FORWARD | 0 |
| TURN_LEFT | 1 |
| TURN_RIGHT | 2 |
| PICK_OBJECT | 3 |

These IDs match the current DiT interface.

## 5. GameFactory Dataset Controls

Official dataset documentation:
https://huggingface.co/datasets/KlingTeam/GameFactory-Dataset

Raw controls:

| Field | Value | Meaning |
|---|---:|---|
| ws | 0 | No movement |
| ws | 1 | Forward |
| ws | 2 | Backward |
| ad | 0 | No movement |
| ad | 1 | Left |
| ad | 2 | Right |
| scs | 0 | No special action |
| scs | 1 | Jump |
| scs | 2 | Sneak |
| scs | 3 | Sprint |

The raw controls have not been converted into DiT action IDs.

Backward, jump, sneak, sprint, simultaneous controls, and PICK_OBJECT
require an agreed mapping strategy with the DiT developer.

Frame alignment:
- Dataset action entry 0 must be ignored.
- CSV action frame numbers range from 1 to 1999.
- Video decoder indices are zero-based.
- Expected alignment: CSV frame number = decoded frame index + 1.
- Action-to-latent window alignment remains pending validation.

## 6. Backend Latent Utilities

File:
- backend/app/ml/latent_utils.py

Implemented functions:
- normalize_latents()
- denormalize_latents()

The utilities validate five-dimensional tensors and 16 latent
channels. Wan 2.1 latent mean and standard deviation values are
included in the implementation.

Normalization must happen exactly once when transferring latents
between the VAE and DiT.

## 7. Current Integration Status

Completed:
- FastAPI upload, session, and generation job APIs.
- Latent normalization and denormalization utilities.
- Backend action enum and action-to-ID mapping.
- Member 1 VAE encoding implementation developed and tested separately.
- Member 2 initial DiT prototype.
- Dataset action metadata inspection.
- Backend test suite: 46 tests passed.

Pending:
- Receive and inspect sample VAE latent tensors and JSON metadata.
- Verify frame-to-action alignment.
- Agree on raw dataset-to-DiT action mapping.
- Obtain and verify a trained DiT checkpoint.
- Integrate VAE and DiT inference into FastAPI.
- Implement and validate generated video decoding.
- Complete end-to-end inference testing.

## 8. Important Integration Rule

Do not report random or untrained DiT predictions as meaningful
world generation. End-to-end generation will be considered
functional only after trained inference and output validation.
