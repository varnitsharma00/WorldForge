# WorldForge — VAE Encoding Pipeline

## 1. Overview

Member 1 implemented a reusable video encoding pipeline using the Wan 2.1 pretrained 3D Causal VAE.

The pipeline converts video windows into normalized latent tensors for downstream DiT processing.

## 2. Model Details

- Model: Wan-AI/Wan2.1-T2V-1.3B-Diffusers
- Latent channels: 16
- Spatial compression: 8×
- Temporal compression: 4×
- Framework: PyTorch and Diffusers
- Hardware used: Google Colab Tesla T4 GPU

## 3. Video Dataset

- Dataset: GameFactory
- Videos processed: 10
- Frames per video: 2,000
- Total source frames: 20,000
- Window size: 17 frames
- Window stride: 16 frames
- Windows per video: 125
- Total latent windows: 1,250

The final window of each video is padded by repeating its final source frame once.

## 4. Preprocessing

1. Read video frames using OpenCV.
2. Convert BGR frames to RGB.
3. Resize frames to 256 × 256.
4. Convert pixel values to the range [-1, 1].
5. Arrange input tensors as [B, 3, T, H, W].

Note: The current preprocessing resizes frames directly to 256 × 256, which changes the original video aspect ratio.

## 5. Latent Encoding

The Wan 2.1 VAE encodes each 17-frame window.

Input shape:

[1, 3, 17, 256, 256]

Output shape:

[1, 16, 5, 32, 32]

Latents are normalized using the pretrained model's latent mean and standard deviation.

## 6. Storage Format

Each video has its own output folder.

Each window contains:
- `window_000.pt`: Latent tensor.
- `window_000.json`: Metadata.

Metadata includes source video, window ID, source frame indices, tensor shapes, data type and normalization status.

## 7. Validation Results

### Full Dataset Validation
- Videos processed: 10
- Latent windows generated: 1,250
- Valid latent windows: 1,250
- Missing or invalid windows: 0
- Non-finite latent tensors: 0
- Successful latent loading and batching: Yes

### Reusable Encoder Script Test
- Test video: 17 frames
- Windows generated: 2
- Successfully encoded: 2
- Encoding failures: 0
- Output latent shape: [1, 16, 5, 32, 32]
- All latent values finite: Yes
- Normalization verified: Yes

## 8. Pipeline Files

- `scripts/vae/vae_utils.py`
- `scripts/vae/video_preprocessing.py`
- `scripts/vae/encode_video.py`
- `notebooks/member1_vae_experiment.ipynb`
- `notebooks/member1_vae_encoding_validation.ipynb`

## 9. Output Interface for Member 2

Normalized latent tensor format:

`[B, 16, T_latent, H_latent, W_latent]`

Data type: `torch.float32`

Example batch:

`[2, 16, 5, 32, 32]`

The saved latent tensors can be loaded directly using PyTorch without repeating video encoding.