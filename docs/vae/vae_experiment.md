# Wan 2.1 VAE Experiment Report

## 1. Objective

The objective of this experiment is to evaluate a pretrained 3D Variational Autoencoder (VAE) for encoding and reconstructing Minecraft gameplay videos.

The VAE converts video frames into a compact latent representation that can be used in the WorldForge video-generation pipeline.

## 2. Model Selection

- **Model:** Wan 2.1 VAE
- **Checkpoint:** `Wan-AI/Wan2.1-T2V-1.3B-Diffusers`
- **Component:** VAE only
- **Library:** Hugging Face Diffusers

## 3. Experimental Environment

| Component | Configuration |
|---|---|
| Platform | Google Colab |
| GPU | NVIDIA Tesla T4 |
| PyTorch | 2.14.1+cu130 |
| Diffusers | 0.43.0 |
| Model precision | float32 |

## 4. VAE Configuration

| Parameter | Value |
|---|---:|
| Input channels | 3 |
| Output channels | 3 |
| Latent channels | 16 |
| Spatial compression | 8× |
| Temporal compression | 4× |

## 5. Input Video Preparation

A Minecraft gameplay video named `seed_2_part_2.mp4` was selected for the initial experiment.

Five frames were extracted and resized to 256 × 256 pixels.

The input tensor was prepared in the following format:

`[Batch, Channels, Frames, Height, Width]`

Input shape: `[1, 3, 5, 256, 256]`

Pixel values were normalized to the range [-1, 1].

## 6. Latent Encoding

The prepared video was passed through the pretrained Wan 2.1 VAE encoder.

The resulting latent tensor had the following shape:

`[1, 16, 2, 32, 32]`

The latent representation was normalized using the mean and standard deviation values provided in the VAE configuration.

## 7. Reconstruction Experiment

The normalized latent representation was denormalized and passed through the VAE decoder.

Reconstructed output shape:

`[1, 3, 5, 256, 256]`

The reconstructed video frames were visually inspected against the original input frames.

## 8. Observations

- The VAE successfully encoded the five-frame input video.
- The latent representation contained 16 channels.
- The decoder successfully reconstructed the input video dimensions.
- Major scene structures were preserved in the reconstructed frames.
- Some visual softness was observed in the reconstruction.

## 9. Current Progress

**Completed**
- Pretrained Wan 2.1 VAE loading.
- Video preprocessing for the test sample.
- Latent encoding.
- Latent normalization.
- Latent denormalization.
- Video reconstruction and visual inspection.

**Pending**
- Reusable batch encoding pipeline.
- Processing the complete dataset.
- Saving latent representations.
- Associating latent samples with action metadata.
- Confirming the latent interface with the DiT component.

## 10. Conclusion

The initial experiment successfully demonstrated the encoding and reconstruction capabilities of the pretrained Wan 2.1 VAE on a five-frame Minecraft gameplay sample.

The results establish a working starting point for the WorldForge latent representation pipeline. Further testing is required before integrating the encoded representations with the DiT component or processing the complete dataset.