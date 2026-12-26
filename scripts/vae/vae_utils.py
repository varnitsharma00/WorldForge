
import torch
from diffusers import AutoencoderKLWan


MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"


def load_vae(device=None):
    """Load the pretrained Wan 2.1 VAE."""

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    vae = AutoencoderKLWan.from_pretrained(
        MODEL_ID,
        subfolder="vae",
        torch_dtype=torch.float32
    )

    vae = vae.to(device)
    vae.eval()

    return vae, device


def get_latent_stats(vae, device):
    """Get latent mean and standard deviation."""

    mean = torch.tensor(
        vae.config.latents_mean,
        dtype=torch.float32,
        device=device
    ).view(1, 16, 1, 1, 1)

    std = torch.tensor(
        vae.config.latents_std,
        dtype=torch.float32,
        device=device
    ).view(1, 16, 1, 1, 1)

    return mean, std


def normalize_latents(latents, mean, std):
    """Normalize latent values."""

    return (latents - mean) / std


def denormalize_latents(latents, mean, std):
    """Reverse latent normalization."""

    return latents * std + mean


@torch.inference_mode()
def encode_video(vae, video, mean, std):
    """
    Encode video into normalized latent representations.

    Input shape: [B, 3, T, H, W]
    """

    encoded = vae.encode(video)

    latents = encoded.latent_dist.mode()

    normalized_latents = normalize_latents(
        latents, mean, std
    )

    return normalized_latents


@torch.inference_mode()
def decode_latents(vae, normalized_latents, mean, std):
    """Decode normalized latents back into video."""

    latents = denormalize_latents(
        normalized_latents, mean, std
    )

    decoded = vae.decode(latents)

    return decoded.sample
