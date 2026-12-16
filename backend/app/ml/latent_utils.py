
LATENTS_MEAN = [
    -0.7571, -0.7089, -0.9113, 0.1075,
    -0.1745, 0.9653, -0.1517, 1.5508,
    0.4134, -0.0715, 0.5517, -0.3632,
    -0.1922, -0.9497, 0.2503, -0.2921,
]

LATENTS_STD = [
    2.8184, 1.4541, 2.3275, 2.6558,
    1.2196, 1.7708, 2.6052, 2.0743,
    3.2687, 2.1526, 2.8652, 1.5579,
    1.6382, 1.1253, 2.8251, 1.9160,
]



def _get_statistics(latents):
    if latents.ndim != 5:
        raise ValueError("Expected latents with shape [B, C, T, H, W].")

    if latents.shape[1] != 16:
        raise ValueError("Expected 16 latent channels.")

    import torch

    mean = torch.tensor(
        LATENTS_MEAN,
        device=latents.device,
        dtype=latents.dtype,
    ).view(1, 16, 1, 1, 1)

    std = torch.tensor(
        LATENTS_STD,
        device=latents.device,
        dtype=latents.dtype,
    ).view(1, 16, 1, 1, 1)

    return mean, std

def normalize_latents(latents):
    """Normalize VAE latents before passing them to the DiT."""
    mean, std = _get_statistics(latents)
    return (latents - mean) / std


def denormalize_latents(latents):
    """Restore normalized latents before passing them to the VAE decoder."""
    mean, std = _get_statistics(latents)
    return latents * std + mean
