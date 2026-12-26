
import torch
import torch.nn.functional as F


def preprocess_video(video, height=256, width=256):
    """
    Prepare video tensors for the Wan 2.1 VAE.

    Input:
        video: [B, 3, T, H, W], values in [0, 1]

    Output:
        [B, 3, T, height, width], values in [-1, 1]
    """

    if video.ndim != 5:
        raise ValueError("Video must have shape [B, 3, T, H, W]")

    if video.shape[1] != 3:
        raise ValueError("Video must have 3 color channels")

    if height % 8 != 0 or width % 8 != 0:
        raise ValueError("Height and width must be multiples of 8")

    video = video.float()

    batch, channels, frames, old_h, old_w = video.shape

    # Resize each frame
    video = video.permute(0, 2, 1, 3, 4)
    video = video.reshape(batch * frames, channels, old_h, old_w)

    video = F.interpolate(
        video,
        size=(height, width),
        mode="bilinear",
        align_corners=False
    )

    # Restore video tensor format
    video = video.reshape(batch, frames, channels, height, width)
    video = video.permute(0, 2, 1, 3, 4)

    # Convert pixel values from [0, 1] to [-1, 1]
    video = video.clamp(0, 1)
    video = video * 2 - 1

    return video.contiguous()
