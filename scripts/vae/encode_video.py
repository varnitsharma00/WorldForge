
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from vae_utils import load_vae, get_latent_stats, encode_video as vae_encode
from video_preprocessing import preprocess_video


def read_video(video_path, num_frames=5):
    """Read evenly spaced frames from a video."""

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames < num_frames:
        cap.release()
        raise ValueError("Video contains fewer frames than requested.")

    frame_indices = np.linspace(
        0, total_frames - 1, num_frames, dtype=int
    )

    frames = []

    for index in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        success, frame = cap.read()

        if not success:
            cap.release()
            raise ValueError(f"Could not read frame {index}")

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

    cap.release()

    # [T, H, W, C] -> [1, C, T, H, W]
    video = np.stack(frames)
    video = torch.from_numpy(video).float() / 255.0
    video = video.permute(3, 0, 1, 2).unsqueeze(0)

    return video


def main():
    parser = argparse.ArgumentParser(
        description="Encode a video using the Wan 2.1 VAE."
    )

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="latent_output.pt")
    parser.add_argument("--num-frames", type=int, default=5)

    args = parser.parse_args()

    if args.num_frames < 5 or (args.num_frames - 1) % 4 != 0:
        raise ValueError(
            "Use frame counts following 4n+1, such as 5, 9, or 13."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cpu":
        raise RuntimeError(
            "This pipeline is intended to run with a CUDA GPU."
        )

    print("Loading video...")
    video = read_video(args.input, args.num_frames)

    print("Preprocessing video...")
    video = preprocess_video(video)
    video = video.to(device)

    print("Loading Wan 2.1 VAE...")
    vae, device = load_vae(device)

    mean, std = get_latent_stats(vae, device)

    print("Encoding video...")
    latents = vae_encode(vae, video, mean, std)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        latents.detach().cpu(),
        output_path
    )

    metadata = {
        "input_video": str(args.input),
        "input_shape": list(video.shape),
        "latent_shape": list(latents.shape),
        "num_frames": args.num_frames,
        "model": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "latent_channels": 16,
        "spatial_compression": 8,
        "temporal_compression": 4,
        "normalized": True
    }

    metadata_path = output_path.with_suffix(".json")

    with open(metadata_path, "w") as file:
        json.dump(metadata, file, indent=4)

    print("\nEncoding completed!")
    print("Input shape:", video.shape)
    print("Latent shape:", latents.shape)
    print("Saved latent:", output_path)
    print("Saved metadata:", metadata_path)


if __name__ == "__main__":
    main()
