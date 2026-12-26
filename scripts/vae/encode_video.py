
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

try:
    from .vae_utils import load_vae, get_latent_stats
    from .video_preprocessing import preprocess_video
except ImportError:
    from vae_utils import load_vae, get_latent_stats
    from video_preprocessing import preprocess_video


MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"


def create_windows(total_frames, window_size=17, stride=16):
    """Create overlapping temporal windows with final-frame padding."""

    windows = []

    for start in range(0, total_frames, stride):
        indices = list(
            range(start, min(start + window_size, total_frames))
        )

        padding = window_size - len(indices)

        if padding:
            indices.extend([indices[-1]] * padding)

        windows.append({
            "indices": indices,
            "padding": padding
        })

    return windows


def load_window(video_path, frame_indices):
    """Load selected video frames as [1, 3, T, H, W]."""

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    frames = []

    try:
        for index in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            success, frame = cap.read()

            if not success:
                raise ValueError(f"Cannot read frame {index}")

            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
    finally:
        cap.release()

    video = np.stack(frames)
    video = torch.from_numpy(video).float() / 255.0
    video = video.permute(3, 0, 1, 2).unsqueeze(0)

    return preprocess_video(video, height=256, width=256)


def valid_existing_file(latent_path, metadata_path):
    """Check whether an existing window can safely be skipped."""

    if not latent_path.exists() or not metadata_path.exists():
        return False

    try:
        latent = torch.load(
            latent_path,
            map_location="cpu",
            weights_only=True
        )

        with open(metadata_path, "r") as file:
            metadata = json.load(file)

        return (
            list(latent.shape) == [1, 16, 5, 32, 32]
            and torch.isfinite(latent).all().item()
            and metadata.get("normalized") is True
        )

    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Encode complete videos using Wan 2.1 VAE."
    )

    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--window-size", type=int, default=17)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--fp16", action="store_true")

    args = parser.parse_args()

    if args.window_size < 5 or (args.window_size - 1) % 4 != 0:
        raise ValueError("Window size must follow 4n+1.")

    if args.stride < 1:
        raise ValueError("Stride must be positive.")

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required.")

    device = "cuda"

    video_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if total_frames < 1:
        raise ValueError("Video contains no readable frames.")

    windows = create_windows(
        total_frames,
        args.window_size,
        args.stride
    )

    print("Input video:", video_path)
    print("Total frames:", total_frames)
    print("Total windows:", len(windows))

    print("\nLoading Wan 2.1 VAE...")
    vae, device = load_vae(device)
    mean, std = get_latent_stats(vae, device)

    successful = 0
    skipped = 0
    failed = []

    for i, window in enumerate(windows):

        indices = window["indices"]
        padding = window["padding"]

        latent_path = output_dir / f"window_{i:03d}.pt"
        metadata_path = output_dir / f"window_{i:03d}.json"

        if valid_existing_file(latent_path, metadata_path):
            skipped += 1
            continue

        video = None
        latents = None

        try:
            video = load_window(video_path, indices).to(device)

            with torch.inference_mode():

                if args.fp16:
                    with torch.autocast("cuda", dtype=torch.float16):
                        encoded = vae.encode(video)
                        latent = encoded.latent_dist.mode()
                    latent = latent.float()
                else:
                    encoded = vae.encode(video)
                    latent = encoded.latent_dist.mode()

                latents = (latent - mean) / std

            if list(latents.shape) != [1, 16, 5, 32, 32]:
                raise ValueError(
                    f"Unexpected latent shape: {list(latents.shape)}"
                )

            if not torch.isfinite(latents).all():
                raise ValueError("Non-finite latent values.")

            torch.save(latents.cpu(), latent_path)

            metadata = {
                "window_id": i,
                "source_video": video_path.name,
                "source_frame_indices": indices,
                "source_start_frame": indices[0],
                "source_end_frame": indices[-1],
                "padding_frames": padding,
                "input_shape": list(video.shape),
                "latent_shape": list(latents.shape),
                "dtype": str(latents.dtype),
                "normalized": True,
                "precision": "float16" if args.fp16 else "float32",
                "model": MODEL_ID
            }

            with open(metadata_path, "w") as file:
                json.dump(metadata, file, indent=4)

            successful += 1

        except Exception as error:
            failed.append({
                "window_id": i,
                "error": str(error)
            })

        finally:
            del video, latents

        if (i + 1) % 25 == 0:
            print(
                f"Checked {i + 1}/{len(windows)} windows"
            )

    with open(output_dir / "errors.json", "w") as file:
        json.dump(failed, file, indent=4)

    print("\nENCODING FINISHED")
    print("Newly encoded:", successful)
    print("Skipped valid files:", skipped)
    print("Failed:", len(failed))
    print("Output directory:", output_dir)


if __name__ == "__main__":
    main()
