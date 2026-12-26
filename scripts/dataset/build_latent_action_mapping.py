
import json
from pathlib import Path

import pandas as pd

CSV_PATH = Path("data/processed/action_metadata.csv")
OUTPUT_DIR = Path("data/processed")

TOTAL_FRAMES = 2000
WINDOW_SIZE = 17
STRIDE = 16

df = pd.read_csv(CSV_PATH)

required = {
    "video_name", "frame_number", "ws", "ad", "scs",
    "pre_pitch", "pre_yaw", "pitch_delta", "yaw_delta",
    "pos_x", "pos_y", "pos_z"
}

if not required.issubset(df.columns):
    raise ValueError("Required CSV columns are missing.")

all_windows = []
summary = []

for video_name, group in df.groupby("video_name"):

    actions = group.set_index("frame_number").to_dict("index")

    if len(actions) != 1999:
        raise ValueError(f"Unexpected action count: {video_name}")

    if set(actions) != set(range(1, 2000)):
        raise ValueError(f"Missing or invalid frame numbers: {video_name}")

    window_count = 0

    for start in range(0, TOTAL_FRAMES, STRIDE):

        frame_indices = list(
            range(start, min(start + WINDOW_SIZE, TOTAL_FRAMES))
        )

        padding_count = WINDOW_SIZE - len(frame_indices)

        if padding_count:
            frame_indices += [TOTAL_FRAMES - 1] * padding_count

        aligned_actions = []

        for position, frame_index in enumerate(frame_indices):

            is_padding = (
                position >= WINDOW_SIZE - padding_count
                if padding_count else False
            )

            action = None if is_padding else actions.get(frame_index)

            aligned_actions.append({
                "input_position": position,
                "video_frame_index": frame_index,
                "action_frame_number": (
                    frame_index if action is not None else None
                ),
                "is_padding": is_padding,
                "action": action
            })

        all_windows.append({
            "video_name": video_name,
            "window_id": f"window_{window_count:03d}",
            "start_frame": start,
            "end_frame": min(
                start + WINDOW_SIZE - 1,
                TOTAL_FRAMES - 1
            ),
            "window_size": WINDOW_SIZE,
            "stride": STRIDE,
            "padding_count": padding_count,
            "input_frame_indices": frame_indices,
            "aligned_actions": aligned_actions
        })

        window_count += 1

    summary.append({
        "video_name": video_name,
        "action_records": len(actions),
        "latent_windows": window_count
    })

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_DIR / "latent_action_mapping.jsonl", "w") as f:
    for window in all_windows:
        f.write(json.dumps(window) + "\n")

pd.DataFrame(summary).to_csv(
    OUTPUT_DIR / "latent_action_mapping_summary.csv",
    index=False
)

print("Mapping generated successfully!")
print("Videos:", len(summary))
print("Total windows:", len(all_windows))
print("Mapping file: data/processed/latent_action_mapping.jsonl")
print("Summary file: data/processed/latent_action_mapping_summary.csv")
