
import json
import csv
import os
import glob

# Input and output folders
json_folder = "data/raw/minecraft/sample-10"
output_folder = "data/processed"

os.makedirs(output_folder, exist_ok=True)

# Find JSON files
json_files = sorted(
    glob.glob(os.path.join(json_folder, "*.json"))
)

# Standard CSV columns
fieldnames = [
    "video_name",
    "frame_number",
    "ws",
    "ad",
    "scs",
    "pre_pitch",
    "pre_yaw",
    "pitch_delta",
    "yaw_delta",
    "pos_x",
    "pos_y",
    "pos_z"
]

all_records = []

# Track missing values
missing_counts = {
    field: 0 for field in fieldnames
    if field not in ["video_name", "frame_number"]
}

# Process every JSON file
for json_path in json_files:

    video_name = os.path.splitext(
        os.path.basename(json_path)
    )[0]

    with open(json_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    actions = data.get("actions", {})

    for frame_number, action in actions.items():

        # Skip initial action entry as specified by the dataset
        if int(frame_number) == 0:
            continue

        position = action.get("pos")

        # Support both metadata formats
        pitch = action.get("pre_pitch", action.get("pitch"))
        yaw = action.get("pre_yaw", action.get("yaw"))

        record = {
            "video_name": video_name,
            "frame_number": int(frame_number),
            "ws": action.get("ws"),
            "ad": action.get("ad"),
            "scs": action.get("scs"),
            "pre_pitch": pitch,
            "pre_yaw": yaw,
            "pitch_delta": action.get("pitch_delta"),
            "yaw_delta": action.get("yaw_delta"),
            "pos_x": position[0] if isinstance(position, list) and len(position) > 0 else None,
            "pos_y": position[1] if isinstance(position, list) and len(position) > 1 else None,
            "pos_z": position[2] if isinstance(position, list) and len(position) > 2 else None
        }

        # Count missing values
        for field in missing_counts:
            if record[field] is None:
                missing_counts[field] += 1

        all_records.append(record)

# Save CSV
output_path = os.path.join(
    output_folder,
    "action_metadata.csv"
)

with open(
    output_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(all_records)

# Display report
print("\nAction metadata preparation completed!")
print("----------------------------------------")
print("JSON files processed:", len(json_files))
print("Total action records:", len(all_records))
print("CSV saved to:", output_path)

print("\nMissing values report:")

for field, count in missing_counts.items():
    print(field, ":", count)

print("\nDataset preparation finished!")
