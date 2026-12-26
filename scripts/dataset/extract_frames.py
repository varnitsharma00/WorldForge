
import cv2
import os

video_path = "data/raw/minecraft/sample-10/seed_1_part_1.mp4"
output_folder = "data/processed/frames/seed_1_part_1"

os.makedirs(output_folder, exist_ok=True)

video = cv2.VideoCapture(video_path)

frame_count = 0

while frame_count < 10:
    success, frame = video.read()

    if not success:
        break

    output_path = os.path.join(
        output_folder,
        f"frame_{frame_count:04d}.jpg"
    )

    cv2.imwrite(output_path, frame)
    frame_count += 1

video.release()

print("Frames extracted:", frame_count)
print("Saved in:", output_folder)
