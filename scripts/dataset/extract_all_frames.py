
import cv2
import os
import glob

video_folder = "data/raw/minecraft/sample-10"
output_folder = "data/processed/frames"

os.makedirs(output_folder, exist_ok=True)

video_files = glob.glob(os.path.join(video_folder, "*.mp4"))

for video_path in video_files:

    video_name = os.path.splitext(os.path.basename(video_path))[0]

    video_output = os.path.join(output_folder, video_name)
    os.makedirs(video_output, exist_ok=True)

    video = cv2.VideoCapture(video_path)

    frame_count = 0

    while True:
        success, frame = video.read()

        if not success:
            break

        output_path = os.path.join(
            video_output,
            f"frame_{frame_count:04d}.jpg"
        )

        cv2.imwrite(output_path, frame)
        frame_count += 1

    video.release()

    print(video_name, ":", frame_count, "frames extracted")

print("All videos processed!")

