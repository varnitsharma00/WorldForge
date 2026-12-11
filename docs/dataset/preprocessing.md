
# WorldForge - Dataset Preprocessing

## 1. Dataset Overview

Dataset: GameFactory Minecraft Dataset

Environment: Minecraft

Number of video files: 10

Number of JSON metadata files: 10

Total action records: 20,000

## 2. Raw Dataset Structure

The raw dataset contains:

- MP4 video files
- JSON action metadata files

Each video contains 2,000 frames.

Each JSON file contains 2,000 action records.

## 3. Video Frame Extraction

Tool used: OpenCV

Script: scripts/dataset/extract_all_frames.py

All 10 videos were processed.

Extracted frames were saved in:

data/processed/frames/

Each video has its own output folder containing 2,000 JPEG frames.

Total extracted frames: 20,000.

## 4. Action Metadata Processing

Script: scripts/dataset/prepare_action_data.py

The JSON action metadata was converted into:

data/processed/action_metadata.csv

The CSV contains:

- video_name
- frame_number
- ws
- ad
- scs
- pre_pitch
- pre_yaw
- pitch_delta
- yaw_delta
- pos_x
- pos_y
- pos_z

## 5. Metadata Standardization

Two metadata formats were found.

Format 1:
- pre_pitch
- pre_yaw

Format 2:
- pitch
- yaw

Both formats were standardized into:

- pre_pitch
- pre_yaw

This allowed the metadata from all 10 files to be combined into one CSV.

## 6. Validation Results

- JSON files processed: 10
- Video files processed: 10
- Total extracted frames: 20,000
- Total action records: 20,000
- Records per video: 2,000
- Missing CSV values: 0

## 7. Tools and Libraries

- Python
- OpenCV
- JSON
- CSV
- Visual Studio Code

## 8. Current Status

Video frame extraction: Completed

Action metadata preprocessing: Completed

Metadata standardization: Completed

CSV validation: Completed

3D Causal VAE integration: Pending
