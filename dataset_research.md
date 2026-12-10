
# WorldForge – Dataset Research

## Assigned Role
Member 1 – Dataset & VAE

## Selected Initial Dataset
GF-Minecraft Dataset (GameFactory)

## Dataset Details
- Approximately 70 hours of gameplay.
- More than 2,000 video clips.
- MP4 video files.
- JSON action metadata.
- Keyboard and mouse action information.
- Camera pitch, yaw and player position.

## Why This Dataset?
It provides video frames with corresponding actions, making it suitable for experimenting with action-conditioned video prediction.

## Planned Work
1. Inspect sample videos and metadata.
2. Extract consecutive video frames.
3. Match frames with their corresponding actions.
4. Preprocess frames.
5. Integrate a pretrained 3D Causal VAE.
6. Generate latent tensors for the DiT module.

## Limitation
Minecraft is a prototype environment and does not represent an actual warehouse. Warehouse-specific validation will be needed later.

## Source
https://huggingface.co/datasets/KlingTeam/GameFactory-Dataset
