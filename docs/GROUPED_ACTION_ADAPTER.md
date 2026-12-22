# Grouped Action Adapter

## Purpose
Converts 17 frame-level action entries into four action groups
corresponding to the four transitions between five latent frames.

## Input
- 17 aligned action entries per latent window.
- Original action fields: ws, ad, scs, pre_pitch, pre_yaw,
  pitch_delta, yaw_delta, pos_x, pos_y, pos_z.

## Grouping
- Group 1: positions 1-4
- Group 2: positions 5-8
- Group 3: positions 9-12
- Group 4: positions 13-16

## Aggregation policy
- ws, ad, scs: mode
- pitch_delta, yaw_delta: sum
- pre_pitch, pre_yaw, pos_x, pos_y, pos_z: last valid value

## Output
- action_features: [4, 10], float32
- action_valid_mask: [4], bool
- padding_mask: [4], bool
- meta: video name, window ID, frame indices and original actions

## Validation
- 1,250 windows checked.
- 5,000 action groups checked.
- Zero validation errors.
- Expected feature shape: [4, 10].

## Important
This is a proposed dataset-side representation.
The four action IDs and DiT-specific conditioning interface
have not been implemented. Integration with Member 2's model
is still required.
