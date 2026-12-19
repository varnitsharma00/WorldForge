# GameFactory Dataset Validation

## 1. Action Metadata CSV

File: action_metadata.csv

- Total records: 19,990
- Videos: 10
- Records per video: 1,999
- Frame numbers: 1–1,999
- Missing values: 0
- Columns: 12

## 2. Raw Action Fields

| Field | Value | Meaning |
|---|---|---|
| ws | 0 | No movement |
| ws | 1 | Forward |
| ws | 2 | Backward |
| ad | 0 | No movement |
| ad | 1 | Left |
| ad | 2 | Right |
| scs | 0 | No special action |
| scs | 1 | Jump |
| scs | 2 | Sneak |
| scs | 3 | Sprint |

Source: https://huggingface.co/datasets/KlingTeam/GameFactory-Dataset

## 3. Frame Alignment

- Dataset action entry 0 must be ignored.
- CSV frame numbers range from 1 to 1,999.
- Video decoder indices are zero-based.
- Expected alignment: CSV frame number = decoded frame index + 1.
- The final decoded frame index and action coverage must be verified against the actual video and metadata before integration.

## 4. DiT Action Mapping

The current DiT action IDs are:

- 0: MOVE_FORWARD
- 1: TURN_LEFT
- 2: TURN_RIGHT
- 3: PICK_OBJECT

The raw dataset controls do not directly match these four actions.

Backward, jump, sneak, sprint, simultaneous controls, and PICK_OBJECT mapping require an agreed strategy with the DiT developer.

## 5. Pending Validation

- Verify complete sample-10 archive integrity.
- Inspect original video and JSON pairs.
- Obtain a sample VAE latent file and its JSON metadata.
- Align actions with the 17-frame latent windows.
- Confirm action conversion with the DiT developer.

No raw dataset labels have been converted or modified.
