from pathlib import Path
import argparse
import json
import sys
from collections import Counter

EXPECTED_ACTIONS = 17
EXPECTED_GROUPS = 4
EXPECTED_LATENT_SHAPE = (16, 5, 32, 32)


def validate(mapping_file, latent_root=None, check_tensors=False):
    errors = []
    warnings = []
    seen = set()
    checked = 0

    mapping_file = Path(mapping_file)
    latent_root = Path(latent_root) if latent_root else None

    if not mapping_file.is_file():
        print(f"ERROR: Mapping file not found: {mapping_file}")
        return 1

    records = []
    for line_number, line in enumerate(
        mapping_file.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            records.append((line_number, json.loads(line)))
        except json.JSONDecodeError as exc:
            errors.append(f"Line {line_number}: Invalid JSON: {exc}")

    if not records:
        errors.append("Mapping contains no records.")

    for line_number, record in records:
        checked += 1

        if not isinstance(record, dict):
            errors.append(f"Line {line_number}: Record must be a JSON object.")
            continue

        required = ("video_name", "window_id",
                    "input_frame_indices", "aligned_actions")

        missing = [key for key in required if key not in record]
        if missing:
            errors.append(
                f"Line {line_number}: Missing fields: {missing}"
            )
            continue

        video = record["video_name"]
        window = record["window_id"]

        if not isinstance(video, str) or not video.strip():
            errors.append(f"Line {line_number}: Invalid video_name.")
            continue

        if not isinstance(window, (str, int)) or isinstance(window, bool):
            errors.append(f"Line {line_number}: Invalid window_id.")
            continue

        key = (video, str(window))
        if key in seen:
            errors.append(f"Line {line_number}: Duplicate mapping {key}.")
        seen.add(key)

        frames = record["input_frame_indices"]
        actions = record["aligned_actions"]

        if not isinstance(frames, list):
            errors.append(f"Line {line_number}: Frame indices must be a list.")
        else:
            if len(frames) != 17:
                errors.append(
                    f"Line {line_number}: Expected 17 frame indices, "
                    f"found {len(frames)}."
                )

            if any(not isinstance(x, int) or isinstance(x, bool)
                   for x in frames):
                errors.append(
                    f"Line {line_number}: Frame indices must be integers."
                )
            elif any(frame < 0 for frame in frames):
                errors.append(
                    f"Line {line_number}: Frame indices cannot be negative."
                )
            elif any(b < a for a, b in zip(frames, frames[1:])):
                errors.append(
                    f"Line {line_number}: Frame indices are not strictly increasing."
                )
            else:
                for pos in range(1, len(frames)):
                    if frames[pos] == frames[pos - 1]:
                        is_trailing_padding = (
                            isinstance(actions, list)
                            and len(actions) == len(frames)
                            and all(
                                isinstance(actions[k], dict)
                                and actions[k].get("is_padding", False) is True
                                for k in range(pos, len(frames))
                            )
                        )
                        if not is_trailing_padding:
                            errors.append(
                                f"Line {line_number}: Frame indices are not strictly increasing."
                            )
                            break

        if not isinstance(actions, list):
            errors.append(f"Line {line_number}: aligned_actions must be a list.")
            continue

        if len(actions) != EXPECTED_ACTIONS:
            errors.append(
                f"Line {line_number}: Expected 17 action entries, "
                f"found {len(actions)}."
            )

        padding_started = False
        for index, entry in enumerate(actions):
            if not isinstance(entry, dict):
                errors.append(
                    f"Line {line_number}: Action entry {index} is not an object."
                )
                continue

            if "is_padding" in entry and not isinstance(
                entry["is_padding"], bool
            ):
                errors.append(
                    f"Line {line_number}: Entry {index} is_padding must be boolean."
                )
            elif entry.get("is_padding", False) is True:
                padding_started = True
            elif padding_started:
                errors.append(
                    f"Line {line_number}: Non-padding entry {index} follows padding."
                )

            if "action" not in entry:
                errors.append(
                    f"Line {line_number}: Entry {index} missing 'action'."
                )
            elif entry["action"] is not None and not isinstance(
                entry["action"], dict
            ):
                errors.append(
                    f"Line {line_number}: Entry {index} action must be "
                    "an object or null."
                )

            action = entry.get("action")
            if isinstance(action, dict):
                missing_action_fields = [
                    key for key in ("ws", "ad", "scs")
                    if key not in action
                ]

                has_position = (
                    "pos" in action
                    or all(key in action for key in (
                        "pos_x", "pos_y", "pos_z"
                    ))
                )

                if missing_action_fields:
                    errors.append(
                        f"Line {line_number}: Entry {index} missing "
                        f"action fields: {missing_action_fields}."
                    )

                if not has_position:
                    errors.append(
                        f"Line {line_number}: Entry {index} missing position."
                    )
                elif "pos" in action:
                    pos = action["pos"]
                    if (
                        not isinstance(pos, (list, tuple))
                        or len(pos) != 3
                        or any(
                            not isinstance(v, (int, float))
                            or isinstance(v, bool)
                            for v in pos
                        )
                    ):
                        errors.append(
                            f"Line {line_number}: Entry {index} has invalid pos."
                        )

            if entry.get("action") is None and not entry.get(
                "is_padding", False
            ):
                video_frame_index = entry.get("video_frame_index")
                is_reserved_initial = (
                    type(index) is int
                    and index == 0
                    and type(video_frame_index) is int
                    and video_frame_index == 0
                )
                if not is_reserved_initial:
                    errors.append(
                        f"Line {line_number}: Null action at entry {index} "
                        "is not marked as padding."
                    )

            if entry.get("is_padding", False) and entry.get("action") is not None:
                warnings.append(
                    f"Line {line_number}: Entry {index} is marked padding "
                    "but contains an action."
                )

        if len(actions) >= 17:
            groups = [
                actions[1:5], actions[5:9],
                actions[9:13], actions[13:17]
            ]
            for group_number, group in enumerate(groups, 1):
                if not any(
                    isinstance(item, dict) and item.get("action") is not None
                    for item in group
                ):
                    errors.append(
                        f"Line {line_number}: Group {group_number} "
                        "contains no real actions."
                    )

        if latent_root is not None:
            latent_path = latent_root / video / f"{window}.pt"
            if not latent_path.is_file():
                warnings.append(
                    f"Line {line_number}: Latent file missing: {latent_path}"
                )
            elif check_tensors:
                try:
                    import torch
                    latent = torch.load(
                        latent_path,
                        map_location="cpu",
                        weights_only=True
                    )
                    if latent.ndim == 5 and latent.shape[0] == 1:
                        latent = latent.squeeze(0)
                    if tuple(latent.shape) != EXPECTED_LATENT_SHAPE:
                        errors.append(
                            f"Line {line_number}: Invalid latent shape "
                            f"{tuple(latent.shape)}."
                        )
                except Exception as exc:
                    errors.append(
                        f"Line {line_number}: Could not load latent: {exc}"
                    )

    print("\n========== WORLD FORGE ALIGNMENT AUDIT ==========")
    print(f"Mapping file : {mapping_file}")
    print(f"Records read : {checked}")
    print(f"Unique pairs : {len(seen)}")
    print(f"Errors       : {len(errors)}")
    print(f"Warnings     : {len(warnings)}")
    print("\nAlignment convention: entries 1-16 are grouped; entry 0 "
          "is reserved/unverified.")
    print("No mappings or dataset files were modified.")

    for error in errors:
        print("[ERROR]", error)

    for warning in warnings:
        print("[WARNING]", warning)

    if errors:
        print("\nRESULT: FAILED")
        return 1

    print("\nRESULT: PASSED WITH WARNINGS" if warnings else "\nRESULT: PASSED")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mapping", required=True)
    parser.add_argument("--latent-root")
    parser.add_argument("--check-tensors", action="store_true")
    args = parser.parse_args()

    sys.exit(validate(
        args.mapping,
        args.latent_root,
        args.check_tensors
    ))
