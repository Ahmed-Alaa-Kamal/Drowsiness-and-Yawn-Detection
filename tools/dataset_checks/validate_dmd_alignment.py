"""Validate face-video frame counts and drowsiness intervals before export."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path


def validate(root, annotation, ffprobe):
    data = json.loads(annotation.read_text(encoding="utf-8"))["openlabel"]
    camera = data["streams"]["face_camera"]
    metadata = camera["stream_properties"]
    expected_name = annotation.name.removesuffix("_ann_drowsiness.json") + "_face.mp4"
    video = annotation.with_name(expected_name)
    if root / camera["uri"] != video:
        raise ValueError("Face camera URI does not match the recording filename and folder")

    result = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=nb_read_frames",
         "-of", "default=noprint_wrappers=1:nokey=1", str(video)],
        capture_output=True, text=True, check=False,
    )
    if result.returncode or result.stderr.strip():
        raise ValueError(result.stderr.strip() or f"FFprobe exit code {result.returncode}")
    frames = int(result.stdout.strip())
    if frames <= 0 or frames != metadata["total_frames"]:
        raise ValueError(f"Decoded {frames} frames; JSON declares {metadata['total_frames']}")
    shift = metadata["sync"]["frame_shift"]
    if shift != 0:
        raise ValueError(f"Face-camera frame shift requires review: {shift}")

    labels_by_family = {"eyes_state": {}, "blinks": {}, "yawning": {}}
    for action in data["actions"].values():
        label = action["type"]
        family = label.split("/", 1)[0]
        if family not in labels_by_family:
            raise ValueError(f"Unexpected action label: {label}")
        labels = labels_by_family[family]
        for interval in action["frame_intervals"]:
            start, end = interval["frame_start"], interval["frame_end"]
            if not 0 <= start <= end < frames:
                raise ValueError(f"{label} interval {start}–{end} is outside frames 0–{frames - 1}")
            for frame in range(start, end + 1):
                if labels.setdefault(frame, label) != label:
                    raise ValueError(f"Conflicting {family} labels at frame {frame}")

    eye_states = labels_by_family["eyes_state"]
    undefined = sum(label == "eyes_state/undefined" for label in eye_states.values())
    return frames, undefined, frames - len(eye_states)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Path to the dmd_data folder")
    root = parser.parse_args().dataset.expanduser().resolve() / "dmd"
    if not root.is_dir():
        parser.error(f"Dataset directory does not exist: {root}")
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        parser.error("ffprobe was not found on PATH")

    annotations = sorted(root.rglob("*_rgb_ann_drowsiness.json"))
    if not annotations:
        parser.error("No DMD drowsiness annotations found")

    failures = 0
    for annotation in annotations:
        relative = annotation.relative_to(root)
        print(f"Checking {relative}", flush=True)
        try:
            frames, undefined, unlabeled = validate(root, annotation, ffprobe)
            print(f"  PASS | {frames} frames | {undefined} undefined eye-state"
                  f" frames | {unlabeled} unlabeled eye-state frames")
        except (OSError, KeyError, TypeError, ValueError) as error:
            failures += 1
            print(f"  REVIEW | {error}")

    print(f"Pairs checked: {len(annotations)}")
    print(f"Pairs passed: {len(annotations) - failures}")
    print(f"Pairs needing review: {failures}")


if __name__ == "__main__":
    main()
