import argparse
import csv
from math import atan2, degrees, dist, hypot
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from preview_eye_landmarks import LEFT_EYE, RIGHT_EYE

REQUIRED_LABELS = {"frame_number", "eye_state", "is_blink", "yawn_type"}


def head_pose(transform):
    """Return yaw (Y), pitch (X), and roll (Z) for R = Rz @ Ry @ Rx."""
    matrix = np.asarray(transform, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        return (None, None, None)
    u, singular_values, vt = np.linalg.svd(matrix[:3, :3])
    rotation = u @ vt
    if singular_values[-1] < 1e-8 or np.linalg.det(rotation) < 0:
        return (None, None, None)
    horizontal = hypot(rotation[0, 0], rotation[1, 0])
    yaw = atan2(-rotation[2, 0], horizontal)
    if horizontal > 1e-8:
        pitch = atan2(rotation[2, 1], rotation[2, 2])
        roll = atan2(rotation[1, 0], rotation[0, 0])
    else:
        pitch = atan2(-rotation[1, 2], rotation[1, 1])
        roll = 0
    return tuple(map(degrees, (yaw, pitch, roll)))


def measure_openness(landmarks, width, height):
    def distance(first, second):
        a = landmarks[first]
        b = landmarks[second]
        return dist((a.x * width, a.y * height), (b.x * width, b.y * height))

    def eye_ratio(indices):
        outer, top_a, top_b, inner, bottom_b, bottom_a = indices
        eye_width = distance(outer, inner)
        if eye_width == 0:
            return None
        return (distance(top_a, bottom_a) + distance(top_b, bottom_b)) / (2 * eye_width)

    left_ear = eye_ratio(LEFT_EYE)
    right_ear = eye_ratio(RIGHT_EYE)
    mouth_width = distance(78, 308)
    mouth_ratio = distance(13, 14) / mouth_width if mouth_width else None
    return left_ear, right_ear, mouth_ratio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--head-pose", action="store_true", help="Export yaw, pitch, and roll in degrees")
    args = parser.parse_args()

    suffix = "_rgb_face"
    if not args.video.stem.endswith(suffix):
        parser.error("Expected a DMD video filename ending in _rgb_face")
    recording_id = args.video.stem.removesuffix(suffix)
    if args.labels.stem != recording_id:
        parser.error("The label CSV filename must match the video recording ID")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    with args.labels.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if not REQUIRED_LABELS.issubset(reader.fieldnames or ()):
            parser.error("CSV is missing required frame-label columns")
        labels = list(reader)
    if not labels or any(row["frame_number"] != str(i) for i, row in enumerate(labels)):
        parser.error("Expected consecutive label rows starting at frame 0")

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.model)),
        output_facial_transformation_matrixes=args.head_pose,
    )
    rows = []
    faces_detected = 0
    frames_with_measurements = 0
    video = cv2.VideoCapture(str(args.video))
    try:
        if not video.isOpened():
            raise SystemExit(f"Could not open video: {args.video}")
        with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
            for index, label in enumerate(labels):
                success, frame = video.read()
                if not success:
                    raise SystemExit(f"Could not read expected frame {index}")
                height, width = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = detector.detect(image)
                found = bool(result.face_landmarks)
                features = measure_openness(result.face_landmarks[0], width, height) if found else (
                    None, None, None
                )
                faces_detected += int(found)
                frames_with_measurements += int(all(value is not None for value in features))
                row = [
                    recording_id, index, int(found), *features,
                    label["eye_state"], label["is_blink"], label["yawn_type"],
                ]
                if args.head_pose:
                    transforms = result.facial_transformation_matrixes
                    row.extend(head_pose(transforms[0]) if len(transforms) else (None, None, None))
                rows.append(row)
                if (index + 1) % 500 == 0:
                    print(f"Processed {index + 1}/{len(labels)} frames", flush=True)
        if video.read()[0]:
            raise SystemExit("Video contains more decoded frames than the label CSV")
    finally:
        video.release()

    with args.output.open("x", newline="", encoding="utf-8") as destination:
        writer = csv.writer(destination)
        header = [
            "recording_id", "frame_number", "face_detected", "left_ear", "right_ear",
            "mouth_open_ratio", "eye_state", "is_blink", "yawn_type",
        ]
        if args.head_pose:
            header.extend(("yaw_deg", "pitch_deg", "roll_deg"))
        writer.writerow(header)
        writer.writerows(rows)

    print(f"Frame rows: {len(rows)}")
    print(f"Frames with face landmarks: {faces_detected}")
    print(f"Frames with all three measurements: {frames_with_measurements}")
    print(f"Output: {args.output.resolve()}")


if __name__ == "__main__":
    main()
