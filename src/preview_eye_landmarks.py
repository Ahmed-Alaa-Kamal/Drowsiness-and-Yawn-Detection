import argparse
from pathlib import Path

import cv2
import mediapipe as mp

RIGHT_EYE = (33, 160, 158, 133, 153, 144)
LEFT_EYE = (362, 385, 387, 263, 373, 380)


def main():
    parser = argparse.ArgumentParser(description="Draw eye landmarks on one DMD frame.")
    parser.add_argument("video", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--frame", type=int, default=24)
    args = parser.parse_args()
    if args.frame < 0:
        parser.error("--frame must be zero or greater")
    if not args.model.is_file():
        parser.error(f"Model file not found: {args.model}")

    video = cv2.VideoCapture(str(args.video))
    try:
        if not video.isOpened():
            raise SystemExit(f"Could not open the video: {args.video}")

        for frame_number in range(args.frame + 1):
            success, frame = video.read()
            if not success:
                raise SystemExit(f"Could not read frame {frame_number}")
    finally:
        video.release()

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.model))
    )
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
        result = detector.detect(image)

    if not result.face_landmarks:
        raise SystemExit(f"No face landmarks detected on frame {args.frame}")

    points = result.face_landmarks[0]
    height, width = frame.shape[:2]
    for indices, color in ((RIGHT_EYE, (0, 255, 255)), (LEFT_EYE, (0, 255, 0))):
        for index in indices:
            point = points[index]
            pixel = (round(point.x * width), round(point.y * height))
            cv2.circle(frame, pixel, 3, color, -1)

    output = Path(f"eye_landmarks_frame_{args.frame}.png")
    if not cv2.imwrite(str(output), frame):
        raise SystemExit(f"Could not save {output}")
    print(f"Saved {output.resolve()} with six marked points per eye.")


if __name__ == "__main__":
    main()
