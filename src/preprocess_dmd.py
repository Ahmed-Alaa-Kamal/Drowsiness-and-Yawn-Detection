import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
import csv
import json
import math
from pathlib import Path
import shutil
from statistics import mean, median, pstdev, quantiles
import subprocess
import sys
import tempfile

from build_drowsiness_features import EXTRACTOR, driver_splits, frame_times, write_csv

SIGNALS = ("left_ear", "right_ear", "mouth_open_ratio", "yaw_deg", "pitch_deg", "roll_deg")
ALIGNER = Path(__file__).with_name("align_annotations.py")
NAN = float("nan")


def clean_signal(values, times, max_gap, alpha, circular=False):
    """Fill bounded short gaps, then smooth valid runs with a causal EMA."""
    cleaned = values.copy()
    interpolated = [False] * len(values)
    index = 0
    while index < len(values):
        if math.isfinite(values[index]):
            index += 1
            continue
        start = index
        while index < len(values) and not math.isfinite(values[index]):
            index += 1
        if start == 0 or index == len(values) or times[index] - times[start - 1] > max_gap:
            continue
        left, right = values[start - 1], values[index]
        difference = (right - left + 180) % 360 - 180 if circular else right - left
        span = times[index] - times[start - 1]
        for gap_index in range(start, index):
            weight = (times[gap_index] - times[start - 1]) / span
            cleaned[gap_index] = left + weight * difference
            interpolated[gap_index] = True

    previous = NAN
    for index, value in enumerate(cleaned):
        if math.isfinite(value) and math.isfinite(previous):
            delta = (value - previous + 180) % 360 - 180 if circular else value - previous
            value = previous + alpha * delta
        if circular and math.isfinite(value):
            value = (value + 180) % 360 - 180
        cleaned[index] = previous = value
    return cleaned, interpolated


def parse_signal(row, key):
    value = float(row[key]) if row[key] else NAN
    return value if math.isfinite(value) else NAN


def prepare_frames(raw, times, driver, split, baseline, args):
    source = {key: [parse_signal(row, key) for row in raw] for key in SIGNALS}
    ear = [mean((left, right)) for left, right in zip(source["left_ear"], source["right_ear"])]
    source["mean_ear"] = ear
    cutoff = bisect_left(times, args.calibration_seconds) if baseline is None else 0
    if baseline is None:
        observed_ear = [value for value in ear[:cutoff] if math.isfinite(value) and value > 0]
        observed_mar = [value for value in source["mouth_open_ratio"][:cutoff] if math.isfinite(value)]
        if min(len(observed_ear), len(observed_mar)) < 10 or cutoff == len(times):
            raise ValueError(f"Insufficient initial calibration data for {driver}")
        baseline = (quantiles(observed_ear, n=5, method="inclusive")[3], median(observed_mar))
    ear_reference, mar_reference = baseline

    cleaned = {}
    masks = {}
    for key, values in source.items():
        pieces = [clean_signal(values[part], times[part], args.max_gap_seconds, args.smoothing_alpha,
                               circular=key.endswith("_deg"))
                  for part in (slice(0, cutoff), slice(cutoff, None))]
        cleaned[key] = pieces[0][0] + pieces[1][0]
        masks[key] = pieces[0][1] + pieces[1][1]

    frames = []
    previous_ear = NAN
    for index, original in enumerate(raw):
        row = dict(original, driver_id=driver, split=split, timestamp_s=times[index],
                   calibration_frame=int(index < cutoff), mean_ear=ear[index])
        for key in source:
            row[key] = source[key][index]
            row[f"{key}_clean"] = cleaned[key][index]
            row[f"{key}_interpolated"] = int(masks[key][index])
            row[f"{key}_valid"] = int(math.isfinite(cleaned[key][index]))
        relative_ear = row["mean_ear_clean"] / ear_reference
        row["ear_normalized"] = relative_ear
        row["mar_normalized"] = row["mouth_open_ratio_clean"] - mar_reference
        row["ear_velocity_per_s"] = (
            (relative_ear - previous_ear) / (times[index] - times[index - 1])
            if index and index != cutoff else NAN
        )
        previous_ear = relative_ear
        frames.append(row)
    return frames, baseline, cutoff


def longest_run(flags, weights):
    longest = current = 0.0
    for active, seconds in zip(flags, weights):
        current = current + seconds if active else 0.0
        longest = max(longest, current)
    return longest


def make_windows(frames, times, cutoff, seconds, stride, args):
    if cutoff >= len(times):
        return
    earliest = times[cutoff]
    previous_range = None
    for index in range(max(0, math.floor((times[-1] - earliest - seconds + 1e-9) / stride) + 1)):
        start_time = earliest + index * stride
        end_time = start_time + seconds
        start = bisect_right(times, start_time + 1e-9, cutoff) - 1
        end = bisect_left(times, end_time - 1e-9, start)
        if start == end or (start, end) == previous_range:
            continue
        previous_range = start, end
        rows = frames[start:end]
        weights = [
            max(0.0, min(times[i + 1], end_time) - max(times[i], start_time))
            for i in range(start, end)
        ]
        ears = [row["ear_normalized"] for row in rows]
        mouths = [row["mouth_open_ratio_clean"] for row in rows]
        velocities = [row["ear_velocity_per_s"] for row in rows if math.isfinite(row["ear_velocity_per_s"])]
        valid_ears = [value for value in ears if math.isfinite(value)]
        valid_mouths = [value for value in mouths if math.isfinite(value)]
        closed = [math.isfinite(value) and value < args.eye_threshold for value in ears]
        perclos_closed = [math.isfinite(value) and value <= args.perclos_threshold for value in ears]
        high_mar = [math.isfinite(value) and value > args.yawn_threshold for value in mouths]
        ear_seconds = sum(weight for value, weight in zip(ears, weights) if math.isfinite(value))
        mouth_seconds = sum(weight for value, weight in zip(mouths, weights) if math.isfinite(value))
        known = [row for row in rows if row["eye_state"] in {"open", "close", "opening", "closing"}]
        yield {
            **{key: rows[0][key] for key in ("recording_id", "driver_id", "split")},
            "start_frame": start, "end_frame": end - 1,
            "start_time_s": round(start_time, 6), "end_time_s_exclusive": round(end_time, 6),
            "feature_face_detected_fraction": mean(row["face_detected"] for row in rows),
            "feature_ear_valid_seconds": ear_seconds,
            "feature_mar_valid_seconds": mouth_seconds,
            "feature_ear_mean": mean(valid_ears) if valid_ears else NAN,
            "feature_ear_min": min(valid_ears, default=NAN),
            "feature_ear_std": pstdev(valid_ears) if valid_ears else NAN,
            "feature_eye_closed_frames": sum(closed) if valid_ears else NAN,
            "feature_longest_eye_closure_s": longest_run(closed, weights) if valid_ears else NAN,
            "feature_perclos_ear_proxy": (
                sum(w for flag, w in zip(perclos_closed, weights) if flag) / ear_seconds
                if ear_seconds else NAN
            ),
            "feature_ear_velocity_mean_abs_per_s": mean(map(abs, velocities)) if velocities else NAN,
            "feature_mar_max": max(valid_mouths, default=NAN),
            "feature_mar_normalized_max": max(
                (row["mar_normalized"] for row in rows if math.isfinite(row["mar_normalized"])),
                default=NAN,
            ),
            "feature_mar_above_threshold_s": (
                sum(w for flag, w in zip(high_mar, weights) if flag) if valid_mouths else NAN
            ),
            "target_eye_state_known_fraction": len(known) / len(rows),
            "target_closed_fraction_of_known": (
                mean(row["eye_state"] == "close" for row in known) if known else NAN
            ),
            "target_blink_fraction": mean(int(row["is_blink"]) for row in rows),
            "target_yawn_fraction": mean(bool(row["yawn_type"]) for row in rows),
            "target_yawn_with_hand_fraction": mean(row["yawn_type"] == "with_hand" for row in rows),
            "target_yawn_without_hand_fraction": mean(row["yawn_type"] == "without_hand" for row in rows),
        }


def build(args):
    root = args.dataset.resolve() / "dmd"
    annotations = sorted(root.rglob("*_rgb_ann_drowsiness.json"))
    if not annotations or not args.labels.is_dir() or not args.model.is_file():
        raise ValueError("Check the dataset, aligned label folder, and MediaPipe model paths")
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise ValueError("FFprobe is required on PATH")
    recordings = {}
    for annotation in annotations:
        group, subject, _, _ = annotation.relative_to(root).parts
        recording_id = annotation.name.removesuffix("_rgb_ann_drowsiness.json")
        if recording_id in recordings:
            raise ValueError(f"Duplicate recording ID: {recording_id}")
        recordings[recording_id] = (f"{group}/{subject}", annotation)
    labels = {path.stem: path for path in args.labels.glob("*.csv")}
    if recordings.keys() != labels.keys():
        raise ValueError("The annotation and aligned CSV recording IDs differ")
    expected_videos = {
        annotation.with_name(f"{recording_id}_rgb_face.mp4")
        for recording_id, (_, annotation) in recordings.items()
    }
    actual_videos = set(root.rglob("*_rgb_face.mp4"))
    if expected_videos != actual_videos:
        paths = sorted((expected_videos ^ actual_videos))
        raise ValueError(f"Unpaired face videos or annotations: {paths}")
    if args.recording and args.recording not in recordings:
        raise ValueError(f"Unknown pilot recording: {args.recording}")
    splits = driver_splits({driver for driver, _ in recordings.values()}, args.seed)
    if args.output.exists():
        raise ValueError(f"Output already exists: {args.output}")

    baselines = {}
    quality = []
    eye_windows, yawn_windows = [], []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".dmd-preprocess-", dir=args.output.parent) as directory:
        work = Path(directory)
        staged = work / "result"
        frame_dir = staged / "frame_features"
        frame_dir.mkdir(parents=True)
        for recording_id, (driver, annotation) in sorted(recordings.items()):
            if args.recording and recording_id != args.recording:
                continue
            print(f"Processing {recording_id}", flush=True)
            video = annotation.with_name(f"{recording_id}_rgb_face.mp4")
            metadata = json.loads(annotation.read_text(encoding="utf-8"))["openlabel"]
            camera = metadata["streams"]["face_camera"]
            properties = camera["stream_properties"]
            if root / camera["uri"] != video or properties["sync"]["frame_shift"] != 0:
                raise ValueError(f"Face URI or frame shift requires review for {recording_id}")
            expected = properties["total_frames"]
            if expected < 2:
                raise ValueError(f"At least two annotated frames are required for {recording_id}")
            times = frame_times(ffprobe, video, expected)
            fps = (len(times) - 1) / (times[-1] - times[0])
            annotation_fps = properties.get("fps", properties.get("frame_rate"))
            fps_status = "not_declared"
            if annotation_fps is not None:
                fps_status = "match" if math.isclose(fps, float(annotation_fps), rel_tol=.01) else "mismatch"
                if fps_status == "mismatch":
                    raise ValueError(f"Annotation FPS differs from timestamp-derived FPS for {recording_id}")

            checked_labels = work / f"{recording_id}_checked_labels.csv"
            alignment = subprocess.run(
                [sys.executable, "-B", str(ALIGNER), str(annotation), "--frames", str(expected),
                 "--include-yawns", "--output", str(checked_labels)],
                capture_output=True, text=True, check=False,
            )
            if alignment.returncode:
                raise ValueError(f"Could not align {recording_id}: {alignment.stderr.strip()}")
            if "Selected annotation indices outside video: []" not in alignment.stdout:
                raise ValueError(f"Annotation indices outside the face video for {recording_id}")
            with checked_labels.open(newline="", encoding="utf-8") as checked, labels[recording_id].open(
                newline="", encoding="utf-8"
            ) as supplied:
                if list(csv.DictReader(checked)) != list(csv.DictReader(supplied)):
                    raise ValueError(f"Aligned label CSV differs from the JSON for {recording_id}")

            raw_path = work / f"{recording_id}.csv"
            subprocess.run(
                [sys.executable, "-B", str(EXTRACTOR), str(video), str(args.model),
                 str(labels[recording_id]), "--output", str(raw_path), "--head-pose"], check=True,
            )
            with raw_path.open(newline="", encoding="utf-8") as source:
                raw = list(csv.DictReader(source))
            if len(raw) != len(times):
                raise ValueError(f"Frame features and timestamps differ in length for {recording_id}")
            for row in raw:
                row["face_detected"] = int(row["face_detected"])
            frames, baseline, cutoff = prepare_frames(raw, times, driver, splits[driver],
                                                      baselines.get(driver), args)
            baselines[driver] = baseline
            write_csv(frame_dir / f"{recording_id}.csv", list(frames[0]), frames)
            eyes = list(make_windows(frames, times, cutoff, args.eye_seconds, args.eye_stride, args))
            yawns = list(make_windows(frames, times, cutoff, args.yawn_seconds, args.yawn_stride, args))
            eye_windows.extend(eyes)
            yawn_windows.extend(yawns)
            quality.append({
                "recording_id": recording_id, "driver_id": driver, "split": splits[driver],
                "frame_rows": len(frames), "timestamp_derived_fps": round(fps, 6),
                "annotation_fps": annotation_fps, "annotation_fps_check": fps_status,
                "frames_with_face": sum(row["face_detected"] for row in frames),
                "ear_interpolated_frames": sum(row["mean_ear_interpolated"] for row in frames),
                "ear_masked_frames": sum(not row["mean_ear_valid"] for row in frames),
                "mar_interpolated_frames": sum(row["mouth_open_ratio_interpolated"] for row in frames),
                "mar_masked_frames": sum(not row["mouth_open_ratio_valid"] for row in frames),
                "calibration_frames": cutoff, "driver_ear_reference": baseline[0],
                "driver_mar_reference": baseline[1], "eye_windows": len(eyes),
                "yawn_windows": len(yawns),
            })
        for name, rows in (("eye_windows", eye_windows), ("yawn_windows", yawn_windows),
                           ("feature_quality", quality)):
            if not rows:
                raise ValueError(f"No rows for {name}; check duration settings")
            write_csv(staged / f"{name}.csv", list(rows[0]), rows)
        write_csv(staged / "driver_splits.csv", ["driver_id", "split"],
                  ({"driver_id": driver, "split": split} for driver, split in sorted(splits.items())))
        config = {key: value for key, value in vars(args).items() if not isinstance(value, Path)}
        (staged / "preprocessing_settings.json").write_text(json.dumps(config, indent=2) + "\n")
        if args.output.exists():
            raise ValueError(f"Output already exists: {args.output}")
        staged.rename(args.output)

    counts = Counter(item["annotation_fps_check"] for item in quality)
    print(f"Recordings: {len(quality)} | Frame rows: {sum(item['frame_rows'] for item in quality)}")
    print(f"Eye windows: {len(eye_windows)} | Yawn windows: {len(yawn_windows)}")
    print(f"Annotation FPS checks: {dict(counts)}")
    print(f"Output: {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--recording", help="Export a single recording for pilot verification")
    for flag, default in (
        ("eye-seconds", 1.5), ("eye-stride", .5), ("yawn-seconds", 6.0), ("yawn-stride", 2.0),
        ("calibration-seconds", 10.0), ("max-gap-seconds", .12), ("smoothing-alpha", .7),
        ("eye-threshold", .65), ("perclos-threshold", .20), ("yawn-threshold", .35),
    ):
        parser.add_argument("--" + flag, type=float, default=default)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    numeric_values = [value for value in vars(args).values() if isinstance(value, float)]
    if not all(math.isfinite(value) and value > 0 for value in numeric_values):
        parser.error("Time, smoothing, and threshold settings must be positive and finite")
    if args.smoothing_alpha > 1 or args.eye_stride >= args.eye_seconds or args.yawn_stride >= args.yawn_seconds:
        parser.error("Smoothing alpha must be at most 1 and strides must be shorter than windows")
    args.output = args.output.resolve()
    try:
        build(args)
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Preprocessing failed: {error}\n")


if __name__ == "__main__":
    main()
