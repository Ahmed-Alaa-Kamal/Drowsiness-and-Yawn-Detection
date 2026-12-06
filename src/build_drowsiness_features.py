import argparse
import csv
import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from statistics import mean, pstdev

EXTRACTOR = Path(__file__).with_name("extract_drowsiness_features.py")
MEASUREMENTS = ("left_ear", "right_ear", "mouth_open_ratio")
EYE_STATES = ("open", "opening", "closing", "close")


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def driver_splits(drivers, seed):
    shuffled = sorted(drivers)
    random.Random(seed).shuffle(shuffled)
    holdout = max(1, round(len(shuffled) * 0.15))
    return {
        driver: ("test" if index < holdout else
                 "validation" if index < 2 * holdout else "train")
        for index, driver in enumerate(shuffled)
    }


def frame_times(ffprobe, video, expected_frames):
    result = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_frames",
         "-show_entries", "frame=best_effort_timestamp_time", "-of", "json", str(video)],
        capture_output=True, text=True, check=False,
    )
    if result.returncode or result.stderr.strip():
        raise ValueError(f"Could not read frame timestamps for {video.name}: {result.stderr.strip()}")
    try:
        times = [float(frame["best_effort_timestamp_time"])
                 for frame in json.loads(result.stdout)["frames"]]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Missing or invalid frame timestamps for {video.name}") from error
    if (len(times) != expected_frames or not all(map(math.isfinite, times))
            or any(second <= first for first, second in zip(times, times[1:]))):
        raise ValueError(f"Frame timestamps do not match the decoded frame sequence for {video.name}")
    return [time - times[0] for time in times]


def window_rows(rows, times, recording_id, driver_id, split, window_frames):
    for start in range(0, len(rows) - window_frames + 1, window_frames):
        window = rows[start:start + window_frames]
        end = start + window_frames - 1
        record = {
            "recording_id": recording_id, "driver_id": driver_id, "split": split,
            "start_frame": start, "end_frame": end,
            "start_time_s": round(times[start], 6), "end_time_s": round(times[end], 6),
            "feature_face_detected_fraction": mean(int(row["face_detected"]) for row in window),
        }
        for measurement in MEASUREMENTS:
            values = [float(row[measurement]) for row in window if row[measurement]]
            values = [value for value in values if math.isfinite(value)]
            record[f"feature_{measurement}_valid_fraction"] = len(values) / window_frames
            for name, statistic in (("mean", mean), ("std", pstdev), ("min", min), ("max", max)):
                record[f"feature_{measurement}_{name}"] = statistic(values) if values else ""

        known = [row["eye_state"] for row in window if row["eye_state"] in EYE_STATES]
        record["target_eye_state_known_fraction"] = len(known) / window_frames
        record["target_closed_fraction_of_known"] = known.count("close") / len(known) if known else ""
        record["target_blink_frame_fraction"] = mean(int(row["is_blink"]) for row in window)
        record["target_yawn_frame_fraction"] = sum(bool(row["yawn_type"]) for row in window) / window_frames
        yield record


def build(dataset, labels_dir, model, output, window_frames, seed):
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise ValueError("ffprobe was not found on PATH")
    face_suffix = "_rgb_face"
    videos = {}
    for video in sorted(dataset.rglob("*_rgb_face.mp4")):
        recording_id = video.stem.removesuffix(face_suffix)
        if recording_id in videos:
            raise ValueError(f"Duplicate recording ID: {recording_id}")
        videos[recording_id] = video
    labels = {path.stem: path for path in labels_dir.glob("*.csv")}
    if not videos or videos.keys() != labels.keys():
        raise ValueError(
            f"Missing labels: {sorted(videos.keys() - labels.keys())}; "
            f"missing videos: {sorted(labels.keys() - videos.keys())}"
        )

    drivers = {}
    for recording_id, video in videos.items():
        group, subject, _ = video.relative_to(dataset).parts[:-1]
        drivers[recording_id] = f"{group}/{subject}"
    if len(set(drivers.values())) < 3:
        raise ValueError("At least three drivers are required for driver-disjoint splits")
    splits = driver_splits(set(drivers.values()), seed)
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=".dmd-features-", dir=output.parent) as temp:
        staged = Path(temp) / "result"
        frames_dir = staged / "frame_features"
        frames_dir.mkdir(parents=True)
        windows = []
        quality = []
        for recording_id, video in videos.items():
            driver = drivers[recording_id]
            split = splits[driver]
            target = frames_dir / f"{recording_id}.csv"
            print(f"Extracting {recording_id} ({split})", flush=True)
            subprocess.run(
                [sys.executable, "-B", str(EXTRACTOR), str(video), str(model),
                 str(labels[recording_id]), "--output", str(target)],
                check=True,
            )
            with target.open(encoding="utf-8", newline="") as source:
                rows = list(csv.DictReader(source))
            times = frame_times(ffprobe, video, len(rows))
            recording_windows = list(window_rows(rows, times, recording_id, driver, split, window_frames))
            windows.extend(recording_windows)
            quality.append({
                "recording_id": recording_id, "driver_id": driver, "split": split,
                "frame_rows": len(rows), "frames_with_face": sum(int(row["face_detected"]) for row in rows),
                "frames_with_all_measurements": sum(
                    all(row[name] and math.isfinite(float(row[name])) for name in MEASUREMENTS)
                    for row in rows
                ),
                "undefined_eye_state_frames": sum(row["eye_state"] == "undefined" for row in rows),
                "window_rows": len(recording_windows),
                "tail_frames_excluded_from_windows": len(rows) % window_frames,
            })

        if not windows:
            raise ValueError("No complete windows. Choose a smaller --window-frames value.")
        write_csv(staged / "window_features.csv", list(windows[0]), windows)
        write_csv(staged / "feature_quality.csv", list(quality[0]), quality)
        write_csv(staged / "driver_splits.csv", ["driver_id", "split"], (
            {"driver_id": driver, "split": splits[driver]} for driver in sorted(splits)
        ))
        shutil.move(str(staged), str(output))

    print(f"Recordings: {len(quality)}")
    print(f"Frame rows: {sum(item['frame_rows'] for item in quality)}")
    print(f"Window rows: {len(windows)}")
    print(f"Drivers per split: {dict(Counter(splits.values()))}")
    print(f"Output: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="The dmd_data folder")
    parser.add_argument("labels", type=Path, help="Folder of aligned recording CSVs")
    parser.add_argument("model", type=Path, help="MediaPipe face landmark .task model")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--window-frames", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.window_frames < 1:
        parser.error("--window-frames must be positive")
    dataset = args.dataset.resolve() / "dmd"
    if not dataset.is_dir() or not args.labels.is_dir() or not args.model.is_file():
        parser.error("Check that the dataset, labels folder, and model exist")
    try:
        build(dataset, args.labels.resolve(), args.model.resolve(), args.output.resolve(),
              args.window_frames, args.seed)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Feature build failed: {error}\n")


if __name__ == "__main__":
    main()
