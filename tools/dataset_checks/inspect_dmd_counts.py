"""Count drivers, session folders, recordings, and video files in local DMD."""

import argparse
import os
import re
from collections import defaultdict
from pathlib import Path

ASSET_NAME = re.compile(
    r"(?P<recording>.+_\d{4}-\d{2}-\d{2}T\d{2};\d{2};\d{2}[+-]\d{2};\d{2})"
    r"_rgb_(?:face\.mp4|body\.mp4|mosaic\.avi|ann_drowsiness\.json)"
)
VIDEO_EXTENSIONS = {".mp4", ".avi"}


def raise_scan_error(error):
    raise error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Path to the dmd_data folder")
    root = parser.parse_args().dataset.expanduser().resolve()
    data = root / "dmd"
    if not data.is_dir():
        parser.error(f"Expected a dmd subfolder in {root}")

    drivers = defaultdict(set)
    sessions = defaultdict(set)
    recordings = defaultdict(set)
    videos = defaultdict(int)
    all_videos = 0
    unclassified = []

    for directory, _, filenames in os.walk(root, onerror=raise_scan_error):
        for filename in sorted(filenames):
            path = Path(directory) / filename
            is_video = path.suffix.lower() in VIDEO_EXTENSIONS
            all_videos += int(is_video)
            if not is_video and path.suffix.lower() != ".json":
                continue

            relative = path.relative_to(root)
            match = ASSET_NAME.fullmatch(filename)
            if len(relative.parts) != 5 or relative.parts[0] != "dmd" or not match:
                unclassified.append(relative)
                continue

            _, group, driver, session, _ = relative.parts
            recording = match["recording"]
            if not recording.startswith(f"{group}_{driver}_{session}_"):
                unclassified.append(relative)
                continue

            drivers[group].add(driver)
            sessions[group].add((driver, session))
            recordings[group].add(recording)
            videos[group] += int(is_video)

    print("Group  Drivers  Session folders  Recordings  Videos")
    for group in sorted(drivers):
        print(f"{group:5}  {len(drivers[group]):7}  {len(sessions[group]):15}"
              f"  {len(recordings[group]):10}  {videos[group]:6}")
    print()
    print("Drivers (unique group and driver ID):", sum(map(len, drivers.values())))
    print("Session folders with recognized assets:", sum(map(len, sessions.values())))
    print("Timestamped recordings:", sum(map(len, recordings.values())))
    print("Video files in inventory:", all_videos)
    print("Video files assigned to recordings:", sum(videos.values()))
    print("Unclassified video or JSON files:", len(unclassified))
    for path in sorted(unclassified):
        print(f"  {path}")


if __name__ == "__main__":
    main()
