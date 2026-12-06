"""Check all local DMD videos for decode errors and exact duplicate files."""

import argparse
import hashlib
import os
import re
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

from inspect_dmd_counts import VIDEO_EXTENSIONS

NULL_TIMESTAMP_MESSAGE = re.compile(
    r"\[null @ [^\]]+\] Application provided invalid, non monotonically "
    r"increasing dts to muxer in stream \d+: -?\d+ >= -?\d+"
)

def raise_scan_error(error):
    raise error


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_decode(ffmpeg, path):
    result = subprocess.run(
        [
            ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
            "-xerror", "-err_detect", "explode", "-progress", "pipe:1",
            "-i", str(path), "-map", "0:V:0",
            "-f", "null", "-",
        ],
        capture_output=True, text=True, errors="replace", check=False,
    )
    messages = result.stderr.strip().splitlines()
    timestamp_count = sum(bool(NULL_TIMESTAMP_MESSAGE.fullmatch(line)) for line in messages)
    other_errors = [line for line in messages if not NULL_TIMESTAMP_MESSAGE.fullmatch(line)]
    if result.returncode:
        status = f"FFmpeg exited with status {result.returncode}"
        return "\n".join([status, *other_errors]), timestamp_count
    if other_errors:
        return "\n".join(other_errors), timestamp_count
    frames = [
        int(value) for line in result.stdout.splitlines()
        for key, _, value in [line.partition("=")]
        if key == "frame" and value.strip().isdigit()
    ]
    if not frames or max(frames) == 0:
        return "No video frames decoded", timestamp_count
    if "progress=end" not in result.stdout.splitlines():
        return "FFmpeg did not report end of decode", timestamp_count
    return None, timestamp_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Path to the dmd_data folder")
    root = parser.parse_args().dataset.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"Dataset folder does not exist: {root}")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        parser.error("FFmpeg was not found on PATH. Run this in a Terminal with ffmpeg available.")

    videos = sorted(
        Path(directory) / name
        for directory, _, filenames in os.walk(root, onerror=raise_scan_error)
        for name in filenames
        if Path(name).suffix.lower() in VIDEO_EXTENSIONS
    )
    if not videos:
        parser.error(f"No .mp4 or .avi files found under {root}")

    errors = []
    timestamp_notes = []
    hash_errors = []
    hashes = defaultdict(list)
    for index, path in enumerate(videos, start=1):
        relative = path.relative_to(root)
        print(f"[{index}/{len(videos)}] {relative}", flush=True)
        try:
            hashes[fingerprint(path)].append(relative)
        except OSError as error:
            hash_errors.append((relative, str(error)))

        timestamp_count = 0
        try:
            if path.stat().st_size:
                issue, timestamp_count = check_decode(ffmpeg, path)
            else:
                issue = "Empty file"
        except OSError as error:
            issue = str(error)
        if issue:
            errors.append((relative, issue))
        if timestamp_count:
            timestamp_notes.append((relative, timestamp_count))

    duplicates = [paths for paths in hashes.values() if len(paths) > 1]
    print(f"Video files found: {len(videos)}")
    print(f"Videos that passed the decode check: {len(videos) - len(errors)}")
    print(f"Videos with read or decode errors: {len(errors)}")
    print(f"Videos with null-output timestamp messages: {len(timestamp_notes)}")
    print(f"Exact duplicate groups: {len(duplicates)}")
    print(f"Files with fingerprint errors: {len(hash_errors)}")
    for path, issue in errors:
        print(f"  Decode issue | {path} | {issue}")
    for path, count in timestamp_notes:
        print(f"  Null-output timestamp messages | {path} | {count}")
    for path, issue in hash_errors:
        print(f"  Fingerprint issue | {path} | {issue}")
    for index, paths in enumerate(duplicates, start=1):
        print(f"  Duplicate group {index}")
        for path in paths:
            print(f"    {path}")


if __name__ == "__main__":
    main()
