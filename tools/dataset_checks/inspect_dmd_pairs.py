"""Check which videos and annotations belong to each local DMD recording."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from inspect_dmd_counts import ASSET_NAME

LOCAL_ROLES = ("face.mp4", "body.mp4", "mosaic.avi", "ann_drowsiness.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Path to the dmd_data folder")
    root = parser.parse_args().dataset.expanduser().resolve() / "dmd"
    if not root.is_dir():
        parser.error(f"Dataset directory does not exist: {root}")

    files = {path.relative_to(root) for path in root.rglob("*") if path.is_file()}
    recordings = defaultdict(dict)
    for path in sorted(files):
        match = ASSET_NAME.fullmatch(path.name)
        if not match or len(path.parts) != 4:
            continue
        recording = match["recording"]
        if not recording.startswith("_".join(path.parts[:-1]) + "_"):
            continue
        role = path.name.removeprefix(recording + "_rgb_")
        recordings[path.parent, recording][role] = path

    missing = []
    reference_issues = []
    missing_by_stream = Counter()
    complete = 0

    for (folder, recording), assets in sorted(recordings.items()):
        absent = [role for role in LOCAL_ROLES if role not in assets]
        if absent:
            missing.extend(folder / f"{recording}_rgb_{role}" for role in absent)
        else:
            complete += 1

        annotation = assets.get("ann_drowsiness.json")
        if annotation is None:
            continue
        try:
            with (root / annotation).open(encoding="utf-8") as source:
                streams = json.load(source)["openlabel"]["streams"]
            for stream, info in streams.items():
                reference = PurePosixPath(info["uri"])
                if reference.parent != PurePosixPath(folder) or not reference.name.startswith(
                    recording + "_rgb_"
                ):
                    reference_issues.append(f"{annotation} | {stream} | recording mismatch | {reference}")
                elif reference not in files:
                    missing_by_stream[stream] += 1
                    reference_issues.append(f"{annotation} | {stream} | missing target | {reference}")
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            reference_issues.append(f"{annotation} | could not check stream references | {error}")

    print(f"Recordings checked: {len(recordings)}")
    print(f"Recordings with all four observed local file roles: {complete}")
    print(f"Missing files among those roles: {len(missing)}")
    for path in missing:
        print(f"  {path}")

    print(f"Annotation stream reference issues: {len(reference_issues)}")
    for stream, count in sorted(missing_by_stream.items()):
        print(f"  {stream} missing targets: {count}")
    for issue in reference_issues:
        print(f"  {issue}")


if __name__ == "__main__":
    main()
