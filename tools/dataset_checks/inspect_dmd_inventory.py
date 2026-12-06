"""Step 1: inventory the files in a local DMD dataset folder."""

import argparse
import os
from collections import Counter, defaultdict
from pathlib import Path


def raise_scan_error(error):
    raise error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Path to the local dmd_data folder")
    root = parser.parse_args().dataset.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"Dataset folder does not exist: {root}")

    counts = Counter()
    examples = defaultdict(list)
    recording_roles = Counter()
    metadata_count = 0
    roles = {
        "_rgb_face.mp4": "RGB face video",
        "_rgb_body.mp4": "RGB body video",
        "_rgb_mosaic.avi": "RGB mosaic video",
        "_rgb_ann_drowsiness.json": "Drowsiness annotation",
    }

    try:
        for directory, subfolders, filenames in os.walk(root, onerror=raise_scan_error):
            subfolders.sort()
            for filename in sorted(filenames):
                if filename == ".DS_Store":
                    metadata_count += 1
                    continue

                path = Path(directory) / filename
                extension = path.suffix.lower() or "(no extension)"
                counts[extension] += 1
                if len(examples[extension]) < 2:
                    examples[extension].append(path.relative_to(root))

                for suffix, role in roles.items():
                    if filename.lower().endswith(suffix):
                        recording_roles[role] += 1
                        break
                else:
                    recording_roles["Other (review file examples)"] += 1
    except OSError as error:
        parser.exit(1, f"Could not complete the inventory: {error}\n")

    print(f"Dataset folder: {root}")
    print(f"Files excluding .DS_Store: {sum(counts.values())}")
    print(f"macOS .DS_Store files: {metadata_count}")

    print("\nFile types and example paths")
    for extension, count in sorted(counts.items()):
        print(f"  {extension}: {count}")
        for example in examples[extension]:
            print(f"    {example}")

    print("\nFile roles inferred from the observed filename endings")
    for role, count in sorted(recording_roles.items()):
        print(f"  {role}: {count}")


if __name__ == "__main__":
    main()
