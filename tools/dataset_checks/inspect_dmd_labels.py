"""List annotation types and their coverage across local DMD JSON files."""

import argparse
import json
from collections import Counter
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Path to the dmd_data folder")
    root = parser.parse_args().dataset.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"Dataset folder does not exist: {root}")

    paths = sorted(root.rglob("*.json"))
    records = Counter()
    coverage = Counter()
    issues = []

    for path in paths:
        file_records = Counter()
        try:
            with path.open(encoding="utf-8") as source:
                annotation = json.load(source)["openlabel"]

            for section in ("actions", "contexts", "objects", "events", "relations", "tags"):
                for entry in annotation.get(section, {}).values():
                    label = entry["type"]
                    if not isinstance(label, str) or not label.strip():
                        raise ValueError(f"Invalid type in {section}")
                    file_records[section, label] += 1
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            issues.append((path.relative_to(root), error))
            continue

        records.update(file_records)
        coverage.update(file_records.keys())

    print(f"JSON files found: {len(paths)}")
    print(f"JSON files inspected successfully: {len(paths) - len(issues)}")
    print("Section | Label type | JSON files containing it | Entries")
    for section, label in sorted(records):
        key = section, label
        print(f"{section} | {label} | {coverage[key]} | {records[key]}")

    print(f"JSON files with inspection errors: {len(issues)}")
    for path, error in issues:
        print(f"  {path}: {error}")


if __name__ == "__main__":
    main()
