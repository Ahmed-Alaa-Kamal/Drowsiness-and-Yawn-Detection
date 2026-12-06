#!/bin/bash
set -euo pipefail

package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
root_dir="$(cd -- "$package_dir/.." && pwd -P)"
desktop_project="$HOME/Desktop/DEPI project/Preprocessing_drowisness"
python_bin="${DMD_PYTHON:-$desktop_project/.venv/bin/python}"
dataset_dir="${DMD_DATASET:-$desktop_project/dmd_data}"
model_file="${DMD_MODEL:-$root_dir/models/face_landmarker.task}"
output_dir="${DMD_OUTPUT:-$root_dir/data/processed}"
export PATH="$PATH:/opt/homebrew/bin:/usr/local/bin"

if [[ ! -x "$python_bin" ]]; then
    printf 'Python virtual environment not found at %s\n' "$python_bin" >&2
    exit 1
fi

exec "$python_bin" -B "$root_dir/src/preprocess_dmd.py" \
    "$dataset_dir" "$root_dir/data/labels" "$model_file" \
    --output "$output_dir" "$@"
