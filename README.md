# Driver Drowsiness and Yawn Detection (DMD)

This DEPI graduation project uses RGB face video to detect observable drowsiness indicators: eye closure, blinks, and yawns. The DMD annotations describe visible behaviors and provide no independent alertness score. The distraction experiment uses a separate dataset.

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/` | Preprocessing, training, alert rule, evaluation, and live demo scripts. Run them from the repository root. |
| `tools/dataset_checks/` | Dataset inspection and annotation alignment validation scripts. |
| `scripts/run_preprocessing.command` | Mac launcher for the full preprocessing run. |
| `docs/DMD_methods.md` | Preprocessing and feature definitions. |
| `data/raw/` | Raw DMD videos and OpenLABEL JSONs. Not tracked. |
| `data/labels/` | The 16 aligned per-frame annotation CSVs used as preprocessing input. |
| `data/processed/` | Preprocessing output: frame features, eye and yawn windows, quality checks, driver splits, and settings. |
| `models/` | Trained eye and yawn models and the MediaPipe face landmark model. |

## Setup

```
pip install -r requirements.txt
```

Preprocessing also needs FFprobe (FFmpeg) on the PATH.

## Pipeline

1. Preprocessing: `bash scripts/run_preprocessing.command`. It reads videos and JSONs from `~/Desktop/DEPI project/Preprocessing_drowisness/dmd_data`, Python from that project's `.venv`, and the model from `models/face_landmarker.task`. Override with `DMD_DATASET`, `DMD_PYTHON`, `DMD_MODEL`, or `DMD_OUTPUT`. The output folder must not exist, so move `data/processed` first. Expect 16 recordings and 88,222 frame rows.
2. Train: `python src/train_eye_closure.py` and `python src/train_yawn.py`. They write `models/eye_model.joblib` and `models/yawn_model.joblib`. Add `--final` to also report test results.
3. Evaluate alerts: `python src/evaluate_alerts.py` (validation split) or `python src/evaluate_alerts.py --final` (test split).
4. Live demo: `python src/live_camera.py`. It reads its calibration and threshold settings from `data/processed/preprocessing_settings.json`.

## Data

Start with `data/processed/eye_windows.csv` for eye closure and blink models, or `data/processed/yawn_windows.csv` for a yawn model. Use the `feature_` columns as inputs and the matching `target_` column as the outcome. Use `split` to select train, validation, or test rows, and keep identifiers and time bounds for tracing predictions.

| File | Contents |
| --- | --- |
| `eye_windows.csv` | 5,627 overlapping windows of 1.5 s with a 0.5 s stride. |
| `yawn_windows.csv` | 1,375 overlapping windows of 6 s with a 2 s stride. |
| `frame_features/*.csv` | 16 CSVs with 88,222 frame rows. |
| `driver_splits.csv` | 13 drivers: 9 train, 2 validation, 2 test. |
| `feature_quality.csv` | Per-recording checks. Face landmarks were found in 88,004 of 88,222 frames (99.75%). |
| `preprocessing_settings.json` | Window lengths, strides, calibration settings, thresholds, and split seed. |

In the frame CSVs, `eye_state` is `open`, `close`, `opening`, `closing`, or `undefined`. `is_blink` is 0 or 1. `yawn_type` is `with_hand`, `without_hand`, or blank. The `*_interpolated` and `*_valid` flags distinguish filled values and remaining gaps. Window `start_frame` and `end_frame` are inclusive, and `end_time_s_exclusive` marks the window boundary.

## Method summary

Frame indices start at 0 and annotations were aligned to decoded frames with FFprobe timestamps. OpenCV reads each video sequentially, and MediaPipe supplies facial landmarks and a pose transform. Per frame the export holds left, right, and mean eye aspect ratio, mouth aspect ratio (`mouth_open_ratio`), and yaw, pitch, and roll in degrees. Missing detections keep their labels and timestamps with `NaN` measurements.

Gaps of at most 0.12 s are interpolated and valid runs are smoothed with an exponential filter (alpha 0.7). Calibration uses the first 10 seconds of each driver's first processed recording: mean EAR is divided by the 80th-percentile calibration EAR and MAR is centered by its calibration median. Calibration frames are excluded from the window export. Evaluation on held-out drivers assumes comparable calibration footage at deployment. See `docs/DMD_methods.md` for feature definitions.

[DMD dataset paper](https://doi.org/10.3390/s22072554) · [EAR/MAR moving-window study](https://www.mdpi.com/2313-433X/9/5/91)
