# DMD drowsiness methods

The drowsiness experiment uses the local DMD subset of 16 RGB face recordings from 13 drivers. The frame-level annotations describe eye states, blinks, and yawns. These visible behaviors are used as drowsiness indicators. The local annotations contain no independent measure of driver alertness. Distraction will be evaluated separately using another dataset. The original DMD study describes the broader multi-camera collection and its synchronization methods. [Ortega et al., Sensors, 2022](https://doi.org/10.3390/s22072554)

Each face recording was paired with its OpenLABEL JSON and checked against the decoded frame count. Frame numbers link annotations to eye and mouth landmark measurements. FFprobe provides the frame timestamps used to report durations in seconds.

All recordings from a driver share one train, validation, or test split. Evaluate behavior detection on held-out drivers and report alert behavior separately.

## Temporal preprocessing export

The temporal pipeline reads each face video sequentially with OpenCV and derives eye aspect ratios (EAR), a mouth aspect ratio (MAR), and estimated head pose from MediaPipe landmarks and its face transform. Head pose follows the transform axes with yaw about Y, pitch about X, and roll about Z, expressed in degrees. Frame timestamps are relative to the first decoded frame. The source annotation JSONs do not declare FPS. The quality CSV records timestamp-derived video FPS and marks annotation FPS as `not_declared`.

Raw measurements remain in the frame CSV, with missing values represented by `nan`. The cleaning pass interpolates gaps bounded by valid measurements at most 0.12 seconds apart, then applies exponential smoothing with alpha 0.7. The CSV records the interpolation and validity flags for each signal. Interpolation uses the next observed value, so live evaluation needs either a matching short delay or a causal missing-data policy. Longer gaps remain masked and interrupt sustained-closure runs.

Driver calibration uses only the first 10 seconds of that driver's first processed recording. EAR is divided by the calibration period's 80th-percentile mean EAR, and MAR is centered by subtracting its calibration median. The calibration frames remain in the frame tables and are excluded from the window tables. Held-out drivers are calibrated from their own initial footage without labels. This evaluation assumes that comparable calibration footage is available at deployment.

The default eye windows span 1.5 seconds with a 0.5-second stride. Yawn windows span 6 seconds with a 2-second stride. Window targets come from annotation rows. Model inputs are the `feature_` columns, derived from measurements and face detection status. Closure uses a provisional normalized EAR threshold of 0.65, and high mouth opening uses a provisional raw MAR threshold of 0.35. The EAR-based PERCLOS proxy measures the fraction of valid observed time with normalized EAR at or below 0.20. It uses a geometric signal and should be reported as a proxy for pupil-based eyelid closure. Select and evaluate thresholds using the driver splits.
