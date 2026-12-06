import json
import os
import time
import urllib.request
from bisect import bisect_left, bisect_right
from types import SimpleNamespace

import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd

from alert_rule import AlertParams, run_alert_rule
from extract_drowsiness_features import head_pose, measure_openness
from preprocess_dmd import make_windows, prepare_frames
from train_yawn import DATA_DIR, extra_features

import threading

try:
    import winsound
except ImportError:
    winsound = None


def beep():
    if winsound:
        threading.Thread(target=winsound.Beep, args=(1200, 400), daemon=True).start()
    else:
        print("\a", end="", flush=True)

with open(f"{DATA_DIR}/preprocessing_settings.json") as settings_file:
    ARGS = SimpleNamespace(**json.load(settings_file))
PARAMS = AlertParams(closure_s=1.5, use_eye_model=True, ear_threshold=ARGS.eye_threshold, mouth_threshold=ARGS.yawn_threshold)
TRAIN_FPS, BUFFER_S, CHECK_S = 29.76, 15.0, 0.25
HEAD_DEG, HEAD_S, LOST_S = 25.0, 1.5, 2.0
TASK = "models/face_landmarker.task"
URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/" + TASK
LABELS = dict(recording_id="live", eye_state="", is_blink="0", yawn_type="")


def numbers(result, width, height):
    values = dict.fromkeys(("left_ear", "right_ear", "mouth_open_ratio", "yaw_deg", "pitch_deg", "roll_deg"))
    found = bool(result.face_landmarks)
    if found:
        values.update(zip(("left_ear", "right_ear", "mouth_open_ratio"),
                          measure_openness(result.face_landmarks[0], width, height)))
        if len(result.facial_transformation_matrixes):
            values.update(zip(("yaw_deg", "pitch_deg", "roll_deg"), head_pose(result.facial_transformation_matrixes[0])))
    return dict(LABELS, face_detected=int(found), **{k: "" if v is None else repr(v) for k, v in values.items()})


def newest_window(frames, times, seconds):
    i = bisect_right(times, times[-1] - seconds) - 1
    if i < 0:
        return None, None
    w = next(make_windows(frames[i:], times[i:], 0, seconds, seconds, ARGS), None)
    if w is None:
        return None, None
    rows = frames[i:][w["start_frame"]:w["end_frame"] + 1]
    return {k: v for k, v in w.items() if k.startswith("feature_")}, rows


def tail_seconds(mask, times):
    if not mask[-1]:
        return 0.0
    i = len(mask) - 1
    while i > 0 and mask[i - 1]:
        i -= 1
    return times[-1] - times[i]


class Live:
    def __init__(self):
        self.eye, self.yawn = joblib.load("models/eye_model.joblib"), joblib.load("models/yawn_model.joblib")
        self.alerts, self.state, self.eye_p, self.yawn_p, self.why = 0, "CALIBRATING", np.nan, np.nan, ""
        self.restart()

    def restart(self):
        self.raw, self.times, self.baseline, self.t0 = [], [], None, None
        self.eye_hist, self.yawn_hist = [], []
        self.pitch0, self.head = None, np.nan
        self.next_check = self.next_eye = self.next_yawn = 0.0

    def update(self, t, row):
        self.t0 = t if self.t0 is None else self.t0
        self.raw.append(row)
        self.times.append(t - self.t0)
        now = self.times[-1]
        if now < self.next_check:
            return self.state
        self.next_check = now + CHECK_S

        if self.baseline is None:
            if now < ARGS.calibration_seconds + 0.5:
                return self.state
            try:
                frames, self.baseline, cutoff = prepare_frames(self.raw, self.times, "live", "live", None, ARGS)
                self.pitch0 = float(np.nanmedian([r["pitch_deg_clean"] for r in frames[:cutoff]]))
            except ValueError:
                self.restart()
                return self.state
        keep = bisect_left(self.times, now - BUFFER_S)
        del self.raw[:keep], self.times[:keep]

        frames = prepare_frames(self.raw, self.times, "live", "live", self.baseline, ARGS)[0]
        fps = (len(frames) - 1) / (self.times[-1] - self.times[0])
        for seconds, name in ((1.5, "eye"), (6.0, "yawn")):
            due = now >= getattr(self, f"next_{name}")
            if not due or now - seconds < ARGS.calibration_seconds:
                continue
            f, rows = newest_window(frames, self.times, seconds)
            if f is None:
                continue
            f["feature_eye_closed_frames"] *= TRAIN_FPS / fps
            if name == "yawn":
                f.update(extra_features(pd.DataFrame(rows)))
            pack = getattr(self, name)
            p = pack["model"].predict_proba(pd.DataFrame([f])[pack["features"]].fillna(0))[0, 1]
            setattr(self, f"{name}_p", p)
            setattr(self, f"next_{name}", now + (0.5 if name == "eye" else 2.0))
            hist = self.eye_hist if name == "eye" else self.yawn_hist
            hist.append((now, p))
            del hist[:-40]

        F = pd.DataFrame(frames)
        t_, ear, ok = F.timestamp_s.values, F.ear_normalized.values, F.mean_ear_valid.values
        ee, ep = np.array([a for a, _ in self.eye_hist]), np.array([b for _, b in self.eye_hist])
        ye, yp = np.array([a for a, _ in self.yawn_hist]), np.array([b for _, b in self.yawn_hist])
        found = run_alert_rule(t_, ear, ok, F.mar_normalized.values, F.mouth_open_ratio_valid.values, ee, ep, self.eye["threshold"], ye, yp, self.yawn["threshold"], PARAMS)
        before, self.state = self.state, "MONITORING"
        closed = (ear <= PARAMS.ear_threshold) & ok.astype(bool)
        if closed[-1] and found:
            ta, start, decision = found[-1]
            if closed[t_ >= start].all():
                self.state = {"sleep": "SLEEP", "explained_by_yawn": "YAWN"}.get(decision, "MONITORING")
                if self.state == "YAWN" and before != "YAWN":
                    near = (t_ >= start - PARAMS.mouth_before_s) & (t_ <= ta)
                    model = max([p for e, p in self.yawn_hist if start - 0.5 <= e <= ta], default=0.0)
                    self.why = (f"mouth {F.mar_normalized[near].max():.2f} (limit {PARAMS.mouth_threshold})"
                                f" | yawn model {model:.2f} (limit {self.yawn['threshold']:.2f})")
                    print("Called a yawn:", self.why)
        offset = F.pitch_deg_clean.values - self.pitch0
        self.head = offset[-1]
        if self.state == "MONITORING" and (tail_seconds(np.abs(offset) >= HEAD_DEG, t_) >= HEAD_S or tail_seconds(~F.face_detected.values.astype(bool), t_) >= LOST_S):
            self.state = "HEAD DOWN"
        self.alerts += self.state in ("SLEEP", "HEAD DOWN") and before not in ("SLEEP", "HEAD DOWN")
        return self.state


if __name__ == "__main__":
    if not os.path.exists(TASK):
        os.makedirs("models", exist_ok=True)
        print("Downloading the face model (one time, about 4 MB)...")
        urllib.request.urlretrieve(URL, TASK)
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=TASK), output_facial_transformation_matrixes=True)
    cap, live = cv2.VideoCapture(0), Live()
    last_beep = 0.0
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            height, width = frame.shape[:2]
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            state = live.update(time.perf_counter(), numbers(detector.detect(image), width, height))
            if state in ("SLEEP", "HEAD DOWN") and time.perf_counter() - last_beep > 1.0:
                beep()
                last_beep = time.perf_counter()
            text = {"CALIBRATING": "Calibrating: eyes open, mouth closed", "MONITORING": "Monitoring", "YAWN": "Yawn (no alert)", "SLEEP": "SLEEP ALERT!", "HEAD DOWN": "HEAD DOWN ALERT!"}[state]
            color = {"SLEEP": (0, 0, 255), "HEAD DOWN": (0, 0, 255), "YAWN": (0, 165, 255)}.get(state, (0, 200, 0))
            img = cv2.flip(frame, 1)
            cv2.putText(img, text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            cv2.putText(img, f"eye model {live.eye_p:.2f}   yawn model {live.yawn_p:.2f}   head {live.head:+.0f} deg   alerts {live.alerts}", (15, height - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            if state == "YAWN":
                cv2.putText(img, live.why, (15, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            if state in ("SLEEP", "HEAD DOWN"):
                cv2.rectangle(img, (0, 0), (width - 1, height - 1), color, 10)
            cv2.imshow("Drowsiness demo (q = quit, r = recalibrate)", img)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                live.restart()
    cap.release()
    cv2.destroyAllWindows()
