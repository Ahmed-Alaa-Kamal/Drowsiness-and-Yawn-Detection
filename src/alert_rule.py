from dataclasses import dataclass

import numpy as np


@dataclass
class AlertParams:
    closure_s: float = 1.0
    ear_threshold: float = 0.65
    mouth_threshold: float = 0.35
    mouth_before_s: float = 1.0
    yawn_window_s: float = 6.0
    yawn_over_s: float = 3.0
    use_yawn_gate: bool = True
    use_eye_model: bool = False
    escalate_s: float = 4.0


def runs(mask):
    m = np.asarray(mask).astype(int)
    idx = np.flatnonzero(np.diff(np.r_[0, m, 0]))
    return list(zip(idx[::2], idx[1::2]))


def run_alert_rule(t, ear_norm, ear_valid, mar_norm, mar_valid, eye_end, eye_prob, eye_thr, yawn_end, yawn_prob, yawn_thr, p):

    alerts = []
    closed = (np.asarray(ear_norm) <= p.ear_threshold) & np.asarray(ear_valid, dtype=bool)
    mouth_open = (np.asarray(mar_norm) >= p.mouth_threshold) & np.asarray(mar_valid, dtype=bool)
    yawn_end, yawn_prob = np.asarray(yawn_end), np.asarray(yawn_prob)
    last_explained_start = -np.inf

    for a, b in runs(closed):
        long_enough = np.flatnonzero(t[a:b] - t[a] >= p.closure_s)
        if len(long_enough) == 0:
            continue
        i = a + long_enough[0]
        ta, start = t[i], t[a]

        decision = "sleep"

        if p.use_yawn_gate:
            near = (t >= start - p.mouth_before_s) & (t <= ta)
            by_mouth = bool(mouth_open[near].any())
            earlier = (t >= start - p.yawn_window_s) & (t < start - p.yawn_over_s)
            recent = (t >= start - p.yawn_over_s) & (t <= ta)
            visible_yawn_over = bool(mouth_open[earlier].any()) and not mouth_open[recent].any()
            by_model = (not visible_yawn_over) and bool(
                ((yawn_end >= start - 0.5) & (yawn_end <= ta) & (yawn_prob >= yawn_thr)
                 & (yawn_end - p.yawn_window_s > last_explained_start)).any())
            if by_mouth or by_model:
                decision = "explained_by_yawn"
                last_explained_start = start

        if decision == "sleep" and p.use_eye_model:
            j = np.searchsorted(eye_end, ta, side="right") - 1
            if j >= 0 and eye_prob[j] < eye_thr:
                decision = "eye_model_disagrees"

        alerts.append((ta, start, decision))
        if decision == "explained_by_yawn" and p.escalate_s:
            late = np.flatnonzero(t[a:b] - t[a] >= p.escalate_s)
            if len(late):
                alerts.append((t[a + late[0]], start, "sleep"))
    return alerts