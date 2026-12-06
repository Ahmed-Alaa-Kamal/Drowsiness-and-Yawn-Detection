import argparse
import joblib
import numpy as np
import pandas as pd
from alert_rule import AlertParams, run_alert_rule, runs
from train_eye_closure import DATA_DIR, load as load_eye
from train_yawn import load as load_yawn

SLEEP_MIN_S = 1.0
LATE_TOLERANCE_S = 0.5


def ground_truth_events(d):
    t = d.timestamp_s.values
    dt = np.median(np.diff(t))
    yawn = d.yawn_type.notna().values
    events = []
    for a, b in runs(d.eye_state.isin(["closing", "close", "opening"]).values):
        seg = d.iloc[a:b]
        closed_idx = np.flatnonzero((seg.eye_state == "close").values)
        closed_s = len(closed_idx) * dt
        start, end = t[a], t[b - 1]
        near = (t >= start - 1.0) & (t <= end + 1.0)
        yawn_related = bool(yawn[near].any())
        first_closed = seg.timestamp_s.values[closed_idx[0]] if len(closed_idx) else start
        if closed_s >= SLEEP_MIN_S:
            kind = "yawn_related" if yawn_related else "sleep"
        else:
            kind = "short"
        events.append(dict(start=start, end=end, first_closed=first_closed, closed_s=closed_s, kind=kind))
    return events


def score(alerts, events, minutes):
    fired = [a for a in alerts if a[2] == "sleep"]
    caught, delays = set(), []
    fp_yawn = fp_other = 0
    for ta, _, _ in fired:
        hit = next((i for i, e in enumerate(events) if e["start"] <= ta <= e["end"] + LATE_TOLERANCE_S), None)
        if hit is not None and events[hit]["kind"] == "sleep":
            if hit not in caught:
                caught.add(hit)
                delays.append(ta - events[hit]["first_closed"])
        elif hit is not None and events[hit]["kind"] == "yawn_related":
            fp_yawn += 1
        else:
            fp_other += 1
    total = sum(e["kind"] == "sleep" for e in events)
    return dict(caught=len(caught), total=total, fp_yawn=fp_yawn, fp_other=fp_other, delay=np.median(delays) if delays else np.nan, minutes=minutes)


def main(final):
    split = "test" if final else "validation"
    eye_pack, yawn_pack = joblib.load("models/eye_model.joblib"), joblib.load("models/yawn_model.joblib")

    eye_df, eye_feats = load_eye()
    yawn_df, yawn_feats = load_yawn()
    eye_df["prob"] = eye_pack["model"].predict_proba(eye_df[eye_pack["features"]])[:, 1]
    yawn_df["prob"] = yawn_pack["model"].predict_proba(yawn_df[yawn_pack["features"]])[:, 1]
    eye_thr, yawn_thr = eye_pack["threshold"], yawn_pack["threshold"]

    recs = sorted(eye_df[eye_df.split == split].recording_id.unique())
    data = {}
    for rid in recs:
        d = pd.read_csv(f"{DATA_DIR}/frame_features/{rid}.csv")
        d = d[d.calibration_frame == 0].sort_values("frame_number").reset_index(drop=True)
        ew = eye_df[eye_df.recording_id == rid].sort_values("end_time_s_exclusive")
        yw = yawn_df[yawn_df.recording_id == rid].sort_values("end_time_s_exclusive")
        data[rid] = (d, ground_truth_events(d), ew, yw)

    all_events = [e for _, ev, _, _ in data.values() for e in ev]
    minutes = sum(len(d) * np.median(np.diff(d.timestamp_s.values)) for d, *_ in data.values()) / 60
    print(f"Split: {split}   recordings: {len(recs)}   video: {minutes:.1f} minutes")
    for k in ("sleep", "yawn_related", "short"):
        print(f"  {k:<13} events: {sum(e['kind'] == k for e in all_events)}")
    print()

    variants = {
        "A frame rule only": dict(use_yawn_gate=False, use_eye_model=False),
        "B + yawn check": dict(use_yawn_gate=True, use_eye_model=False),
    }
    print(f"{'variant':<22}{'alert after':>12}{'sleep caught':>14}{'false (yawn)':>14}"
          f"{'false (other)':>15}{'false/10min':>13}{'delay s':>9}")
    for vname, flags in variants.items():
        for closure_s in (0.5, 1.0, 1.5, 2.0):
            p = AlertParams(closure_s=closure_s, **flags)
            agg = dict(caught=0, total=0, fp_yawn=0, fp_other=0)
            delays = []
            for rid, (d, events, ew, yw) in data.items():
                alerts = run_alert_rule(
                    d.timestamp_s.values,
                    d.ear_normalized.values,
                    d.mean_ear_valid.values,
                    d.mar_normalized.values,
                    d.mouth_open_ratio_valid.values,
                    ew.end_time_s_exclusive.values,
                    ew.prob.values, eye_thr,
                    yw.end_time_s_exclusive.values,
                    yw.prob.values, yawn_thr, p)
                r = score(alerts, events, 0)
                for k in agg:
                    agg[k] += r[k]
                if not np.isnan(r["delay"]):
                    delays.append(r["delay"])
            fp = agg["fp_yawn"] + agg["fp_other"]
            print(f"{vname:<22}{closure_s:>10.1f} s{agg['caught']:>8}/{agg['total']:<5}"
                  f"{agg['fp_yawn']:>14}{agg['fp_other']:>15}{fp / (minutes / 10):>13.1f}"
                  f"{(np.median(delays) if delays else float('nan')):>9.2f}")
        print()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    main(ap.parse_args().final)