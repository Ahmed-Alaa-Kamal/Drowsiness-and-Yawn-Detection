import argparse
import glob
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve, precision_score, recall_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from train_eye_closure import DATA_DIR, best_threshold


warnings.filterwarnings("ignore")

TARGET = "target_yawn_fraction"
POSITIVE_AT = 0.30
SEED = 42


def extra_features(s):
    p, yw, ro = s.pitch_deg_clean, s.yaw_deg_clean, s.roll_deg_clean
    m, e = s.mouth_open_ratio_clean, s.mean_ear_clean
    return {
        "x_pitch_mean": p.mean(), "x_pitch_min": p.min(), "x_pitch_max": p.max(),
        "x_pitch_std": p.std(), "x_pitch_range": p.max() - p.min(),
        "x_pitch_change": p.diff().abs().mean(),
        "x_yaw_std": yw.std(), "x_roll_std": ro.std(), "x_roll_mean": ro.mean(),
        "x_mar_std": m.std(), "x_mar_range": m.max() - m.min(), "x_mar_mean": m.mean(),
        "x_ear_range": e.max() - e.min(),
    }


def load():
    df = pd.read_csv(f"{DATA_DIR}/yawn_windows.csv")
    frames = {rid: d.sort_values("frame_number").reset_index(drop=True)
              for rid, d in pd.concat(pd.read_csv(f) for f in glob.glob(f"{DATA_DIR}/frame_features/*.csv"))
              .groupby("recording_id")}
    rows = []
    for r in df.itertuples():
        d = frames[r.recording_id]
        rows.append(extra_features(d[(d.frame_number >= r.start_frame) & (d.frame_number <= r.end_frame)]))
    df = pd.concat([df, pd.DataFrame(rows)], axis=1)
    df["y"] = (df[TARGET] >= POSITIVE_AT).astype(int)
    df["with_hand"] = (df.target_yawn_with_hand_fraction > df.target_yawn_without_hand_fraction).astype(int)
    absolute_angles = ("x_pitch_mean", "x_pitch_min", "x_pitch_max", "x_roll_mean")
    features = [c for c in df.columns if c.startswith("feature_") or c.startswith("x_")]
    return df, features


def report(name, d, scores, thr):
    pred = (scores >= thr).astype(int)
    y = d.y.values
    pos_h, pos_n = (y == 1) & (d.with_hand.values == 1), (y == 1) & (d.with_hand.values == 0)
    rec_h = pred[pos_h].mean() if pos_h.any() else float("nan")
    rec_n = pred[pos_n].mean() if pos_n.any() else float("nan")
    print(f"  {name:<24} AP={average_precision_score(y, scores):.3f}  "
          f"P={precision_score(y, pred, zero_division=0):.3f}  R={recall_score(y, pred):.3f}  "
          f"F1={f1_score(y, pred):.3f}  | recall no-hand={rec_n:.2f}  with-hand={rec_h:.2f}  (thr={thr:.3f})")


def main(final):
    df, features = load()
    train, val, test = (df[df.split == s] for s in ("train", "validation", "test"))
    print(f"Positive rate  train={train.y.mean():.1%}  val={val.y.mean():.1%}  test={test.y.mean():.1%}")
    print(f"Windows        train={len(train)}  val={len(val)}  test={len(test)}\n")

    models = {
        "LogisticRegression": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)
        ),
        "RandomForest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=3,
                class_weight="balanced",
                n_jobs=-1,
                random_state=SEED
            )
        )
    }

    print("Validation results (decision threshold tuned on validation):")
    rule_val = val["feature_mar_normalized_max"].values
    report("Rule: max mouth opening", val, rule_val, best_threshold(val.y, rule_val))

    fitted, thr, auc = {}, {}, {}
    for name, m in models.items():
        m.fit(train[features], train.y)
        s = m.predict_proba(val[features])[:, 1]
        thr[name] = best_threshold(val.y, s)
        auc[name] = average_precision_score(val.y, s)
        fitted[name] = m
        report(name, val, s, thr[name])
    
    rf = fitted["RandomForest"][-1]
    imp = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=False)
    print("\nTop features (RandomForest):")
    for k, v in imp.head(6).items():
        print(f"  {k:<40} {v:.3f}")

    best = max(auc, key=auc.get)
    joblib.dump({"model": fitted[best], "threshold": thr[best], "features": features, "positive_at": POSITIVE_AT}, "models/yawn_model.joblib")
    print(f"\nSaved best model by validation AP: {best} -> models/yawn_model.joblib")
    
    if final:
        print("\nTEST results (thresholds fixed from validation, do not re-tune):")
        for name, m in fitted.items():
            report(name, test, m.predict_proba(test[features])[:, 1], thr[name])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    main(ap.parse_args().final)