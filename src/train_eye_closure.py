import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import(average_precision_score, precision_recall_curve, precision_score, recall_score, f1_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATA_DIR = "data/processed"
TARGET = "target_closed_fraction_of_known"
POSITIVE_AT = 0.30
SEED = 42


def load():
    df = pd.read_csv(f"{DATA_DIR}/eye_windows.csv")
    features = [c for c in df.columns if c.startswith("feature_")]
    df["y"] = (df[TARGET] >= POSITIVE_AT).astype(int)
    return df, features


def best_threshold(y_true, scores):
    p, r, t = precision_recall_curve(y_true, scores)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-9, None)
    return t[int(np.argmax(f1))]


def report(name, y_true, scores, thr):
    pred = (scores >= thr).astype(int)
    print(
        f"  {name:<28} AP={average_precision_score(y_true, scores):.3f}  "
        f"P={precision_score(y_true, pred, zero_division=0):.3f}  "
        f"R={recall_score(y_true, pred):.3f}  "
        f"F1={f1_score(y_true, pred):.3f}  (thr={thr:.3f})"
    )


def main(final):
    df, features = load()
    train, val, test = (df[df.split == s] for s in ("train", "validation", "test"))
    print(f"Positive rate  train={train.y.mean():.1%}  val={val.y.mean():.1%}  test={test.y.mean():.1%}")
    print(f"Windows        train={len(train)}  val={len(val)}  test={len(test)}\n")

    rule_train = train["feature_perclos_ear_proxy"].values
    rule_val = val["feature_perclos_ear_proxy"].values
    rule_thr = best_threshold(train.y, rule_train)

    models = {
        "LogisticRegression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            class_weight="balanced",
            n_jobs=-1,
            random_state=SEED
        )
    }

    print("Validation results (decision threshold tuned on validation):")
    thr_val = best_threshold(val.y, rule_val)
    report("Rule: PERCLOS proxy", val.y, rule_val, thr_val)

    fitted, thresholds, aps = {}, {}, {}
    for name, m in models.items():
        m.fit(train[features], train.y)
        s = m.predict_proba(val[features])[:, 1]
        aps[name] = average_precision_score(val.y, s)
        thresholds[name] = best_threshold(val.y, s)
        fitted[name] = m
        report(name, val.y, s, thresholds[name])

        best = max(aps, key=aps.get)
        joblib.dump({"model": fitted[best], "threshold": thresholds[best], "features": features, "positive_at": POSITIVE_AT}, "models/eye_model.joblib")
        print(f"\nSaved best model by validation AP: {best} -> models/eye_model.joblib")
    
    if name == "RandomForest":
        imp = pd.Series(fitted[name].feature_importances_, index=features).sort_values(ascending=False)
        print("\nTop features (RandomForest):")
        for k, v in imp.head(5).items():
            print(f"  {k:<40} {v:.3f}")
    
    if final:
        print("\nTEST results (thresholds fixed from validation, do not re-tune):")
        report("Rule: PERCLOS proxy", test.y, test["feature_perclos_ear_proxy"].values, thr_val)
        for name, m in fitted.items():
            s = m.predict_proba(test[features])[:, 1]
            report(name, test.y, s, thresholds[name])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    main(ap.parse_args().final)