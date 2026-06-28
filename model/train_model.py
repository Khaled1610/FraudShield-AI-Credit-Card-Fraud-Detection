"""
train_model.py
--------------
Replicates the notebook (creditcard_phase2_last.ipynb) training pipeline and
persists the fitted model + scaler + evaluation metrics so the Flask app can
load them without re-training every time.

Priority:
  1. Use creditcard.csv  (original Kaggle dataset)
  2. Fall back to a synthetic dataset if creditcard.csv is not present
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    roc_auc_score, roc_curve,
    confusion_matrix,
)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

MODEL_PATH  = os.path.join(HERE, "rf_model.pkl")
SCALER_PATH = os.path.join(HERE, "scaler.pkl")
STATS_PATH  = os.path.join(HERE, "model_stats.json")


# ─────────────────────────────────────────────
# 1.  DATA LOADING
# ─────────────────────────────────────────────
def load_data():
    primary = os.path.join(ROOT, "creditcard.csv")
    if os.path.exists(primary):
        print("[train] Loading creditcard.csv …")
        df = pd.read_csv(primary)
        df.dropna(inplace=True)
        df.drop_duplicates(inplace=True)
        return df, False          # (dataframe, is_synthetic)

    print("[train] creditcard.csv not found — generating synthetic dataset …")
    return _make_synthetic(), True


def _make_synthetic():
    """
    Creates a realistic-looking synthetic credit-card fraud dataset.
    ~20 000 rows, 0.5 % fraud rate, features match the Kaggle schema.
    """
    rng = np.random.default_rng(42)
    n_total = 20_000
    n_fraud  = int(n_total * 0.005)
    n_legit  = n_total - n_fraud

    v_cols = [f"V{i}" for i in range(1, 29)]

    # Legitimate transactions
    legit = pd.DataFrame(rng.normal(0, 1, (n_legit, 28)), columns=v_cols)
    legit["Amount"] = rng.exponential(50, n_legit)
    legit["Time"]   = rng.integers(0, 172800, n_legit)
    legit["Class"]  = 0

    # Fraudulent transactions (shifted distribution)
    fraud = pd.DataFrame(rng.normal(-2, 2, (n_fraud, 28)), columns=v_cols)
    fraud["Amount"] = rng.exponential(200, n_fraud)
    fraud["Time"]   = rng.integers(0, 172800, n_fraud)
    fraud["Class"]  = 1

    df = pd.concat([legit, fraud], ignore_index=True).sample(frac=1, random_state=42)
    return df


# ─────────────────────────────────────────────
# 2.  FEATURE ENGINEERING  (mirrors notebook)
# ─────────────────────────────────────────────
def engineer_features(df):
    df = df.copy()
    df["Hour"] = df["Time"] // 3600 % 24
    df["Day"]  = df["Time"] // (3600 * 24)
    X = df.drop(columns=["Class", "Time"])
    y = df["Class"]
    return X, y


# ─────────────────────────────────────────────
# 3.  TRAINING
# ─────────────────────────────────────────────
def train(X, y):
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    print("[train] Applying SMOTE …")
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_train_scaled, y_train)

    print("[train] Fitting RandomForest …")
    model = RandomForestClassifier(
        bootstrap=True,
        max_depth=25,
        max_features="sqrt",
        min_samples_leaf=2,
        min_samples_split=6,
        n_estimators=173,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_res, y_res)

    return model, scaler, X_test_scaled, y_test, X_train, X_test


# ─────────────────────────────────────────────
# 4.  EVALUATION  &  SAVE
# ─────────────────────────────────────────────
def evaluate_and_save(model, scaler, X_test_scaled, y_test, feature_names, is_synthetic):
    y_pred       = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

    acc    = accuracy_score(y_test, y_pred)
    auc    = roc_auc_score(y_test, y_pred_proba)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm     = confusion_matrix(y_test, y_pred).tolist()

    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)

    # Feature importances
    importances = model.feature_importances_
    feat_imp = sorted(
        zip(feature_names, importances.tolist()),
        key=lambda x: x[1], reverse=True
    )[:15]

    stats = {
        "accuracy":    round(acc,  4),
        "auc":         round(auc,  4),
        "precision_1": round(report["1"]["precision"], 4),
        "recall_1":    round(report["1"]["recall"],    4),
        "f1_1":        round(report["1"]["f1-score"],  4),
        "precision_0": round(report["0"]["precision"], 4),
        "recall_0":    round(report["0"]["recall"],    4),
        "f1_0":        round(report["0"]["f1-score"],  4),
        "is_synthetic": is_synthetic,
        "confusion_matrix": cm,
        "roc": {
            "fpr": [round(v, 4) for v in fpr.tolist()[::5]],   # downsample
            "tpr": [round(v, 4) for v in tpr.tolist()[::5]],
        },
        "feature_importance": {
            "labels": [x[0] for x in feat_imp],
            "values": [round(x[1], 6) for x in feat_imp],
        },
        "feature_names": list(feature_names),
    }

    # Persist
    with open(MODEL_PATH,  "wb") as f: pickle.dump(model,  f)
    with open(SCALER_PATH, "wb") as f: pickle.dump(scaler, f)
    with open(STATS_PATH,  "w")  as f: json.dump(stats,   f, indent=2)

    print(f"[train] Accuracy : {acc:.4f}")
    print(f"[train] AUC      : {auc:.4f}")
    print(f"[train] Saved -> {MODEL_PATH}")
    print(f"[train] Saved -> {SCALER_PATH}")
    print(f"[train] Saved -> {STATS_PATH}")
    return stats


# ─────────────────────────────────────────────
# 5.  MAIN
# ─────────────────────────────────────────────
def main():
    df, is_synthetic = load_data()
    X, y = engineer_features(df)
    model, scaler, X_test_scaled, y_test, X_train, X_test = train(X, y)
    evaluate_and_save(model, scaler, X_test_scaled, y_test,
                      list(X.columns), is_synthetic)
    print("[train] Done OK")


if __name__ == "__main__":
    main()
