"""
app.py  –  Flask backend for the Credit Card Fraud Detection Dashboard
"""

import os
import io
import json
import pickle
import tempfile

import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template, send_file
from flask_cors import CORS

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE   = os.path.dirname(os.path.abspath(__file__))
MODEL  = os.path.join(BASE, "model", "rf_model.pkl")
SCALER = os.path.join(BASE, "model", "scaler.pkl")
STATS  = os.path.join(BASE, "model", "model_stats.json")

app = Flask(__name__)
CORS(app)

# ─── Load artefacts once at startup ───────────────────────────────────────────
def load_artifacts():
    if not os.path.exists(MODEL):
        print("[app] Model not found – running train_model.py …")
        import subprocess, sys
        subprocess.run(
            [sys.executable, os.path.join(BASE, "model", "train_model.py")],
            check=True,
        )
    with open(MODEL,  "rb") as f: model  = pickle.load(f)
    with open(SCALER, "rb") as f: scaler = pickle.load(f)
    with open(STATS,  "r")  as f: stats  = json.load(f)
    return model, scaler, stats

rf_model, rf_scaler, model_stats = load_artifacts()
FEATURE_NAMES = model_stats["feature_names"]   # ordered list used at training time


# ─── Helper ───────────────────────────────────────────────────────────────────
def engineer_row(row: dict) -> np.ndarray:
    """Apply the same feature-engineering as the notebook."""
    time_val = float(row.get("Time", 0))
    row["Hour"] = int(time_val // 3600 % 24)
    row["Day"]  = int(time_val // (3600 * 24))
    row.pop("Time", None)
    # Build a 1-row DataFrame in the exact column order used at training
    df = pd.DataFrame([{k: row.get(k, 0) for k in FEATURE_NAMES}])
    return df


def engineer_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Hour"] = df["Time"] // 3600 % 24
    df["Day"]  = df["Time"] // (3600 * 24)
    df = df.drop(columns=["Time"], errors="ignore")
    return df[[c for c in FEATURE_NAMES if c in df.columns]]


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


# ── Model statistics ──────────────────────────────────────────────────────────
@app.route("/api/model-stats")
def api_model_stats():
    return jsonify({
        "accuracy":    model_stats["accuracy"],
        "auc":         model_stats["auc"],
        "precision_1": model_stats["precision_1"],
        "recall_1":    model_stats["recall_1"],
        "f1_1":        model_stats["f1_1"],
        "precision_0": model_stats["precision_0"],
        "recall_0":    model_stats["recall_0"],
        "f1_0":        model_stats["f1_0"],
        "is_synthetic": model_stats.get("is_synthetic", False),
    })


# ── Single-transaction prediction ─────────────────────────────────────────────
@app.route("/api/predict/single", methods=["POST"])
def api_predict_single():
    data = request.get_json(force=True)
    try:
        row_df = engineer_row(data)
        # Fill any missing features with 0
        for col in FEATURE_NAMES:
            if col not in row_df.columns:
                row_df[col] = 0
        row_df = row_df[FEATURE_NAMES]
        scaled = rf_scaler.transform(row_df)
        label  = int(rf_model.predict(scaled)[0])
        proba  = rf_model.predict_proba(scaled)[0].tolist()
        return jsonify({
            "label":      label,
            "label_text": "FRAUD" if label == 1 else "LEGITIMATE",
            "confidence": round(proba[label] * 100, 2),
            "proba_legit": round(proba[0] * 100, 2),
            "proba_fraud": round(proba[1] * 100, 2),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


# ── Batch prediction (CSV upload) ─────────────────────────────────────────────
@app.route("/api/predict/batch", methods=["POST"])
def api_predict_batch():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400
    f = request.files["file"]
    try:
        df = pd.read_csv(f)
        engineered = engineer_df(df)
        # Align columns
        for col in FEATURE_NAMES:
            if col not in engineered.columns:
                engineered[col] = 0
        engineered = engineered[FEATURE_NAMES]
        scaled     = rf_scaler.transform(engineered)
        preds      = rf_model.predict(scaled)
        probas     = rf_model.predict_proba(scaled)[:, 1]

        result_df = df.copy()
        result_df["Predicted_Class"]     = preds
        result_df["Fraud_Probability_%"] = (probas * 100).round(2)
        result_df["Label"] = result_df["Predicted_Class"].map(
            {0: "Legitimate", 1: "Fraud"}
        )

        fraud_count = int((preds == 1).sum())
        legit_count = int((preds == 0).sum())
        total       = len(preds)

        # Return CSV as downloadable file
        buf = io.StringIO()
        result_df.to_csv(buf, index=False)
        buf.seek(0)
        byte_buf = io.BytesIO(buf.read().encode())
        byte_buf.seek(0)

        response = send_file(
            byte_buf,
            mimetype="text/csv",
            as_attachment=True,
            download_name="fraud_predictions.csv",
        )
        # Embed summary in headers (JS reads them)
        response.headers["X-Total"]       = str(total)
        response.headers["X-Fraud-Count"] = str(fraud_count)
        response.headers["X-Legit-Count"] = str(legit_count)
        response.headers["X-Fraud-Rate"]  = str(round(fraud_count / total * 100, 2))
        response.headers["Access-Control-Expose-Headers"] = (
            "X-Total, X-Fraud-Count, X-Legit-Count, X-Fraud-Rate"
        )
        return response
    except Exception as e:
        return jsonify({"error": str(e)}), 400


# ── Charts data ───────────────────────────────────────────────────────────────
@app.route("/api/charts/feature-importance")
def api_feature_importance():
    fi = model_stats.get("feature_importance", {})
    return jsonify(fi)


@app.route("/api/charts/roc")
def api_roc():
    roc = model_stats.get("roc", {})
    return jsonify({**roc, "auc": model_stats["auc"]})


@app.route("/api/charts/confusion-matrix")
def api_confusion_matrix():
    cm = model_stats.get("confusion_matrix", [[0, 0], [0, 0]])
    return jsonify({"matrix": cm})


# ─── Run ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n  * Credit Card Fraud Detection Dashboard")
    print("  * http://localhost:5000\n")
    app.run(debug=True, port=5000)
