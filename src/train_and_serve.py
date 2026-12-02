"""
Credit Card Fraud Detection - Training + Deployment + Monitoring
Author: Srinidhi Adavelly

What this script does:
1. Loads an existing trained model, or trains a new one if none exists
   (StandardScaler -> SMOTE on training data only -> Random Forest).
2. Logs parameters and metrics to MLflow.
3. Saves versioned copies of the model and scaler with joblib.
4. Serves predictions through a Flask REST API (/predict, /health).
5. Exposes Prometheus metrics (request counts, latency) on port 8000.

Usage:
    python src/train_and_serve.py            # load model if present, else train
    python src/train_and_serve.py --retrain  # force a fresh training run
"""

import argparse
import logging
import os
import time
import traceback
from datetime import datetime

import joblib
import mlflow
import pandas as pd
from flask import Flask, jsonify, request
from imblearn.over_sampling import SMOTE
from prometheus_client import Counter, Histogram, start_http_server
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# -----------------------------
# Configuration (paths are relative to the project root)
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "creditcard.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "model_latest.joblib")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler_latest.joblib")
FEATURES_PATH = os.path.join(MODEL_DIR, "feature_names.joblib")
MLFLOW_EXPERIMENT = "creditcard_fraud_detection"
PROMETHEUS_PORT = 8000
FLASK_HOST = "0.0.0.0"
FLASK_PORT = 5000

# -----------------------------
# Logging
# -----------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("creditcard_fraud")

# -----------------------------
# Prometheus metrics
# -----------------------------
REQUEST_COUNT = Counter("api_requests_total", "Total API requests", ["endpoint", "method", "status"])
PREDICTION_LATENCY = Histogram("prediction_latency_seconds", "Prediction latency in seconds", ["endpoint"])

# -----------------------------
# Flask app + global model state
# -----------------------------
app = Flask(__name__)
model = None
scaler = None
feature_names = None


def save_versioned_model(model_obj, scaler_obj, features):
    """Save timestamped copies of the model and scaler, plus 'latest' copies the API loads."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    versioned_model_path = os.path.join(MODEL_DIR, f"model_{timestamp}.joblib")
    versioned_scaler_path = os.path.join(MODEL_DIR, f"scaler_{timestamp}.joblib")

    joblib.dump(model_obj, versioned_model_path)
    joblib.dump(scaler_obj, versioned_scaler_path)
    joblib.dump(model_obj, MODEL_PATH)
    joblib.dump(scaler_obj, SCALER_PATH)
    joblib.dump(features, FEATURES_PATH)
    logger.info(f"Saved model: {versioned_model_path}")
    logger.info(f"Saved scaler: {versioned_scaler_path}")
    return versioned_model_path, versioned_scaler_path


def train_model():
    """Load data, scale, apply SMOTE to the training set, train a Random Forest, evaluate and save."""
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Download creditcard.csv from Kaggle "
            "(see README) and place it in the data/ folder."
        )

    logger.info("Loading dataset...")
    data = pd.read_csv(DATA_PATH)
    logger.info(f"Dataset loaded. Shape: {data.shape}")

    X = data.drop("Class", axis=1)
    y = data["Class"]
    features = list(X.columns)

    # stratify=y keeps the same fraud ratio (~0.17%) in both train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Fit the scaler on training data only, so no information leaks from the test set
    scaler_obj = StandardScaler()
    X_train_scaled = scaler_obj.fit_transform(X_train)
    X_test_scaled = scaler_obj.transform(X_test)

    # SMOTE only on the training set; the test set stays real and imbalanced
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_train_scaled, y_train)
    logger.info(f"SMOTE applied. Resampled training shape: {X_res.shape}")

    model_obj = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)

    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    with mlflow.start_run():
        model_obj.fit(X_res, y_res)

        y_proba = model_obj.predict_proba(X_test_scaled)[:, 1]
        y_pred = model_obj.predict(X_test_scaled)

        metrics = {
            "roc_auc": roc_auc_score(y_test, y_proba),
            "pr_auc": average_precision_score(y_test, y_proba),
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
        }

        mlflow.log_params({"model_type": "RandomForestClassifier", "n_estimators": 200, "use_smote": True})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})

        logger.info("Training complete. Evaluation on the untouched test set:")
        logger.info(", ".join(f"{k}: {v:.4f}" for k, v in metrics.items()))
        logger.info(f"Confusion matrix [[TN, FP], [FN, TP]]:\n{confusion_matrix(y_test, y_pred)}")

        model_file, scaler_file = save_versioned_model(model_obj, scaler_obj, features)
        mlflow.log_artifact(model_file)
        mlflow.log_artifact(scaler_file)

    return model_obj, scaler_obj, features


# -----------------------------
# API endpoints
# -----------------------------
@app.route("/health", methods=["GET"])
def health():
    """Tells a caller whether the service is up and the model is loaded."""
    REQUEST_COUNT.labels(endpoint="/health", method="GET", status="200").inc()
    return jsonify({"status": "ok", "model_loaded": model is not None}), 200


@app.route("/predict", methods=["POST"])
def predict():
    """
    Accepts one transaction as JSON, e.g. {"Time": 0, "V1": -1.35, ..., "V28": -0.02, "Amount": 149.62}
    Returns the predicted class (0 = genuine, 1 = fraud) and the fraud probability.
    """
    start = time.time()
    status = "200"
    try:
        if model is None or scaler is None:
            status = "503"
            return jsonify({"error": "Model not loaded"}), 503

        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            status = "400"
            return jsonify({"error": "Send one transaction as a JSON object of feature: value"}), 400

        missing = [f for f in feature_names if f not in payload]
        if missing:
            status = "400"
            return jsonify({"error": f"Missing features: {missing}"}), 400

        # Put columns in exactly the order the model was trained on
        df = pd.DataFrame([payload])[feature_names].astype(float)
        df_scaled = scaler.transform(df)

        pred = int(model.predict(df_scaled)[0])
        prob = float(model.predict_proba(df_scaled)[0][1])
        return jsonify({"prediction": pred, "fraud_probability": round(prob, 4)}), 200

    except (ValueError, TypeError) as e:
        status = "400"
        return jsonify({"error": f"All feature values must be numbers: {e}"}), 400
    except Exception as e:
        status = "500"
        logger.error(f"Prediction error: {e}\n{traceback.format_exc()}")
        return jsonify({"error": "Internal error"}), 500
    finally:
        # Record the real outcome and latency of every request
        REQUEST_COUNT.labels(endpoint="/predict", method="POST", status=status).inc()
        PREDICTION_LATENCY.labels(endpoint="/predict").observe(time.time() - start)


# -----------------------------
# Startup
# -----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrain", action="store_true", help="Train a new model even if one exists")
    args = parser.parse_args()

    if not args.retrain and all(os.path.exists(p) for p in (MODEL_PATH, SCALER_PATH, FEATURES_PATH)):
        logger.info("Loading existing model, scaler and feature list...")
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        feature_names = joblib.load(FEATURES_PATH)
    else:
        logger.info("Training a new model...")
        model, scaler, feature_names = train_model()

    try:
        start_http_server(PROMETHEUS_PORT)
        logger.info(f"Prometheus metrics at http://localhost:{PROMETHEUS_PORT}/metrics")
    except OSError as e:
        logger.warning(f"Could not start Prometheus server: {e}")

    logger.info(f"Starting Flask API on http://localhost:{FLASK_PORT}")
    app.run(host=FLASK_HOST, port=FLASK_PORT)
