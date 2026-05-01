"""
model.py
--------
Trains Random Forest and XGBoost classifiers for fraud detection.
Saves trained models to disk.
"""

import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def train_random_forest(X_train, y_train, models_dir: str = "models") -> RandomForestClassifier:
    """Train a Random Forest classifier and save it."""
    print("\n[INFO] Training Random Forest Classifier...")
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(rf, os.path.join(models_dir, "random_forest.pkl"))
    print("[INFO] Random Forest model saved to models/random_forest.pkl")
    return rf


def train_xgboost(X_train, y_train, models_dir: str = "models") -> XGBClassifier:
    """Train an XGBoost classifier and save it."""
    print("\n[INFO] Training XGBoost Classifier...")

    # Compute scale_pos_weight for imbalance (even after SMOTE, good practice)
    neg = int((y_train == 0).sum())
    pos = int((y_train == 1).sum())
    scale = round(neg / pos, 2)

    xgb = XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=scale,
        use_label_encoder=False,
        eval_metric='logloss',
        random_state=42,
        n_jobs=-1
    )
    xgb.fit(X_train, y_train)
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(xgb, os.path.join(models_dir, "xgboost.pkl"))
    print("[INFO] XGBoost model saved to models/xgboost.pkl")
    return xgb


def load_model(model_name: str, models_dir: str = "models"):
    """Load a saved model from disk."""
    path = os.path.join(models_dir, f"{model_name}.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found at: {path}")
    model = joblib.load(path)
    print(f"[INFO] Loaded model: {path}")
    return model
