"""
preprocessing.py
----------------
Handles all data loading, cleaning, scaling, and train/test splitting
for the Credit Card Fraud Detection System.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import joblib
import os


def load_data(filepath: str) -> pd.DataFrame:
    """Load dataset from CSV file."""
    print(f"[INFO] Loading dataset from: {filepath}")
    df = pd.read_csv(filepath)
    print(f"[INFO] Dataset loaded — Shape: {df.shape}")
    return df


def basic_info(df: pd.DataFrame) -> dict:
    """Return basic statistics about the dataset."""
    fraud = df[df['Class'] == 1]
    legit = df[df['Class'] == 0]
    info = {
        "total_transactions": len(df),
        "legitimate": len(legit),
        "fraudulent": len(fraud),
        "fraud_percentage": round((len(fraud) / len(df)) * 100, 4),
        "missing_values": int(df.isnull().sum().sum()),
        "features": df.shape[1] - 1
    }
    print(f"[INFO] Total Transactions : {info['total_transactions']:,}")
    print(f"[INFO] Legitimate         : {info['legitimate']:,}")
    print(f"[INFO] Fraudulent         : {info['fraudulent']:,}")
    print(f"[INFO] Fraud Percentage   : {info['fraud_percentage']}%")
    print(f"[INFO] Missing Values     : {info['missing_values']}")
    return info


def preprocess(df: pd.DataFrame, models_dir: str = "models"):
    """
    Full preprocessing pipeline:
    - Scale 'Amount' and 'Time'
    - Split into train/test
    - Apply SMOTE to handle class imbalance

    Returns: X_train, X_test, y_train, y_test
    """
    os.makedirs(models_dir, exist_ok=True)

    df = df.copy()

    # Scale Amount and Time
    scaler = StandardScaler()
    df['Amount_Scaled'] = scaler.fit_transform(df[['Amount']])
    df['Time_Scaled'] = scaler.fit_transform(df[['Time']])
    df.drop(columns=['Amount', 'Time'], inplace=True)

    # Save scaler for later use
    joblib.dump(scaler, os.path.join(models_dir, "scaler.pkl"))
    print("[INFO] Scaler saved to models/scaler.pkl")

    # Define features and target
    X = df.drop(columns=['Class'])
    y = df['Class']

    # Train-test split (80/20, stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"[INFO] Train size: {X_train.shape[0]:,} | Test size: {X_test.shape[0]:,}")

    # Apply SMOTE to training data only
    print("[INFO] Applying SMOTE to balance training data...")
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    print(f"[INFO] After SMOTE — Train size: {X_train_res.shape[0]:,}")
    print(f"[INFO] Class distribution after SMOTE: {dict(pd.Series(y_train_res).value_counts())}")

    return X_train_res, X_test, y_train_res, y_test
