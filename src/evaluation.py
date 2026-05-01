"""
evaluation.py
-------------
Evaluates model performance using classification metrics,
confusion matrix, ROC-AUC, and precision-recall analysis.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score
)


def evaluate_model(model, X_test, y_test, model_name: str = "Model") -> dict:
    """
    Full evaluation of a trained model.
    Returns a dict of all metrics.
    """
    print(f"\n{'='*60}")
    print(f"  EVALUATION REPORT: {model_name}")
    print(f"{'='*60}")

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    avg_prec = average_precision_score(y_test, y_prob)

    print(f"\n  Accuracy          : {acc:.4f}")
    print(f"  Precision         : {prec:.4f}")
    print(f"  Recall            : {rec:.4f}")
    print(f"  F1 Score          : {f1:.4f}")
    print(f"  ROC-AUC Score     : {roc_auc:.4f}")
    print(f"  Avg Precision     : {avg_prec:.4f}")
    print(f"\n  Classification Report:\n")
    print(classification_report(y_test, y_pred, target_names=["Legitimate", "Fraud"]))

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    print(f"  Confusion Matrix:")
    print(f"    TN={tn:,}  FP={fp:,}")
    print(f"    FN={fn:,}  TP={tp:,}")

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_prob)

    return {
        "model_name": model_name,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": roc_auc,
        "avg_precision": avg_prec,
        "confusion_matrix": cm,
        "fpr": fpr,
        "tpr": tpr,
        "precision_vals": precision_vals,
        "recall_vals": recall_vals
    }


def compare_models(results: list) -> pd.DataFrame:
    """Build a comparison DataFrame from a list of result dicts."""
    rows = []
    for r in results:
        rows.append({
            "Model": r["model_name"],
            "Accuracy": round(r["accuracy"], 4),
            "Precision": round(r["precision"], 4),
            "Recall": round(r["recall"], 4),
            "F1 Score": round(r["f1"], 4),
            "ROC-AUC": round(r["roc_auc"], 4),
            "Avg Precision": round(r["avg_precision"], 4)
        })
    df = pd.DataFrame(rows)
    print("\n\n  MODEL COMPARISON TABLE")
    print("  " + "="*70)
    print(df.to_string(index=False))
    return df
