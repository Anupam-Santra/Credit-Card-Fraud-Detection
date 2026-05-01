"""
main.py
-------
Credit Card Fraud Detection System
Entry point — runs the full pipeline end to end.

Usage:
    python main.py

Author: Your Name
"""

import os
import sys
import time
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from preprocessing  import load_data, basic_info, preprocess
from model          import train_random_forest, train_xgboost
from evaluation     import evaluate_model, compare_models
from visualization  import (
    plot_class_distribution,
    plot_amount_distribution,
    plot_amount_boxplot,
    plot_time_analysis,
    plot_correlation_heatmap,
    plot_feature_correlation_bar,
    plot_smote_comparison,
    plot_confusion_matrix,
    plot_roc_curves,
    plot_precision_recall,
    plot_feature_importance,
    plot_model_comparison,
    plot_fraud_alert_simulation,
)

# ── Paths ────────────────────────────────────────────────────────────────────
DATA_PATH   = os.path.join("data", "creditcard.csv")
MODELS_DIR  = "models"
IMAGES_DIR  = "images"
OUTPUTS_DIR = "outputs"

os.makedirs(MODELS_DIR,  exist_ok=True)
os.makedirs(IMAGES_DIR,  exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)


def banner(text: str):
    print(f"\n{'─'*60}")
    print(f"  {text}")
    print(f"{'─'*60}")


def main():
    start = time.time()
    print("\n" + "="*60)
    print("   CREDIT CARD FRAUD DETECTION SYSTEM")
    print("   Option B — Random Forest + XGBoost + SMOTE")
    print("="*60)

    # ── PHASE 1: Load Data ───────────────────────────────────────────────────
    banner("PHASE 1 — Loading Dataset")
    df = load_data(DATA_PATH)
    info = basic_info(df)

    # ── PHASE 2: EDA Visualizations ──────────────────────────────────────────
    banner("PHASE 2 — Exploratory Data Analysis (EDA)")
    print("[INFO] Generating EDA visualizations...")
    plot_class_distribution(df)
    plot_amount_distribution(df)
    plot_amount_boxplot(df)
    plot_time_analysis(df)
    plot_correlation_heatmap(df)
    plot_feature_correlation_bar(df)
    print("[INFO] EDA visualizations saved to images/")

    # ── PHASE 3: Preprocessing ───────────────────────────────────────────────
    banner("PHASE 3 — Preprocessing + SMOTE")
    y_before_smote = df['Class']
    X_train, X_test, y_train, y_test = preprocess(df, models_dir=MODELS_DIR)
    plot_smote_comparison(y_before_smote, y_train)
    feature_names = list(X_train.columns)

    # ── PHASE 4: Model Training ───────────────────────────────────────────────
    banner("PHASE 4 — Model Training")
    rf  = train_random_forest(X_train, y_train, models_dir=MODELS_DIR)
    xgb = train_xgboost(X_train, y_train, models_dir=MODELS_DIR)

    # ── PHASE 5: Evaluation ───────────────────────────────────────────────────
    banner("PHASE 5 — Model Evaluation")
    rf_results  = evaluate_model(rf,  X_test, y_test, model_name="Random Forest")
    xgb_results = evaluate_model(xgb, X_test, y_test, model_name="XGBoost")

    comparison_df = compare_models([rf_results, xgb_results])
    comparison_df.to_csv(os.path.join(OUTPUTS_DIR, "model_comparison.csv"), index=False)
    print(f"\n[SAVED] outputs/model_comparison.csv")

    # ── PHASE 6: Visualizations (Post-training) ───────────────────────────────
    banner("PHASE 6 — Generating Result Visualizations")

    plot_confusion_matrix(y_test, rf_results['y_pred'],  "Random Forest",
                          save_path=os.path.join(IMAGES_DIR, "08_confusion_matrix_rf.png"))
    plot_confusion_matrix(y_test, xgb_results['y_pred'], "XGBoost",
                          save_path=os.path.join(IMAGES_DIR, "09_confusion_matrix_xgb.png"))

    plot_roc_curves([rf_results, xgb_results])
    plot_precision_recall([rf_results, xgb_results])

    plot_feature_importance(rf,  feature_names, "Random Forest",
                             save_path=os.path.join(IMAGES_DIR, "12_feature_importance_rf.png"))
    plot_feature_importance(xgb, feature_names, "XGBoost",
                             save_path=os.path.join(IMAGES_DIR, "13_feature_importance_xgb.png"))

    plot_model_comparison(comparison_df)
    plot_fraud_alert_simulation(X_test, y_test,
                                 xgb_results['y_prob'],
                                 save_path=os.path.join(IMAGES_DIR, "15_fraud_alert_simulation.png"))

    # ── PHASE 7: Prediction Output ────────────────────────────────────────────
    banner("PHASE 7 — Saving Prediction Output")
    X_test_copy = X_test.copy()
    X_test_copy['Actual_Class']     = np.array(y_test)
    X_test_copy['RF_Predicted']     = rf_results['y_pred']
    X_test_copy['XGB_Predicted']    = xgb_results['y_pred']
    X_test_copy['XGB_Fraud_Prob']   = xgb_results['y_prob'].round(4)
    X_test_copy['RF_Fraud_Prob']    = rf_results['y_prob'].round(4)

    # Flag high-risk alerts (prob > 0.8)
    X_test_copy['ALERT'] = X_test_copy['XGB_Fraud_Prob'].apply(
        lambda x: "🚨 HIGH RISK" if x > 0.8 else ("⚠️ MEDIUM RISK" if x > 0.5 else "✅ SAFE")
    )
    pred_path = os.path.join(OUTPUTS_DIR, "predictions.csv")
    X_test_copy.to_csv(pred_path, index=False)
    print(f"[SAVED] {pred_path}")

    # Summary stats
    alerts = X_test_copy[X_test_copy['ALERT'] == "🚨 HIGH RISK"]
    print(f"\n[ALERT SUMMARY]")
    print(f"  Total test transactions    : {len(X_test_copy):,}")
    print(f"  HIGH RISK alerts triggered : {len(alerts):,}")
    print(f"  Actual frauds in test set  : {int(np.array(y_test).sum()):,}")

    # ── DONE ──────────────────────────────────────────────────────────────────
    elapsed = time.time() - start
    banner("✅ PIPELINE COMPLETE")
    print(f"\n  Total time: {elapsed:.1f} seconds")
    print(f"\n  📁 Models saved    → models/")
    print(f"  📊 Images saved    → images/  ({len(os.listdir(IMAGES_DIR))} files)")
    print(f"  📄 Outputs saved   → outputs/ ({len(os.listdir(OUTPUTS_DIR))} files)")
    print(f"\n  Best model by ROC-AUC:")
    best = comparison_df.sort_values("ROC-AUC", ascending=False).iloc[0]
    print(f"  → {best['Model']} with ROC-AUC = {best['ROC-AUC']}")
    print(f"\n{'='*60}\n")


if __name__ == "__main__":
    main()
