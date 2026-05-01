"""
visualization.py
----------------
Generates and saves all charts and visualizations for the project.
All plots are saved as high-resolution PNG files.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import confusion_matrix

# ── Global style ─────────────────────────────────────────────────────────────
PALETTE_MAIN   = ["#2ECC71", "#E74C3C"]
PALETTE_BLUE   = "Blues"
COLOR_FRAUD    = "#E74C3C"
COLOR_LEGIT    = "#2ECC71"
COLOR_RF       = "#3498DB"
COLOR_XGB      = "#9B59B6"
BG_COLOR       = "#F8F9FA"
TITLE_SIZE     = 15
LABEL_SIZE     = 12

plt.rcParams.update({
    "figure.facecolor": BG_COLOR,
    "axes.facecolor": BG_COLOR,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "DejaVu Sans",
})

os.makedirs("images", exist_ok=True)
os.makedirs("outputs", exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1. CLASS DISTRIBUTION
# ─────────────────────────────────────────────────────────────────────────────
def plot_class_distribution(df: pd.DataFrame, save_path: str = "images/01_class_distribution.png"):
    counts = df['Class'].value_counts()
    labels = ["Legitimate", "Fraudulent"]
    values = [counts[0], counts[1]]
    pcts   = [v / sum(values) * 100 for v in values]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor=BG_COLOR)
    fig.suptitle("Class Distribution — Legitimate vs Fraudulent Transactions",
                 fontsize=TITLE_SIZE, fontweight='bold', y=1.01)

    # Bar chart
    bars = axes[0].bar(labels, values, color=PALETTE_MAIN, edgecolor='white', width=0.5)
    axes[0].set_title("Transaction Count", fontsize=LABEL_SIZE)
    axes[0].set_ylabel("Count")
    for bar, v, p in zip(bars, values, pcts):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1500,
                     f"{v:,}\n({p:.2f}%)", ha='center', va='bottom', fontweight='bold')
    axes[0].set_ylim(0, max(values) * 1.15)

    # Pie chart
    wedges, texts, autotexts = axes[1].pie(
        values, labels=labels, autopct='%1.2f%%',
        colors=PALETTE_MAIN, startangle=90,
        wedgeprops={'edgecolor': 'white', 'linewidth': 2}
    )
    for at in autotexts:
        at.set_fontsize(11)
        at.set_fontweight('bold')
    axes[1].set_title("Proportion", fontsize=LABEL_SIZE)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 2. TRANSACTION AMOUNT DISTRIBUTION
# ─────────────────────────────────────────────────────────────────────────────
def plot_amount_distribution(df: pd.DataFrame, save_path: str = "images/02_amount_distribution.png"):
    fraud = df[df['Class'] == 1]['Amount']
    legit = df[df['Class'] == 0]['Amount']

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=BG_COLOR)
    fig.suptitle("Transaction Amount Distribution", fontsize=TITLE_SIZE, fontweight='bold')

    axes[0].hist(legit, bins=60, color=COLOR_LEGIT, alpha=0.8, edgecolor='white')
    axes[0].set_title("Legitimate Transactions", fontsize=LABEL_SIZE)
    axes[0].set_xlabel("Amount ($)")
    axes[0].set_ylabel("Frequency")
    axes[0].text(0.65, 0.85, f"Mean: ${legit.mean():.2f}\nMax: ${legit.max():.2f}",
                 transform=axes[0].transAxes, fontsize=10,
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

    axes[1].hist(fraud, bins=40, color=COLOR_FRAUD, alpha=0.8, edgecolor='white')
    axes[1].set_title("Fraudulent Transactions", fontsize=LABEL_SIZE)
    axes[1].set_xlabel("Amount ($)")
    axes[1].set_ylabel("Frequency")
    axes[1].text(0.55, 0.85, f"Mean: ${fraud.mean():.2f}\nMax: ${fraud.max():.2f}",
                 transform=axes[1].transAxes, fontsize=10,
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. TRANSACTION AMOUNT BOXPLOT
# ─────────────────────────────────────────────────────────────────────────────
def plot_amount_boxplot(df: pd.DataFrame, save_path: str = "images/03_amount_boxplot.png"):
    fig, ax = plt.subplots(figsize=(10, 6), facecolor=BG_COLOR)
    data_plot = [
        df[df['Class'] == 0]['Amount'].values,
        df[df['Class'] == 1]['Amount'].values
    ]
    bp = ax.boxplot(data_plot, patch_artist=True, notch=False,
                    medianprops=dict(color='black', linewidth=2))
    bp['boxes'][0].set_facecolor(COLOR_LEGIT)
    bp['boxes'][1].set_facecolor(COLOR_FRAUD)
    bp['boxes'][0].set_alpha(0.7)
    bp['boxes'][1].set_alpha(0.7)

    ax.set_xticklabels(['Legitimate', 'Fraudulent'], fontsize=LABEL_SIZE)
    ax.set_ylabel("Amount ($)", fontsize=LABEL_SIZE)
    ax.set_title("Transaction Amount — Boxplot Comparison", fontsize=TITLE_SIZE, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 4. TRANSACTIONS OVER TIME
# ─────────────────────────────────────────────────────────────────────────────
def plot_time_analysis(df: pd.DataFrame, save_path: str = "images/04_time_analysis.png"):
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), facecolor=BG_COLOR)
    fig.suptitle("Transaction Volume Over Time", fontsize=TITLE_SIZE, fontweight='bold')

    legit = df[df['Class'] == 0]
    fraud = df[df['Class'] == 1]

    axes[0].scatter(legit['Time'], legit['Amount'], alpha=0.1, s=1,
                    color=COLOR_LEGIT, label='Legitimate')
    axes[0].scatter(fraud['Time'], fraud['Amount'], alpha=0.6, s=8,
                    color=COLOR_FRAUD, label='Fraud')
    axes[0].set_xlabel("Time (seconds)")
    axes[0].set_ylabel("Amount ($)")
    axes[0].set_title("Scatter: Time vs Amount (Red = Fraud)", fontsize=LABEL_SIZE)
    axes[0].legend()

    axes[1].hist(legit['Time'], bins=80, color=COLOR_LEGIT, alpha=0.6,
                 label='Legitimate', density=True)
    axes[1].hist(fraud['Time'], bins=40, color=COLOR_FRAUD, alpha=0.7,
                 label='Fraud', density=True)
    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("Density")
    axes[1].set_title("Time Distribution — Legitimate vs Fraud", fontsize=LABEL_SIZE)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 5. CORRELATION HEATMAP
# ─────────────────────────────────────────────────────────────────────────────
def plot_correlation_heatmap(df: pd.DataFrame, save_path: str = "images/05_correlation_heatmap.png"):
    # Use top features correlated with Class
    corr = df.corr()['Class'].drop('Class').abs().sort_values(ascending=False)
    top_features = corr.head(15).index.tolist() + ['Class']
    corr_matrix = df[top_features].corr()

    fig, ax = plt.subplots(figsize=(14, 10), facecolor=BG_COLOR)
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="RdYlGn",
                ax=ax, linewidths=0.5, cbar_kws={"shrink": 0.8},
                annot_kws={"size": 8})
    ax.set_title("Feature Correlation Heatmap (Top 15 Features + Class)",
                 fontsize=TITLE_SIZE, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 6. TOP FEATURE CORRELATION WITH CLASS (BAR)
# ─────────────────────────────────────────────────────────────────────────────
def plot_feature_correlation_bar(df: pd.DataFrame, save_path: str = "images/06_feature_correlation_bar.png"):
    corr = df.corr()['Class'].drop('Class').sort_values()
    colors = [COLOR_FRAUD if v < 0 else COLOR_LEGIT for v in corr.values]

    fig, ax = plt.subplots(figsize=(12, 8), facecolor=BG_COLOR)
    bars = ax.barh(corr.index, corr.values, color=colors, edgecolor='white', height=0.7)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel("Correlation with Fraud (Class)", fontsize=LABEL_SIZE)
    ax.set_title("Feature Correlation with Fraud Label", fontsize=TITLE_SIZE, fontweight='bold')

    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=COLOR_FRAUD, label='Negative Correlation'),
                       Patch(facecolor=COLOR_LEGIT, label='Positive Correlation')]
    ax.legend(handles=legend_elements, loc='lower right')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 7. SMOTE — BEFORE vs AFTER
# ─────────────────────────────────────────────────────────────────────────────
def plot_smote_comparison(y_before, y_after, save_path: str = "images/07_smote_comparison.png"):
    import pandas as pd
    before_counts = pd.Series(y_before).value_counts().sort_index()
    after_counts  = pd.Series(y_after).value_counts().sort_index()

    labels = ['Legitimate (0)', 'Fraud (1)']
    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6), facecolor=BG_COLOR)
    bars1 = ax.bar(x - width/2, [before_counts[0], before_counts[1]],
                   width, label='Before SMOTE', color=[COLOR_LEGIT, COLOR_FRAUD], alpha=0.6)
    bars2 = ax.bar(x + width/2, [after_counts[0], after_counts[1]],
                   width, label='After SMOTE', color=[COLOR_LEGIT, COLOR_FRAUD], alpha=1.0)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=LABEL_SIZE)
    ax.set_ylabel("Count")
    ax.set_title("Class Balance — Before vs After SMOTE", fontsize=TITLE_SIZE, fontweight='bold')
    ax.legend()

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 500,
                f"{int(bar.get_height()):,}", ha='center', fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 500,
                f"{int(bar.get_height()):,}", ha='center', fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 8. CONFUSION MATRIX
# ─────────────────────────────────────────────────────────────────────────────
def plot_confusion_matrix(y_test, y_pred, model_name: str, save_path: str):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6), facecolor=BG_COLOR)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Legitimate', 'Fraud'],
                yticklabels=['Legitimate', 'Fraud'],
                linewidths=1, linecolor='white',
                cbar_kws={"shrink": 0.8},
                annot_kws={"size": 16, "weight": "bold"})
    ax.set_xlabel("Predicted Label", fontsize=LABEL_SIZE)
    ax.set_ylabel("True Label", fontsize=LABEL_SIZE)
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=TITLE_SIZE, fontweight='bold')

    # Add TP/TN/FP/FN labels
    tn, fp, fn, tp = cm.ravel()
    ax.text(0.25, 0.75, "TN", transform=ax.transAxes, ha='center', color='gray', fontsize=9)
    ax.text(0.75, 0.75, "FP", transform=ax.transAxes, ha='center', color='gray', fontsize=9)
    ax.text(0.25, 0.25, "FN", transform=ax.transAxes, ha='center', color='gray', fontsize=9)
    ax.text(0.75, 0.25, "TP", transform=ax.transAxes, ha='center', color='gray', fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 9. ROC CURVE (BOTH MODELS)
# ─────────────────────────────────────────────────────────────────────────────
def plot_roc_curves(results: list, save_path: str = "images/10_roc_curves.png"):
    fig, ax = plt.subplots(figsize=(9, 7), facecolor=BG_COLOR)
    colors = [COLOR_RF, COLOR_XGB]
    for res, color in zip(results, colors):
        ax.plot(res['fpr'], res['tpr'], color=color, linewidth=2.5,
                label=f"{res['model_name']} (AUC = {res['roc_auc']:.4f})")
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
    ax.fill_between(results[0]['fpr'], results[0]['tpr'], alpha=0.08, color=COLOR_RF)
    ax.fill_between(results[1]['fpr'], results[1]['tpr'], alpha=0.08, color=COLOR_XGB)
    ax.set_xlabel("False Positive Rate", fontsize=LABEL_SIZE)
    ax.set_ylabel("True Positive Rate", fontsize=LABEL_SIZE)
    ax.set_title("ROC Curve — Model Comparison", fontsize=TITLE_SIZE, fontweight='bold')
    ax.legend(fontsize=11)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 10. PRECISION-RECALL CURVE (BOTH MODELS)
# ─────────────────────────────────────────────────────────────────────────────
def plot_precision_recall(results: list, save_path: str = "images/11_precision_recall.png"):
    fig, ax = plt.subplots(figsize=(9, 7), facecolor=BG_COLOR)
    colors = [COLOR_RF, COLOR_XGB]
    for res, color in zip(results, colors):
        ax.plot(res['recall_vals'], res['precision_vals'], color=color, linewidth=2.5,
                label=f"{res['model_name']} (AP = {res['avg_precision']:.4f})")
    ax.axhline(y=0.5, color='gray', linestyle='--', linewidth=1, label='Baseline')
    ax.set_xlabel("Recall", fontsize=LABEL_SIZE)
    ax.set_ylabel("Precision", fontsize=LABEL_SIZE)
    ax.set_title("Precision-Recall Curve — Model Comparison", fontsize=TITLE_SIZE, fontweight='bold')
    ax.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 11. FEATURE IMPORTANCE (RANDOM FOREST)
# ─────────────────────────────────────────────────────────────────────────────
def plot_feature_importance(model, feature_names: list,
                             model_name: str, save_path: str):
    importances = model.feature_importances_
    indices = np.argsort(importances)[-20:][::-1]
    top_features = [feature_names[i] for i in indices]
    top_importances = importances[indices]

    fig, ax = plt.subplots(figsize=(12, 7), facecolor=BG_COLOR)
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(top_features)))
    bars = ax.barh(top_features[::-1], top_importances[::-1],
                   color=colors, edgecolor='white', height=0.7)
    ax.set_xlabel("Feature Importance Score", fontsize=LABEL_SIZE)
    ax.set_title(f"Top 20 Feature Importances — {model_name}",
                 fontsize=TITLE_SIZE, fontweight='bold')
    for bar, val in zip(bars, top_importances[::-1]):
        ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va='center', fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 12. MODEL COMPARISON BAR CHART
# ─────────────────────────────────────────────────────────────────────────────
def plot_model_comparison(comparison_df, save_path: str = "images/14_model_comparison.png"):
    metrics = ["Precision", "Recall", "F1 Score", "ROC-AUC"]
    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 7), facecolor=BG_COLOR)
    rf_vals  = [comparison_df.iloc[0][m] for m in metrics]
    xgb_vals = [comparison_df.iloc[1][m] for m in metrics]

    bars1 = ax.bar(x - width/2, rf_vals,  width, label='Random Forest', color=COLOR_RF,  alpha=0.85)
    bars2 = ax.bar(x + width/2, xgb_vals, width, label='XGBoost',       color=COLOR_XGB, alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=LABEL_SIZE)
    ax.set_ylabel("Score", fontsize=LABEL_SIZE)
    ax.set_ylim(0, 1.1)
    ax.set_title("Model Performance Comparison — Random Forest vs XGBoost",
                 fontsize=TITLE_SIZE, fontweight='bold')
    ax.legend(fontsize=11)

    for bar in bars1 + bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha='center', fontsize=9, fontweight='bold')

    ax.axhline(y=0.9, color='gray', linestyle=':', linewidth=1, alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 13. FRAUD ALERT SIMULATION
# ─────────────────────────────────────────────────────────────────────────────
def plot_fraud_alert_simulation(X_test, y_test, y_prob, save_path: str = "images/15_fraud_alert_simulation.png"):
    import pandas as pd
    n = min(200, len(X_test))
    indices = np.random.choice(len(X_test), n, replace=False)
    probs  = y_prob[indices]
    actual = np.array(y_test)[indices]

    fig, ax = plt.subplots(figsize=(14, 6), facecolor=BG_COLOR)
    colors = [COLOR_FRAUD if a == 1 else COLOR_LEGIT for a in actual]
    ax.bar(range(n), probs, color=colors, alpha=0.7, width=1.0)
    ax.axhline(y=0.5, color='black', linestyle='--', linewidth=1.5, label='Decision Threshold (0.5)')
    ax.set_xlabel("Transaction Index (Sample)", fontsize=LABEL_SIZE)
    ax.set_ylabel("Fraud Probability Score", fontsize=LABEL_SIZE)
    ax.set_title("Fraud Alert Simulation — Probability Scores per Transaction",
                 fontsize=TITLE_SIZE, fontweight='bold')

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=COLOR_FRAUD, label='Actual Fraud'),
        Patch(facecolor=COLOR_LEGIT, label='Actual Legitimate'),
        plt.Line2D([0], [0], color='black', linestyle='--', label='Decision Threshold (0.5)')
    ]
    ax.legend(handles=legend_elements, fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {save_path}")
