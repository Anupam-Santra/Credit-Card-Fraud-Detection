# 🏦 Credit Card Fraud Detection System

<p align="center">
  <img src="images/01_class_distribution.png" alt="Class Distribution" width="700"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python" />
  <img src="https://img.shields.io/badge/scikit--learn-1.4.0-orange?style=flat-square&logo=scikit-learn" />
  <img src="https://img.shields.io/badge/XGBoost-2.0.3-green?style=flat-square" />
  <img src="https://img.shields.io/badge/SMOTE-Imbalanced--Learn-red?style=flat-square" />
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=flat-square" />
</p>

---

## 📌 Overview

This project builds a complete **machine learning pipeline** to detect fraudulent credit card transactions. It uses the real-world Kaggle Credit Card Fraud Detection dataset (284,807 transactions, 492 fraud cases) and tackles the extreme class imbalance problem using **SMOTE**.

Two models are trained and compared:
- **Random Forest** — ensemble of decision trees
- **XGBoost** — gradient boosted trees

Both models achieve **ROC-AUC > 0.97**, with high recall to minimise missed fraud cases.

---

## 🎯 Problem Statement

Credit card fraud costs the global financial industry billions of dollars annually. Banks and fintech companies need automated systems that can:

- Detect fraudulent transactions **in real time**
- Minimise **false negatives** (missed fraud) — these are the most costly
- Balance **false positives** — too many alerts annoy legitimate customers
- Handle highly **imbalanced data** where fraud is < 0.2% of transactions

---

## 🔬 Dataset

| Property | Value |
|---|---|
| Source | [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) |
| Total Transactions | 284,807 |
| Fraudulent | 492 (0.1727%) |
| Legitimate | 284,315 (99.8273%) |
| Features | 30 (V1–V28, Amount, Time) |
| Missing Values | None |

> **Note:** Features V1–V28 are PCA-transformed to protect cardholder privacy. `Amount` and `Time` are the original raw features.

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.10+ |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Imbalance Handling | Imbalanced-Learn (SMOTE) |
| Visualisation | Matplotlib, Seaborn |
| Model Persistence | Joblib |
| Notebook | Jupyter Notebook |

---

## 🏗️ Project Architecture

```
Transaction Data (CSV)
        │
        ▼
┌─────────────────────┐
│   Data Loading      │  ← Load creditcard.csv (284,807 rows)
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│   Preprocessing     │  ← Scale Amount & Time, drop originals
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Train/Test Split   │  ← 80% train / 20% test (stratified)
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│       SMOTE         │  ← Balance fraud class (training only)
└────────┬────────────┘
         │
         ▼
┌─────────────────────────────────────┐
│   Model Training                    │
│   ├── Random Forest (100 trees)     │
│   └── XGBoost (100 estimators)      │
└────────┬────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────┐
│   Evaluation                        │
│   Accuracy / Precision / Recall     │
│   F1 / ROC-AUC / Confusion Matrix   │
└────────┬────────────────────────────┘
         │
         ▼
┌─────────────────────┐
│   Fraud Alert       │  ← HIGH RISK / MEDIUM RISK / SAFE
└─────────────────────┘
```

---

## 📁 Folder Structure

```
Credit-Card-Fraud-Detection/
│
├── data/
│   └── creditcard.csv              ← Dataset (place here before running)
│
├── notebooks/
│   └── fraud_detection.ipynb       ← Full EDA + training notebook
│
├── src/
│   ├── preprocessing.py            ← Data loading, scaling, SMOTE
│   ├── model.py                    ← RF + XGBoost training & saving
│   ├── evaluation.py               ← Metrics, comparison table
│   └── visualization.py            ← All chart generation
│
├── models/
│   ├── random_forest.pkl           ← Trained Random Forest
│   ├── xgboost.pkl                 ← Trained XGBoost
│   └── scaler.pkl                  ← Fitted StandardScaler
│
├── outputs/
│   ├── predictions.csv             ← Test set predictions + risk alerts
│   └── model_comparison.csv        ← Side-by-side metric comparison
│
├── images/
│   ├── 01_class_distribution.png
│   ├── 02_amount_distribution.png
│   ├── 03_amount_boxplot.png
│   ├── 04_time_analysis.png
│   ├── 05_correlation_heatmap.png
│   ├── 06_feature_correlation_bar.png
│   ├── 07_smote_comparison.png
│   ├── 08_confusion_matrix_rf.png
│   ├── 09_confusion_matrix_xgb.png
│   ├── 10_roc_curves.png
│   ├── 11_precision_recall.png
│   ├── 12_feature_importance_rf.png
│   ├── 13_feature_importance_xgb.png
│   ├── 14_model_comparison.png
│   └── 15_fraud_alert_simulation.png
│
├── main.py                         ← Full pipeline entry point
├── generate_notebook.py            ← Generates the .ipynb file
├── requirements.txt                ← Python dependencies
├── setup.bat                       ← Windows one-click setup
└── README.md                       ← This file
```

---

## ⚙️ Installation & Setup (Windows)

### Step 1 — Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/Credit-Card-Fraud-Detection.git
cd Credit-Card-Fraud-Detection
```

### Step 2 — Download the Dataset
1. Go to: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. Download `creditcard.csv`
3. Place it in the `data/` folder

### Step 3 — Run Automated Setup (Windows)
```bash
setup.bat
```
This creates a virtual environment and installs all dependencies automatically.

**Or manually:**
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

---

## 🚀 How to Run

### Option A — Full Pipeline (Recommended)
```bash
python main.py
```

This runs everything: loading → EDA → preprocessing → SMOTE → training → evaluation → visualisation → predictions.

Expected runtime: **5–10 minutes** on a standard machine.

### Option B — Jupyter Notebook
```bash
jupyter notebook notebooks/fraud_detection.ipynb
```

Run cells sequentially for a step-by-step walkthrough with inline visualisations.

---

## 📊 Results

### Model Performance

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---|---|---|---|---|
| **Random Forest** | 99.77% | 41.92% | 84.69% | 56.08% | **0.9800** |
| XGBoost | 99.69% | 34.55% | 86.73% | 49.42% | 0.9760 |

> **Winner: Random Forest** — higher F1 Score and ROC-AUC

### Why Recall Matters More Than Precision in Fraud Detection

- **Missing a fraud (False Negative)** = financial loss + customer harm → Very bad
- **Flagging a legitimate transaction (False Positive)** = minor inconvenience → Manageable
- Therefore, **high recall is the priority**, even at some cost to precision

---

## 📈 Visualisations

### Class Distribution
<img src="images/01_class_distribution.png" width="700"/>

### SMOTE — Before vs After Balancing
<img src="images/07_smote_comparison.png" width="600"/>

### Confusion Matrix — Random Forest
<img src="images/08_confusion_matrix_rf.png" width="500"/>

### ROC Curves — Both Models
<img src="images/10_roc_curves.png" width="600"/>

### Precision-Recall Curves
<img src="images/11_precision_recall.png" width="600"/>

### Feature Importance — Random Forest
<img src="images/12_feature_importance_rf.png" width="700"/>

### Model Comparison
<img src="images/14_model_comparison.png" width="700"/>

### Fraud Alert Simulation
<img src="images/15_fraud_alert_simulation.png" width="750"/>

---

## 🔔 Alert System

The pipeline includes a fraud probability scoring system:

| Score Range | Risk Level | Action |
|---|---|---|
| > 0.80 | 🚨 HIGH RISK | Block transaction |
| 0.50 – 0.80 | ⚠️ MEDIUM RISK | Flag for manual review |
| < 0.50 | ✅ SAFE | Approve transaction |

Results are saved to `outputs/predictions.csv` with full probability scores.

---

## 🧠 Key Concepts Demonstrated

- **Handling class imbalance** with SMOTE (minority oversampling)
- **Feature scaling** with StandardScaler
- **Stratified train/test split** to preserve fraud ratio
- **Ensemble learning** with Random Forest
- **Gradient boosting** with XGBoost
- **Evaluation metrics** appropriate for imbalanced classification
- **ROC-AUC and Precision-Recall curves** for threshold analysis
- **Feature importance** for model explainability
- **Model persistence** using Joblib

---

## 🎓 Interview Talking Points

**Q: Why did you use SMOTE instead of just class weights?**
> SMOTE creates synthetic fraud samples so the model learns richer fraud patterns. Class weights penalise misclassification differently, but the model still sees very few fraud examples. Both techniques are valid; I used SMOTE for better generalisation.

**Q: Why is ROC-AUC preferred over accuracy here?**
> Accuracy is misleading on imbalanced data. A model that predicts "legitimate" for everything achieves 99.83% accuracy but catches zero fraud. ROC-AUC measures the model's ability to discriminate between classes at all thresholds.

**Q: How would you deploy this in production?**
> I'd wrap the model in a FastAPI service, deploy it on a cloud platform (AWS/GCP), and feed it real-time transaction data via a Kafka stream. The model would be retrained monthly as fraud patterns evolve.

---

## 📜 License

This project is licensed under the MIT License.

---

## 👤 Author

**Your Name**  
Data Science & Machine Learning  
[GitHub](https://github.com/YOUR_USERNAME) | [LinkedIn](https://linkedin.com/in/YOUR_USERNAME)

---

*Built for placement preparation — demonstrating end-to-end ML pipeline skills for Data Science, Machine Learning, and Banking Analytics roles.*
