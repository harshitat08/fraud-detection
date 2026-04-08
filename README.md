```markdown
# Fraud Detection ML System

A production-grade machine learning pipeline for credit card fraud detection. Handles severe class imbalance using SMOTE and class weighting, trains multiple models, and evaluates using fraud-appropriate metrics — not accuracy.

---

## Features

- **Class Distribution & EDA** — visualises the 1:580 fraud imbalance and explains why accuracy is a useless metric here
- **SMOTE Oversampling** — generates synthetic fraud samples by interpolating between real fraud transactions in feature space
- **Three Models Compared** — Logistic Regression (baseline), Random Forest, and Gradient Boosting trained with different imbalance strategies
- **Fraud-Correct Evaluation** — PR-AUC and Recall as primary metrics, never accuracy
- **Business Impact Analysis** — threshold vs cost curve showing the trade-off between missed fraud and false alarms
- **Feature Importance** — which transaction signals drive fraud predictions most

---

## Metrics

| Metric | Method |
|--------|--------|
| Precision | TP / (TP + FP) |
| Recall | TP / (TP + FN) — % of fraud caught |
| F1 Score | Harmonic mean of precision and recall |
| ROC-AUC | Area under the ROC curve |
| PR-AUC | Area under Precision-Recall curve — primary metric |
| ~~Accuracy~~ | Never used — 99.83% accuracy = catching 0 fraud |

---

## Imbalance Strategies

| Model | Strategy |
|-------|----------|
| Logistic Regression | class_weight='balanced' |
| Random Forest | SMOTE + balanced_subsample |
| Gradient Boosting | class_weight='balanced' |

---

## Project Structure

```
fraud_detection/
├── src/
│   ├── data.py          # Data loading, EDA, preprocessing
│   ├── model.py         # Model training and imbalance handling
│   └── evaluation.py    # Metrics, plots, business impact
├── main.py              # Pipeline entry point
└── requirements.txt
```

Each module has a single responsibility — `data.py` handles I/O, `model.py` handles training, `evaluation.py` handles all metrics and charts. This makes every layer independently testable and easy to extend.

---

## Installation

```bash
git clone https://github.com/harshitat08/fraud-detection.git
cd fraud-detection
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## Usage

**Standard run**
```bash
python3 main.py
```

**With real Kaggle dataset**
```bash
python3 main.py --data data/creditcard.csv
```

**With hyperparameter tuning**
```bash
python3 main.py --tune
```

**Skip EDA for faster run**
```bash
python3 main.py --no-eda
```

Generated charts are saved to `plots/` automatically.

---

## Sample Output

```
============================================================
  FRAUD DETECTION ML PIPELINE
  Metrics: PR-AUC, Recall, F1  (NOT accuracy)
============================================================

  Imbalance ratio: 1 fraud per 580 legitimate transactions
  A dummy model predicting all-legitimate gets 99.83% accuracy — useless!

  RANDOM_FOREST (threshold=0.580)
─────────────────────────────────────────────────────────
  Precision:   1.0000
  Recall:      1.0000  <- catch as much fraud as possible
  F1-Score:    1.0000
  ROC-AUC:     1.0000
  PR-AUC:      1.0000  <- primary metric

  Caught: 96/96 fraud cases (100.0%)
  Missed: 0  |  False alarms: 0 customers blocked
```

---

## Tech Stack

| Library | Purpose |
|---------|---------|
| `scikit-learn` | Models, preprocessing, metrics |
| `pandas` | Data manipulation |
| `numpy` | Matrix operations and SMOTE implementation |
| `matplotlib` / `seaborn` | Charts |
| `joblib` | Model serialisation |

---

## Possible Extensions

- XGBoost / LightGBM integration
- SHAP values for model explainability
- Streamlit web dashboard
- FastAPI real-time inference server
- Model monitoring and drift detection
```