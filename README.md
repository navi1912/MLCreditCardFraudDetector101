# FraudShield — Credit Card Fraud Detection

A machine learning project that detects fraudulent credit card transactions using a Random Forest Classifier, trained on a highly imbalanced real-world dataset of 284,807 transactions.

---

## Overview

Credit card fraud is a critical problem in financial security. This project builds a binary classification model that learns to distinguish fraudulent transactions from legitimate ones using anonymized transaction data. Despite a severe class imbalance (only 0.17% of transactions are fraudulent), the model achieves strong performance with a Matthews Correlation Coefficient of ~0.86.

---

## Dataset

This project uses the [Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) from Kaggle.

- **Total transactions:** 284,807
- **Fraudulent transactions:** 492 (0.17%)
- **Legitimate transactions:** 284,315 (99.83%)
- **Features:** 30 input features + 1 target column (`Class`)

### Feature Description

| Feature | Description |
|---|---|
| `V1` – `V28` | Anonymized PCA-transformed components of the original transaction features (kept private for confidentiality) |
| `Amount` | Transaction amount in USD |
| `Time` | Seconds elapsed since the first transaction in the dataset |
| `Class` | Target label — `0` = Legitimate, `1` = Fraud |

> The V features are the result of Principal Component Analysis (PCA) applied to the original raw transaction data. This preserves fraud-detection signal while protecting cardholder privacy.

---

## Project Structure

```
CreditCard/
├── creditcard.py               # Main script
├── creditcard.csv              # Dataset (download from Kaggle — not included)
├── correlation_matrix.png      # Feature correlation heatmap
├── confusion_matrix.png        # Model confusion matrix
├── feature_importance.png      # Top 15 feature importances
├── amount_distribution.png     # Transaction amount distribution by class
└── README.md
```

---

## Installation

### Prerequisites

- Python 3.8+
- pip

### Install dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

---

## Usage

1. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place `creditcard.csv` in the project folder.

2. Update the `DATA_PATH` variable in `creditcard.py` to point to your CSV file:

```python
DATA_PATH = "/your/path/to/creditcard.csv"
```

3. Run the script:

```bash
python creditcard.py
```

The script will train the model and save four visualisation plots to the project directory.

---

## Methodology

### 1. Exploratory Data Analysis
- Class imbalance analysis
- Descriptive statistics for fraud vs. legitimate transaction amounts
- Feature correlation heatmap

### 2. Preprocessing
- Features (`X`) and labels (`Y`) separated
- 80/20 train/test split with `random_state=42` for reproducibility

### 3. Model
- **Algorithm:** Random Forest Classifier
- **Trees:** 100 estimators
- **Parallelism:** `n_jobs=-1` (uses all CPU cores)

### 4. Evaluation
The model is evaluated using metrics suited for imbalanced classification:

| Metric | Value | Why it matters |
|---|---|---|
| Accuracy | ~99.96% | Misleading here due to class imbalance |
| Precision | ~97.4% | Few false fraud alarms |
| Recall | ~76.5% | Proportion of actual frauds caught |
| F1-Score | ~0.857 | Harmonic mean of precision and recall |
| MCC | ~0.86 | Best single metric for imbalanced data |

### 5. Confusion Matrix Results

|  | Predicted Normal | Predicted Fraud |
|---|---|---|
| **True Normal** | 56,862 ✓ | 2 |
| **True Fraud** | 23 | 75 ✓ |

- **23 missed frauds** (False Negatives) — the primary area for improvement
- **2 false alarms** (False Positives) — minimal customer friction

---

## Visualisations

### Feature Correlation Matrix
Shows that PCA-transformed V features are nearly uncorrelated with each other by design, while some features (V11, V4, V7) show detectable correlation with the `Class` column.

### Top 15 Feature Importances
`V17`, `V12`, and `V14` are the three most important features, together contributing ~42% of the model's decision-making.

### Transaction Amount Distribution
Fraudulent transactions cluster heavily at low amounts (median ~$22), consistent with real-world card-testing behaviour.

---

## Limitations & Future Work

The current model has a recall of ~76.5%, meaning roughly 1 in 4 fraudulent transactions goes undetected. Potential improvements include:

- **SMOTE** — Synthetic Minority Oversampling to address class imbalance during training
- **Class weighting** — Use `class_weight='balanced'` in the RandomForestClassifier
- **Threshold tuning** — Lower the classification threshold below 0.5 to catch more fraud at the cost of more false alarms
- **XGBoost / LightGBM** — Gradient boosting models often outperform Random Forests on tabular imbalanced data
- **Cross-validation** — Replace single train/test split with k-fold CV for more robust evaluation

---

## License

This project is for educational purposes. The dataset is provided by the Machine Learning Group at ULB (Université Libre de Bruxelles) and is available under the [Open Database License](https://opendatacommons.org/licenses/odbl/1-0/).

---

## Acknowledgements

- Dataset: [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- ML Group, ULB — Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson, Gianluca Bontempi
