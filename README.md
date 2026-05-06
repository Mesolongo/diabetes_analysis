# Project 4 — Pima Indians Diabetes: Binary Classification with Feature Engineering

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.0+-150458?logo=pandas&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-F7931E?logo=scikit-learn&logoColor=white)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

## Overview

This project builds a binary classification pipeline to predict diabetes onset using the **Pima Indians Diabetes Database**. It introduces **feature engineering** as a new skill — creating clinically meaningful variables from raw features to improve model signal.

The project is split across two notebooks: one for data cleaning and EDA, and one for feature engineering, preprocessing, modeling, and evaluation.

---

## Dataset

| Property | Details |
|---|---|
| Source | [Pima Indians Diabetes Database](https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv) |
| Rows | 768 |
| Features | 8 numeric features + 1 binary target |
| Target | `Outcome` — 0 (no diabetes) / 1 (diabetes) |
| Class balance | 65.1% non-diabetic / 34.9% diabetic (moderate imbalance) |

**Features:** `Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`

---

## Project Structure

```
project-4-pima-diabetes/
│
├── notebook_1_cleaning_eda.ipynb          # Stages 1–3: Loading, cleaning, EDA
├── notebook_2_feature_engineering_modeling.ipynb  # Stages 4–8: Feature engineering, preprocessing, modeling, evaluation
└── README.md
```

---

## Notebooks

### Notebook 1 — Data Cleaning & EDA
Covers dataset loading, detection and handling of biologically impossible zero values, group-based median imputation, class balance analysis, feature distributions, and correlation analysis.

### Notebook 2 — Feature Engineering, Preprocessing, Modeling & Evaluation
Covers creation of four engineered features, one-hot encoding, stratified train/test split, selective scaling, Logistic Regression and Random Forest classifiers, confusion matrices, classification reports, ROC-AUC curves, and feature importance interpretation.

---

## Key Steps

### Data Cleaning — Group-Based Median Imputation

Five columns (`Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`) contained biologically impossible zero values — the dataset's way of encoding missing data. These were replaced with `NaN` and imputed using the **median per `Outcome` group** rather than the global column median.

This preserves biological signal: the median glucose for diabetic patients (140.0 mg/dL) crosses the clinical diagnostic threshold of 126 mg/dL, while the non-diabetic group (107.5 mg/dL) stays well below it — a distinction that global imputation would partially erase.

### Feature Engineering

Four new features were created from domain knowledge:

| Feature | Method | Rationale |
|---|---|---|
| `BMI_Category` | Clinical binning (Underweight / Normal / Overweight / Obese) | Encodes WHO obesity classification |
| `Glucose_risk_tier` | Clinical binning (Normal / Prediabetic / Diabetic Range) | Based on ADA diagnostic thresholds |
| `Glucose_BMI` | Interaction term (Glucose × BMI) | Captures compounding risk of simultaneously high glucose and BMI |
| `Age_Group` | Decade binning via `pd.cut()` | Groups patients into clinically relevant age brackets |

### Preprocessing

- Categorical features encoded with `pd.get_dummies(drop_first=True)` to avoid multicollinearity
- 80/20 train/test split with `stratify=y` to preserve class ratio
- `StandardScaler` applied **only to numeric columns**, identified dynamically via `select_dtypes(include='number')` — dummy columns excluded
- Scaler fit on training set only to prevent data leakage

---

## Results

| Metric | Logistic Regression | Random Forest |
|---|---|---|
| Accuracy | 73% | 75% |
| Precision (class 1) | 0.62 | 0.65 |
| Recall (class 1) | 0.57 | 0.63 |
| F1-score (class 1) | 0.60 | 0.64 |
| ROC-AUC | 0.84 | 0.94 |

### Feature Importance (Random Forest)

The top features by importance were: `Insulin` (1st), `Glucose_BMI` (2nd), `Glucose` (3rd), `SkinThickness` (4th).

The engineered interaction term `Glucose_BMI` ranked **2nd above raw `Glucose`**, validating the feature engineering step. Categorical binning features ranked lower — binning a continuous variable loses numerical granularity, while interaction terms on continuous variables preserve the full range and provide richer signal to tree-based models.

---

## Model Selection

**Logistic Regression** was selected as the preferred model for three reasons:

1. **Consistency** — AUC of 0.84 is coherent with its accuracy and F1-score, with no unexplained gap suggesting overfitting
2. **Interpretability** — in a medical context, explainability matters as much as performance; coefficients provide direct feature-level insight
3. **Generalizability** — on small datasets (768 rows), simpler models tend to generalize more reliably than complex ensemble methods

The Random Forest AUC of 0.94 is inconsistent with its modest advantage in accuracy and F1 (2–4 percentage points), which is a red flag for overfitting on this small dataset.

---

## Limitations

- **Small dataset:** 768 rows limits generalizability; the Random Forest AUC gap would likely shrink on a larger validation set
- **Class imbalance:** The 65/35 split causes both models to miss roughly 4 in 10 diabetic patients; class weighting or SMOTE could improve minority class recall
- **Population specificity:** Data was collected from Pima Indian women aged 21+; findings may not transfer to other demographic groups
- **Categorical binning trade-off:** Clinical tiers add interpretability but reduce predictive signal compared to continuous variables

---

## Skills Demonstrated

- Domain-aware data cleaning (biologically impossible value detection)
- Group-based median imputation to preserve class-level signal
- Feature engineering: interaction terms, clinical binning, `pd.cut()`
- One-hot encoding with `pd.get_dummies()`
- Stratified train/test split
- Selective feature scaling with `select_dtypes()`
- Binary classification with Logistic Regression and Random Forest
- Model evaluation: confusion matrix, classification report, ROC-AUC
- Overfitting detection through metric consistency analysis
- Feature importance interpretation

---

## Environment

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

---

## Author

**Meschac** — M.Sc. Bioengineering candidate, Cyprus International University  
GitHub: [github.com/Mesolongo](https://github.com/Mesolongo)
