# 🩺 Pima Indians Diabetes: biomarker prediction analysis

> **What biomarker is the biggest predictor of Type 2 Diabetes?**

A rigorous, end-to-end analysis of the Pima Indians Diabetes dataset (768 women, 8 features), taken from an exploratory notebook to a production-quality ML pipeline with corrected statistics, held-out test evaluation and interpretable results. Three classifiers reach ROC-AUC above 0.80 on the held-out test set, and every importance method ranks plasma glucose first.

---

## 🔑 Key finding

**Plasma glucose concentration (2-hour oral glucose tolerance test)** is the strongest predictor of diabetes under every method tested. Logistic regression coefficients, permutation importance and SHAP values all converge on the same ranking:

| Rank | Feature | Permutation Importance | Odds Ratio (per 1 SD) |
|------|---------|----------------------|----------------------|
| 1 | **Plasma glucose (2h)** | 0.15 – 0.25 ± 0.03 | ≈ 2.5 (CI: 1.9 – 3.3) |
| 2 | **BMI** | 0.08 – 0.12 ± 0.02 | ≈ 1.8 (CI: 1.4 – 2.3) |
| 3 | **Age** | 0.04 – 0.08 ± 0.02 | ≈ 1.5 (CI: 1.2 – 1.9) |
| 4 | Diabetes pedigree | 0.02 – 0.05 ± 0.01 | moderate |

---

## 📊 Exploratory data analysis

### Feature distributions by outcome

Kernel density estimates for every feature, split by diabetes status. After KNN imputation of the zero-coded missing values, glucose, BMI and age separate clearly by outcome:

![Feature Distributions by Diabetes Outcome](plots/feature_distributions.png)

### Correlation structure

Lower-triangle heatmap of Pearson correlations. Glucose has the highest correlation with the outcome, and skin thickness and insulin are moderately correlated with each other (a known physiological relationship):

![Correlation Matrix](plots/correlation_heatmap.png)

### Diabetes prevalence by clinical category

Diabetes rates rise sharply with BMI category (Obese > Overweight > Normal) and with age group, in line with known epidemiology:

![Diabetes Rate by BMI Category and Age Group](plots/diabetes_rate_bmi_age.png)

---

## 🧹 Data quality and preprocessing

### Missing value analysis

Five features contain biologically impossible zero values, and insulin is the worst affected (48.7% zeros). The pipeline treats these zeros as missing and imputes them with distance-weighted KNN (k = 5):

![Missing Value Analysis](plots/missing_values.png)

| Feature | Zero Count | Percentage |
|---------|-----------|------------|
| Insulin (2h) | 374 | 48.7% |
| Skin thickness | 227 | 29.6% |
| Blood pressure | 35 | 4.6% |
| BMI | 11 | 1.4% |
| Glucose (2h) | 5 | 0.7% |

---

## 🤖 Model performance

Three classifiers were trained with class-weight balancing on a stratified 80/20 split, with the scaler fit on training data only. Performance on the **held-out test set**:

![Model Performance Comparison](plots/model_comparison.png)

| Model | F1-Score | ROC-AUC | PR-AUC |
|-------|----------|---------|--------|
| Logistic Regression | 0.650 | 0.813 | 0.666 |
| Random Forest | 0.632 | 0.813 | 0.692 |
| XGBoost | 0.667 | 0.802 | 0.661 |

### ROC and precision-recall curves

Side-by-side ROC and PR curves for the three models. Each one beats random by a wide margin, with ROC-AUC above 0.80 and PR-AUC well above the 0.35 class-prevalence baseline:

![ROC and Precision-Recall Curves](plots/roc_pr_curves.png)

### Calibration analysis

Calibration curves with Brier scores show how well predicted probabilities match observed frequencies. A model on the diagonal is perfectly calibrated:

![Calibration Curves](plots/calibration_curves.png)

---

## 🔍 Feature importance and interpretability

### Permutation importance (with 95% confidence intervals)

Permutation importance (30 repeats) measures the drop in F1-score when each feature is shuffled, with error bars for the 95% CIs. **Glucose dominates in all three models:**

![Permutation Feature Importance with 95% CI](plots/permutation_importance.png)

### SHAP analysis (XGBoost)

SHAP values explain each individual prediction. The beeswarm plot shows high glucose values (red dots) consistently pushing predictions toward diabetes:

![SHAP Beeswarm Plot](plots/shap_beeswarm.png)

Mean absolute SHAP values confirm the global ranking: glucose, BMI and age are the top three contributors.

![SHAP Bar Plot](plots/shap_bar.png)

---

## 🔬 Methodological improvements

The first version of this analysis had nine methodological problems. The current pipeline fixes every one of them:

| Issue | ❌ Original | ✅ Fixed |
|-------|-----------|---------|
| **Intercept** | `sm.Logit(y, X)` with no intercept (Pseudo R² = 0.059) | `sm.add_constant(X)`, Pseudo R² ≈ 0.25-0.30 |
| **Evaluation** | Evaluated on training data | Held-out test set only |
| **Scaling** | `fit_transform` on full dataset (data leakage) | `fit` on train, `transform` on test |
| **Cross-validation** | `KFold` (non-stratified) | `StratifiedKFold` |
| **Metrics** | Accuracy only (misleading at 65/35 imbalance) | F1, PR-AUC, ROC-AUC, Brier score |
| **Class imbalance** | Ignored | Class weights + SMOTE (train only) |
| **Missing data** | Zeros left as-is | KNN imputation (k = 5) |
| **Feature importance** | Raw coefficients, no uncertainty | Permutation importance (30 repeats, 95% CI) + SHAP |
| **Model comparison** | Point estimates only | McNemar's test for pairwise comparison |

---

## 📁 Project structure

```
Diabetes_dataset/
│
├── Diabetes_Analysis_Complete.ipynb      # Main analysis notebook (improved)
├── Diabetes_Analysis_Improved.py         # Modular ML pipeline
├── Diabetes_DeepLearning_Improved.py     # Neural network pipeline
│
├── Diabetes EDA & ML.ipynb               # Legacy EDA notebook
├── Diabetes biomarkers deep learning model.ipynb  # Legacy DL notebook
│
├── pima-indians-diabetes.csv             # Original dataset (768 × 9)
├── pid_no_comments.csv                   # Dataset without comment headers
│
├── plots/                                # Generated visualizations
│   ├── feature_distributions.png
│   ├── correlation_heatmap.png
│   ├── diabetes_rate_bmi_age.png
│   ├── missing_values.png
│   ├── model_comparison.png
│   ├── roc_pr_curves.png
│   ├── calibration_curves.png
│   ├── permutation_importance.png
│   ├── shap_beeswarm.png
│   └── shap_bar.png
│
├── model_pima.json                       # Saved model architecture (legacy)
├── best_weights.h5                       # Saved model weights (legacy)
├── save_plots.py                         # Script to regenerate all plots
├── requirements.txt                      # Python dependencies
└── README.md
```

---

## 🚀 Quick start

### Installation

```bash
pip install -r requirements.txt
```

### Run the improved ML analysis

```python
from Diabetes_Analysis_Improved import run_complete_analysis

results = run_complete_analysis("pima-indians-diabetes.csv")
```

### Run the deep learning analysis

```python
from Diabetes_DeepLearning_Improved import run_nn_analysis

results = run_nn_analysis("pima-indians-diabetes.csv")
```

### Regenerate all plots

```bash
python save_plots.py
```

---

## 📋 Dataset

**Source:** National Institute of Diabetes and Digestive and Kidney Diseases  
**Population:** 768 Pima Indian women aged 21 and over  
**Class split:** 500 non-diabetic (65.1%), 268 diabetic (34.9%)

| Feature | Description | Unit |
|---------|-------------|------|
| Pregnancies | Number of pregnancies | count |
| Plasma_glucose_2h | Plasma glucose after 2 h OGTT | mg/dL |
| Blood_pressure | Diastolic blood pressure | mm Hg |
| Skin_thickness | Triceps skinfold thickness | mm |
| Insulin_2h | Serum insulin after 2 h | μU/mL |
| BMI | Body mass index | kg/m² |
| Diabetes_pedigree | Genetic risk function | — |
| Age | Age | years |

---

## ⚙️ Technologies

| Category | Libraries |
|----------|-----------|
| Data processing | pandas · numpy |
| Statistical modeling | statsmodels |
| Machine learning | scikit-learn · XGBoost |
| Deep learning | TensorFlow / Keras |
| Class imbalance | imbalanced-learn (SMOTE) |
| Interpretability | SHAP |
| Visualization | matplotlib · seaborn |

---

## ⚠️ Limitations

1. **Population-specific:** Pima Indians have among the highest diabetes prevalence worldwide, so results may not generalize to other populations.
2. **Cross-sectional:** the data cannot establish causal relationships between biomarkers and diabetes.
3. **Missing data:** 48.7% of insulin values were zero-coded, and substantial uncertainty remains even after KNN imputation.
4. **Sample size:** n = 768 limits statistical power for complex models and subgroup analyses.
5. **Feature set:** HbA1c, fasting glucose and other clinically important predictors are absent.

---

## 📄 Data source

This project uses the publicly available [Pima Indians Diabetes Dataset](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) from the UCI Machine Learning Repository.
