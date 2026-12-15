# Pima diabetes predictors

Which routine measurements predict type 2 diabetes in the Pima Indians Diabetes data (768 women, 268 with diabetes)? Logistic regression, random forest and XGBoost all score 0.81 to 0.82 ROC-AUC on a held-out test set of 154 women. Plasma glucose ranks first under every importance method; the features after it change from model to model.

![Permutation importance per model](images/permutation_importance.png)

## The question

What biomarker is the biggest predictor of type 2 diabetes in this population, and do different models and importance methods agree on what comes next?

## Findings

- Glucose comes first for every model and every method. Shuffling it drops hold-out F1 by 0.163 for logistic regression, 0.108 for random forest and 0.065 for XGBoost. Its interval clears zero for the first two, not for XGBoost.
- After glucose the order depends on the model. Logistic regression puts pregnancies and pedigree next, random forest age and BMI, XGBoost BMI and age. Half of those six intervals cross zero, so ranks 2 and 3 are not stable on 154 test rows.
- SHAP on XGBoost gives glucose 1.40, BMI 0.85 and insulin 0.52 mean |SHAP| (log-odds). Pedigree and age tie at 0.48.
- In the logistic model, four features have odds ratios whose interval stays above 1: glucose, BMI, pregnancies and pedigree. Age, skin thickness, blood pressure and insulin do not, once the others are in the model.
- Diabetes rate climbs with BMI: 6.9% in the normal range (7 of 102), 22.3% overweight, 46.4% obese (219 of 472). By age it rises from 14.2% (ages 21 to 24) to 51.8% (35 to 49), then 48.3% at 50 and over.

Odds ratios per 1 SD, logistic regression with intercept on the 614 training rows:

| Feature | Odds ratio (95% CI) | p |
|---|---|---|
| Glucose | 3.35 (2.49 to 4.51) | <0.001 |
| BMI | 1.86 (1.39 to 2.49) | <0.001 |
| Pregnancies | 1.45 (1.14 to 1.85) | 0.003 |
| Pedigree | 1.26 (1.01 to 1.56) | 0.038 |
| Skin thickness | 1.17 (0.89 to 1.55) | 0.27 |
| Age | 1.16 (0.91 to 1.48) | 0.24 |
| Blood pressure | 0.96 (0.76 to 1.21) | 0.72 |
| Insulin | 0.93 (0.71 to 1.23) | 0.62 |

McFadden pseudo R-squared is 0.302.

![Diabetes rate by BMI category and age group](images/diabetes_rate_bmi_age.png)

## Data

`data/pima-indians-diabetes.csv`, 768 women of Pima heritage aged 21 to 81, 8 measurements and a diabetes outcome: 500 without diabetes, 268 with (34.9%). The data comes from the National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK); the same 768 rows are on [Kaggle](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database).

| Column | Measurement |
|---|---|
| Pregnancies | Number of pregnancies |
| Plasma_glucose_2h | Plasma glucose 2 h into an oral glucose tolerance test |
| Blood_pressure | Diastolic blood pressure (mm Hg) |
| Skin_thickness | Triceps skinfold (mm) |
| Insulin_2h | 2 h serum insulin |
| BMI | Body mass index |
| Diabetes_pedigree | Family history score |
| Age | Age (years) |

Five columns use 0 for a missing value. Nobody alive has zero glucose or BMI, so I treat those zeros as missing. Zero pregnancies is a real value and stays.

| Feature | Zeros | Share |
|---|---|---|
| Insulin | 374 | 48.7% |
| Skin thickness | 227 | 29.6% |
| Blood pressure | 35 | 4.6% |
| BMI | 11 | 1.4% |
| Glucose | 5 | 0.7% |

376 rows (49.0%) have at least one missing value, mostly insulin. The exploration figures use observed values only.

![Missing values per feature](images/missing_values.png)

## How it works

`diabetes_pipeline.py` does the analysis and writes the numbers in this README to `results/metrics.json`, plus small CSV tables in `results/`. `deep_learning.py` adds the network results to the same file. `make_figures.py` draws the figures in `images/` from the same functions.

1. Stratified 80/20 split, seed 42: 614 training rows (214 with diabetes), 154 test rows (54 with diabetes).
2. Each model is one scikit-learn pipeline: KNN imputation (k=5, distance weighted), standard scaling, then the classifier. Imputer and scaler are fit on training rows only.
3. Class imbalance is handled with class weights (`balanced`, and `scale_pos_weight` for XGBoost).
4. 5-fold stratified cross-validation on the training part, then one refit and one score on the test set at a 0.5 threshold.
5. Permutation importance on the test set, 30 repeats, interval = mean plus or minus 1.96 SD. SHAP for XGBoost on the test rows.
6. Odds ratios from a statsmodels logit with an intercept, on the imputed and scaled training rows.

`analysis.ipynb` walks through the same steps with outputs saved. It imports the module rather than repeating its code.

## Results

Cross-validated ROC-AUC on the training part, mean (SD) over 5 folds:

| Model | CV ROC-AUC |
|---|---|
| Logistic regression | 0.844 (0.017) |
| Random forest | 0.836 (0.027) |
| XGBoost | 0.793 (0.034) |

Hold-out test set, 154 women:

| Model | ROC-AUC | PR-AUC | F1 | Recall | Precision | Brier |
|---|---|---|---|---|---|---|
| Logistic regression | 0.814 | 0.664 | 0.661 | 0.722 | 0.609 | 0.181 |
| Random forest | 0.817 | 0.687 | 0.661 | 0.778 | 0.575 | 0.174 |
| XGBoost | 0.813 | 0.670 | 0.595 | 0.611 | 0.579 | 0.187 |

- The three models are close on ROC-AUC. With 54 positive cases in the test set, a 0.004 gap is noise.
- The PR-AUC baseline is 0.35, the share of women with diabetes in the test set.
- Logistic regression finds 39 of the 54 women with diabetes and raises 25 false alarms among the 100 without. Random forest finds 42 and raises 31.
- XGBoost has the lowest CV score and the lowest F1. Plain logistic regression does as well as the tree models here.

![ROC and precision-recall curves](images/roc_pr_curves.png)

![Calibration curves](images/calibration_curves.png)

### Small neural networks

`deep_learning.py` trains three Keras networks on the same split and preprocessing, with 15% of the training part held back for early stopping (521 fit, 93 validation). Hold-out ROC-AUC: 0.794 for one hidden layer of 16, 0.825 for 12 and 8, 0.803 for 32, 16 and 8. That is one split and one seed, so the 0.825 does not show the networks beat logistic regression.

## What the first version got wrong

The 2025 notebooks are kept in `legacy/` with their original outputs. They read data from the old root paths, so they do not re-run in place. The main fixes:

- Zeros were left in as real values. Glucose, blood pressure, skin thickness, insulin and BMI now treat them as missing.
- The statsmodels logit had no intercept and gave a pseudo R-squared of 0.059. The current fit, with an intercept, zeros treated as missing and training rows only, gives 0.302.
- Scaling was fit on all 768 rows before the split, and a later version still imputed on all rows. Both now sit inside the pipeline and see training rows only.

## What I would change

- 768 rows and a 154-row test set make every interval wide. Repeated cross-validation for the importances would say more than one split.
- One population: Pima women aged 21 and over, a group with a high diabetes rate. The odds ratios may not carry over to other groups.
- The data is cross-sectional, so none of this is causal.
- Half the insulin values are imputed. KNN imputation runs before scaling, so glucose and insulin, with the largest raw ranges, dominate the neighbor distance.
- No HbA1c or fasting glucose, which a clinic would use first.

## Run it

Tested on Python 3.12 with the pinned versions in `requirements.txt`.

```bash
git clone https://github.com/marek-ryan/Diabetes-Biomarkers-Machine-Learning-Modeling.git
cd Diabetes-Biomarkers-Machine-Learning-Modeling
uv venv .venv --python 3.12
uv pip install -r requirements.txt
.venv/bin/python diabetes_pipeline.py    # results/metrics.json and CSVs, about 20 s
.venv/bin/python make_figures.py         # the 10 figures in images/
```

The networks need TensorFlow:

```bash
uv pip install -r requirements-dl.txt
.venv/bin/python deep_learning.py        # adds "deep_learning" to results/metrics.json
```

To re-run the notebook, install nbconvert and execute it in place:

```bash
uv pip install nbconvert
.venv/bin/jupyter nbconvert --to notebook --execute --inplace analysis.ipynb
```

## Stack

Python, pandas, NumPy, scikit-learn, XGBoost, statsmodels, SHAP, TensorFlow/Keras, matplotlib.

## Files

```
diabetes_pipeline.py      loading, cleaning, split, models, evaluation; writes results/
make_figures.py           rebuilds every figure in images/
deep_learning.py          Keras networks on the same split
analysis.ipynb            step-by-step walkthrough with outputs
data/                     pima-indians-diabetes.csv
results/                  metrics.json and CSV tables (metrics, importances, SHAP, odds ratios)
images/                   README figures
legacy/                   2025 notebooks, their data copy and saved Keras model
requirements.txt          pinned environment
requirements-dl.txt       same plus TensorFlow
LICENSE                   MIT
```
