# Pima diabetes predictors

Which routine measurements predict type 2 diabetes in the Pima Indians Diabetes data (768 women, 268 with diabetes)? Logistic regression, random forest and XGBoost all score 0.81 to 0.82 ROC-AUC on a held-out test set of 154 women. Plasma glucose ranks first by permutation importance, SHAP and odds ratio; the features after it change from model to model.

![Permutation importance per model](images/permutation_importance.png)

## In short

- Each 1 SD (standard deviation) rise in glucose multiplies the odds of diabetes by 3.35 (95% CI 2.49 to 4.51), the largest odds ratio of any feature.
- Diabetes rate climbs with BMI: 6.9% in the normal range (7 of 102), 22.3% overweight, 46.4% obese (219 of 472).
- Plain logistic regression does as well as random forest and XGBoost here.

## Findings

- Permutation importance shuffles one feature and measures how much test set F1 drops. Shuffling glucose drops it by 0.163 for logistic regression, 0.108 for random forest and 0.065 for XGBoost. Over 30 shuffles, the interval of that drop (mean plus or minus 1.96 SD) stays above zero for logistic regression and random forest. For XGBoost it includes zero.
- After glucose the order depends on the model: pregnancies and pedigree (a family history score) for logistic regression, age and BMI for random forest, BMI and age for XGBoost. Three of those six second and third places (BMI for random forest, BMI and age for XGBoost) have an interval that crosses zero, so ranks 2 and 3 are not stable on 154 test rows.
- SHAP on XGBoost also puts glucose first (mean absolute SHAP 1.40, in log-odds), then BMI (0.85) and insulin (0.52). Pedigree and age tie at 0.48.
- In the logistic model, glucose, BMI, pregnancies and pedigree are linked to higher odds of diabetes (95% CI above 1). Age, skin thickness, blood pressure and insulin show no clear effect once the others are in the model (CI includes 1).
- Diabetes rate also rises with age, from 14.2% (ages 21 to 24) to 51.8% (35 to 49), then 48.3% at 50 and over.

Odds ratios per 1 SD from logistic regression on the 614 training rows:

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

![Diabetes rate by BMI category and age group](images/diabetes_rate_bmi_age.png)

## Data

`data/pima-indians-diabetes.csv`: 768 women of Pima heritage aged 21 to 81, 8 measurements and a diabetes outcome (500 without diabetes, 268 with, 34.9%). The data comes from the National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK); the same 768 rows are on [Kaggle](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database).

The measurements are number of pregnancies, plasma glucose 2 h into an oral glucose tolerance test, diastolic blood pressure, triceps skinfold, 2 h serum insulin, BMI, a family history score (pedigree) and age.

Five columns use 0 for a missing value. Nobody alive has zero glucose or BMI, so I treat those zeros as missing. Zero pregnancies is real and stays.

| Feature | Zeros | Share |
|---|---|---|
| Insulin | 374 | 48.7% |
| Skin thickness | 227 | 29.6% |
| Blood pressure | 35 | 4.6% |
| BMI | 11 | 1.4% |
| Glucose | 5 | 0.7% |

376 rows (49.0%) have at least one missing value, mostly insulin. Figures of the raw data, such as diabetes rate by BMI and age, leave missing values out.

![Missing values per feature](images/missing_values.png)

## How it works

`diabetes_pipeline.py` and `deep_learning.py` write the numbers in this README to `results/metrics.json`.

1. Stratified 80/20 split, seed 42: 614 training rows (214 with diabetes), 154 test rows (54 with diabetes).
2. One scikit-learn pipeline per model: KNN imputation (k=5, distance weighted), standard scaling, then the classifier. Imputer and scaler are fit on training rows only.
3. Class weights for the imbalance (`balanced`, and `scale_pos_weight` for XGBoost).
4. 5-fold stratified cross-validation on the training rows, then each model is refit on all of them and scored once on the test set at a 0.5 threshold.
5. Permutation importance on the test set, 30 repeats, interval = mean plus or minus 1.96 SD. SHAP for XGBoost on the test rows.
6. Odds ratios from a statsmodels logit with an intercept, on the imputed and scaled training rows.

`analysis.ipynb` walks through the same steps with outputs saved.

## Results

Cross-validated ROC-AUC on the training rows, mean (SD) over 5 folds:

| Model | CV ROC-AUC |
|---|---|
| Logistic regression | 0.844 (0.017) |
| Random forest | 0.836 (0.027) |
| XGBoost | 0.793 (0.034) |

Test set, 154 women:

| Model | ROC-AUC | PR-AUC | F1 | Recall | Precision | Brier |
|---|---|---|---|---|---|---|
| Logistic regression | 0.814 | 0.664 | 0.661 | 0.722 | 0.609 | 0.181 |
| Random forest | 0.817 | 0.687 | 0.661 | 0.778 | 0.575 | 0.174 |
| XGBoost | 0.813 | 0.670 | 0.595 | 0.611 | 0.579 | 0.187 |

- With 54 positive cases in the test set, the 0.004 ROC-AUC gap between the models is noise.
- The PR-AUC baseline is 0.35, the share of women with diabetes in the test set.
- Logistic regression finds 39 of the 54 women with diabetes and raises 25 false alarms among the 100 without. Random forest finds 42 and raises 31.

![ROC and precision-recall curves](images/roc_pr_curves.png)

![Calibration curves](images/calibration_curves.png)

### Small neural networks

`deep_learning.py` trains three Keras networks on the same split and preprocessing. Test set ROC-AUC is 0.794 with one hidden layer (16 units), 0.825 with two (12 and 8) and 0.803 with three (32, 16 and 8). On one split and one seed, the 0.825 does not show the networks beat logistic regression (0.814).

## What the first version got wrong

The first version of this analysis, the 2025 notebooks, is in `legacy/` with its original outputs.

- Zeros in glucose, blood pressure, skin thickness, insulin and BMI were left in as real values.
- The statsmodels logit had no intercept and gave a McFadden pseudo R-squared of 0.059. With an intercept, zeros treated as missing and training rows only, it gives 0.302.
- Scaling was fit on all 768 rows before the split. A later version of the scripts still fit the imputer on all rows. The current pipeline fits both on training rows only.

## Limits

- 768 rows and a 154-row test set make every interval wide. Repeated cross-validation would say more about the importances than one split.
- The data covers only Pima women aged 21 and over, a group with a high diabetes rate. The odds ratios may not carry over to other groups.
- The data is cross-sectional, so none of this is causal.
- Half the insulin values are imputed. The KNN imputer runs on unscaled values, so it picks neighbors mostly by glucose and insulin, the two features with the largest raw ranges.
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

To re-run the notebook in place:

```bash
uv pip install nbconvert
.venv/bin/jupyter nbconvert --to notebook --execute --inplace analysis.ipynb
```

## Stack

Python, pandas, NumPy, scikit-learn, XGBoost, statsmodels, SHAP, TensorFlow/Keras, matplotlib.

## License

MIT, see `LICENSE`.
