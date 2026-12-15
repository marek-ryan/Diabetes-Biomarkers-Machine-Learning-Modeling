#!/usr/bin/env python3
"""
Pima diabetes analysis: loading, cleaning, split, model pipelines, evaluation.

Every reported number comes from one design: a stratified 80/20 hold-out
split plus 5-fold stratified cross-validation on the training part. KNN
imputation and scaling sit inside each model pipeline, so they are fit on
training rows only.

Output:
    results/metrics.json and small CSV tables in results/

Usage:
    python diabetes_pipeline.py
"""

import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import sklearn
import statsmodels
import statsmodels.api as sm
import xgboost
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# ============================================================================
# CONFIGURATION
# ============================================================================

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "pima-indians-diabetes.csv"
RESULTS_DIR = ROOT / "results"
METRICS_PATH = RESULTS_DIR / "metrics.json"

SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
PERM_REPEATS = 30
THRESHOLD = 0.5

FEATURE_COLS = [
    "Pregnancies",
    "Plasma_glucose_2h",
    "Blood_pressure",
    "Skin_thickness",
    "Insulin_2h",
    "BMI",
    "Diabetes_pedigree",
    "Age",
]
TARGET_COL = "Outcome"

# A zero in these columns is not a real measurement
ZERO_AS_MISSING_COLS = [
    "Plasma_glucose_2h",
    "Blood_pressure",
    "Skin_thickness",
    "Insulin_2h",
    "BMI",
]

BMI_BINS = [0, 18.5, 25, 30, np.inf]
BMI_LABELS = ["Underweight", "Normal", "Overweight", "Obese"]
AGE_BINS = [0, 25, 35, 50, np.inf]
AGE_LABELS = ["21-24", "25-34", "35-49", "50+"]


# ============================================================================
# DATA
# ============================================================================

def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read the raw CSV, skipping the commented header lines."""
    return pd.read_csv(
        path,
        comment="#",
        header=None,
        names=FEATURE_COLS + [TARGET_COL],
    )


def count_zeros(df: pd.DataFrame) -> pd.DataFrame:
    """Zero count and share per feature, flagged where zero means missing."""
    return pd.DataFrame({
        "feature": FEATURE_COLS,
        "n_zero": [int((df[col] == 0).sum()) for col in FEATURE_COLS],
        "pct_zero": [
            round(100 * (df[col] == 0).mean(), 2) for col in FEATURE_COLS
        ],
        "zero_means_missing": [
            col in ZERO_AS_MISSING_COLS for col in FEATURE_COLS
        ],
    })


def mark_missing(
    df: pd.DataFrame,
    cols: list[str] = ZERO_AS_MISSING_COLS,
) -> pd.DataFrame:
    """Return a copy with impossible zeros replaced by NaN."""
    return df.assign(**{col: df[col].replace(0, np.nan) for col in cols})


def add_clinical_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Add BMI category and age group columns."""
    return df.assign(
        BMI_category=pd.cut(
            df["BMI"], BMI_BINS, labels=BMI_LABELS, right=False,
        ),
        Age_group=pd.cut(
            df["Age"], AGE_BINS, labels=AGE_LABELS, right=False,
        ),
    )


def rate_by_group(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Diabetes rate and row count per group; rows without a group drop."""
    return (
        df.groupby(group_col, observed=False)[TARGET_COL]
        .agg(n="size", n_diabetes="sum", rate="mean")
        .reset_index()
    )


def split_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified 80/20 hold-out split."""
    return train_test_split(
        df[FEATURE_COLS],
        df[TARGET_COL],
        test_size=TEST_SIZE,
        stratify=df[TARGET_COL],
        random_state=SEED,
    )


# ============================================================================
# MODELS
# ============================================================================

def make_preprocessor() -> Pipeline:
    """Distance-weighted KNN imputation (k=5) followed by scaling."""
    return Pipeline([
        ("impute", KNNImputer(n_neighbors=5, weights="distance")),
        ("scale", StandardScaler()),
    ])


def build_models(y_train: pd.Series) -> dict[str, Pipeline]:
    """Unfitted pipelines for the three classifiers."""
    neg_pos_ratio = (y_train == 0).sum() / (y_train == 1).sum()
    estimators = {
        "Logistic regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=SEED,
        ),
        "Random forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            class_weight="balanced",
            random_state=SEED,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.1,
            scale_pos_weight=neg_pos_ratio,
            eval_metric="logloss",
            random_state=SEED,
        ),
    }
    return {
        name: Pipeline(make_preprocessor().steps + [("model", est)])
        for name, est in estimators.items()
    }


def cross_validate_auc(
    models: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> dict[str, np.ndarray]:
    """Per-fold ROC-AUC from stratified CV on the training part."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    return {
        name: cross_val_score(
            model, X_train, y_train, cv=cv, scoring="roc_auc",
        )
        for name, model in models.items()
    }


def evaluate(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    """Hold-out metrics at the 0.5 threshold plus predicted probabilities."""
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    return {
        "roc_auc": roc_auc_score(y_test, y_prob),
        "pr_auc": average_precision_score(y_test, y_prob),
        "f1": f1_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "accuracy": accuracy_score(y_test, y_pred),
        "brier": brier_score_loss(y_test, y_prob),
        "confusion": {
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        },
        "y_prob": y_prob,
    }


# ============================================================================
# INTERPRETATION
# ============================================================================

def compute_permutation_importance(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    """Drop in hold-out F1 when each raw feature is shuffled, 30 repeats."""
    perm = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="f1",
        n_repeats=PERM_REPEATS,
        random_state=SEED,
    )
    return (
        pd.DataFrame({
            "feature": FEATURE_COLS,
            "mean": perm.importances_mean,
            "sd": perm.importances_std,
        })
        .assign(
            low=lambda x: x["mean"] - 1.96 * x["sd"],
            high=lambda x: x["mean"] + 1.96 * x["sd"],
        )
        .sort_values("mean", ascending=False, ignore_index=True)
        .assign(rank=lambda x: np.arange(1, len(x) + 1))
    )


def compute_shap(
    model: Pipeline,
    X_test: pd.DataFrame,
) -> tuple[np.ndarray, pd.DataFrame]:
    """TreeSHAP values (log-odds) for the test rows after preprocessing."""
    X_test_t = pd.DataFrame(
        model[:-1].transform(X_test),
        columns=FEATURE_COLS,
        index=X_test.index,
    )
    shap_values = shap.TreeExplainer(model[-1]).shap_values(X_test_t)
    return shap_values, X_test_t


def summarize_shap(shap_values: np.ndarray) -> pd.DataFrame:
    """Mean absolute SHAP per feature, ranked."""
    return (
        pd.DataFrame({
            "feature": FEATURE_COLS,
            "mean_abs_shap": np.abs(shap_values).mean(axis=0),
        })
        .sort_values("mean_abs_shap", ascending=False, ignore_index=True)
        .assign(rank=lambda x: np.arange(1, len(x) + 1))
    )


def fit_odds_ratios(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> tuple[pd.DataFrame, float]:
    """Unpenalized logit on the training split; odds ratios per 1 SD."""
    X_train_t = pd.DataFrame(
        make_preprocessor().fit_transform(X_train),
        columns=FEATURE_COLS,
        index=X_train.index,
    )
    fit = sm.Logit(y_train, sm.add_constant(X_train_t)).fit(disp=0)
    ci = fit.conf_int().loc[FEATURE_COLS]
    odds = (
        pd.DataFrame({
            "feature": FEATURE_COLS,
            "coef": fit.params[FEATURE_COLS].to_numpy(),
            "odds_ratio": np.exp(fit.params[FEATURE_COLS]).to_numpy(),
            "ci_low": np.exp(ci[0]).to_numpy(),
            "ci_high": np.exp(ci[1]).to_numpy(),
            "p_value": fit.pvalues[FEATURE_COLS].to_numpy(),
        })
        .sort_values("odds_ratio", ascending=False, ignore_index=True)
    )
    return odds, float(fit.prsquared)


# ============================================================================
# RUN AND SAVE
# ============================================================================

def run_analysis(path: Path = DATA_PATH) -> dict:
    """Fit and evaluate everything; return data, models and results."""
    df_raw = load_data(path)
    df = mark_missing(df_raw)
    X_train, X_test, y_train, y_test = split_data(df)

    models = build_models(y_train)
    cv_scores = cross_validate_auc(models, X_train, y_train)
    for model in models.values():
        model.fit(X_train, y_train)

    holdout = {
        name: evaluate(model, X_test, y_test)
        for name, model in models.items()
    }
    perm = {
        name: compute_permutation_importance(model, X_test, y_test)
        for name, model in models.items()
    }
    shap_values, X_test_shap = compute_shap(models["XGBoost"], X_test)
    odds, pseudo_r2 = fit_odds_ratios(X_train, y_train)

    return {
        "df_raw": df_raw,
        "df": df,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "models": models,
        "cv_scores": cv_scores,
        "holdout": holdout,
        "permutation": perm,
        "shap_values": shap_values,
        "X_test_shap": X_test_shap,
        "shap_summary": summarize_shap(shap_values),
        "odds_ratios": odds,
        "pseudo_r2": pseudo_r2,
    }


def _records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records", double_precision=6))


def _round(value: float) -> float:
    return round(float(value), 6)


def build_metrics(res: dict) -> dict:
    """Collect every reportable number into a JSON-ready dict."""
    df_raw, df = res["df_raw"], res["df"]
    y, y_train, y_test = df[TARGET_COL], res["y_train"], res["y_test"]
    groups = add_clinical_groups(df)

    return {
        "data": {
            "source_file": "data/pima-indians-diabetes.csv",
            "n_rows": len(df_raw),
            "n_features": len(FEATURE_COLS),
            "class_counts": {
                "no_diabetes": int((y == 0).sum()),
                "diabetes": int((y == 1).sum()),
            },
            "prevalence": _round(y.mean()),
            "zeros": _records(count_zeros(df_raw)),
            "n_missing_after_marking": {
                col: int(df[col].isna().sum()) for col in ZERO_AS_MISSING_COLS
            },
            "n_rows_with_any_missing": int(
                df[FEATURE_COLS].isna().any(axis=1).sum()
            ),
            "rate_by_bmi_category": _records(
                rate_by_group(groups, "BMI_category")
            ),
            "rate_by_age_group": _records(rate_by_group(groups, "Age_group")),
            "correlation_with_outcome": {
                col: _round(df[col].corr(y)) for col in FEATURE_COLS
            },
            "note": (
                "Descriptive numbers use observed values only; "
                "zeros in glucose, blood pressure, skin thickness, insulin "
                "and BMI are treated as missing."
            ),
        },
        "split": {
            "design": "stratified hold-out",
            "test_size": TEST_SIZE,
            "seed": SEED,
            "n_train": len(y_train),
            "n_test": len(y_test),
            "n_train_diabetes": int(y_train.sum()),
            "n_test_diabetes": int(y_test.sum()),
            "test_prevalence": _round(y_test.mean()),
        },
        "preprocessing": (
            "KNNImputer(k=5, distance weights) then StandardScaler, "
            "both inside each model pipeline and fit on training rows only"
        ),
        "cross_validation": {
            "scoring": "roc_auc",
            "folds": CV_FOLDS,
            "on": "training part only",
            "sd": "sample sd (ddof=1) across folds",
            "models": {
                name: {
                    "mean": _round(scores.mean()),
                    "sd": _round(scores.std(ddof=1)),
                    "folds": [_round(s) for s in scores],
                }
                for name, scores in res["cv_scores"].items()
            },
        },
        "holdout": {
            "threshold": THRESHOLD,
            "models": {
                name: {
                    k: (v if k == "confusion" else _round(v))
                    for k, v in m.items()
                    if k != "y_prob"
                }
                for name, m in res["holdout"].items()
            },
        },
        "permutation_importance": {
            "scoring": "f1 on hold-out set",
            "n_repeats": PERM_REPEATS,
            "interval": "mean +/- 1.96 sd across repeats",
            "models": {
                name: _records(table)
                for name, table in res["permutation"].items()
            },
        },
        "shap_xgboost": {
            "unit": "mean |SHAP| in log-odds, hold-out rows",
            "features": _records(res["shap_summary"]),
        },
        "logistic_odds_ratios": {
            "fit": "statsmodels Logit with intercept, training split",
            "scale": "per 1 SD of the imputed training data",
            "n": len(y_train),
            "mcfadden_pseudo_r2": _round(res["pseudo_r2"]),
            "features": _records(res["odds_ratios"]),
        },
        "versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "shap": shap.__version__,
            "statsmodels": statsmodels.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }


def save_metrics(update: dict, path: Path = METRICS_PATH) -> None:
    """Merge top-level keys into metrics.json, keeping keys not in update."""
    path.parent.mkdir(parents=True, exist_ok=True)
    current = json.loads(path.read_text()) if path.exists() else {}
    current.update(update)
    path.write_text(json.dumps(current, indent=2) + "\n")


def save_tables(res: dict, out_dir: Path = RESULTS_DIR) -> None:
    """Write the main tables as CSV for quick reading."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {
            "model": name,
            "cv_roc_auc_mean": res["cv_scores"][name].mean(),
            "cv_roc_auc_sd": res["cv_scores"][name].std(ddof=1),
            **{k: v for k, v in m.items() if k not in ("y_prob", "confusion")},
        }
        for name, m in res["holdout"].items()
    ]).round(4).to_csv(out_dir / "model_metrics.csv", index=False)
    pd.concat(
        [t.assign(model=name) for name, t in res["permutation"].items()],
        ignore_index=True,
    ).round(4).to_csv(out_dir / "permutation_importance.csv", index=False)
    res["shap_summary"].round(4).to_csv(
        out_dir / "shap_importance.csv", index=False,
    )
    res["odds_ratios"].round(4).to_csv(
        out_dir / "odds_ratios.csv", index=False,
    )


def main() -> None:
    res = run_analysis()
    save_metrics(build_metrics(res))
    save_tables(res)
    for name, m in res["holdout"].items():
        cv = res["cv_scores"][name]
        print(
            f"{name:<20} CV ROC-AUC {cv.mean():.3f} (sd {cv.std(ddof=1):.3f})"
            f"  hold-out ROC-AUC {m['roc_auc']:.3f}  F1 {m['f1']:.3f}"
        )
    print(f"Saved {METRICS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
