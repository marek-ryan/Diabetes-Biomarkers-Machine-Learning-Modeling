"""
Script to generate and save all analysis plots to the plots/ directory.
Run this once to produce PNG files for the README.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import KNNImputer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
    f1_score,
    classification_report,
    brier_score_loss,
)
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance

try:
    import xgboost as xgb

    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import shap

    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

# ── Setup ────────────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)
sns.set_style("whitegrid")
sns.set_context("notebook", font_scale=1.1)

PLOTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

DATA_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "pima-indians-diabetes.csv"
)

feature_cols = [
    "Pregnancies",
    "Plasma_glucose_2h",
    "Blood_pressure",
    "Skin_thickness",
    "Insulin_2h",
    "BMI",
    "Diabetes_pedigree",
    "Age",
]
col_names = feature_cols + ["Outcome"]

# ── 1. Load and prepare data ────────────────────────────────────────────
print("Loading data...")
df = pd.read_csv(DATA_PATH, comment="#", header=None, names=col_names)
print(f"Dataset shape: {df.shape}")
print(f"Class distribution:\n{df['Outcome'].value_counts()}\n")

# ── 2. Missing value analysis ───────────────────────────────────────────
zero_cols = [
    "Plasma_glucose_2h",
    "Blood_pressure",
    "Skin_thickness",
    "Insulin_2h",
    "BMI",
]
zero_counts = {col: (df[col] == 0).sum() for col in zero_cols}
zero_pcts = {col: (df[col] == 0).mean() * 100 for col in zero_cols}

print("Zero-coded missing values:")
for col in zero_cols:
    print(f"  {col}: {zero_counts[col]} ({zero_pcts[col]:.1f}%)")

# ── 3. KNN Imputation ───────────────────────────────────────────────────
print("\nApplying KNN imputation (k=5)...")
df_imputed = df.copy()
for col in zero_cols:
    df_imputed[col] = df_imputed[col].replace(0, np.nan)

imputer = KNNImputer(n_neighbors=5, weights="distance")
df_imputed[feature_cols] = imputer.fit_transform(df_imputed[feature_cols])
print("Imputation complete.\n")

# ── PLOT 1: Feature Distributions by Outcome ────────────────────────────
print("Generating: Feature Distributions by Outcome...")
fig, axes = plt.subplots(3, 3, figsize=(14, 12))
axes = axes.flatten()

for i, col in enumerate(feature_cols):
    for outcome in [0, 1]:
        subset = df_imputed[df_imputed["Outcome"] == outcome][col]
        label = "No Diabetes" if outcome == 0 else "Diabetes"
        sns.kdeplot(data=subset, ax=axes[i], label=label, fill=True, alpha=0.3)
    axes[i].set_title(col, fontsize=11)
    axes[i].legend(fontsize=8)

axes[-1].axis("off")
fig.suptitle(
    "Feature Distributions by Diabetes Outcome (After KNN Imputation)", fontsize=14
)
plt.tight_layout()
plt.savefig(
    os.path.join(PLOTS_DIR, "feature_distributions.png"), dpi=150, bbox_inches="tight"
)
plt.close()
print("  ✓ Saved: plots/feature_distributions.png")

# ── PLOT 2: Correlation Heatmap ──────────────────────────────────────────
print("Generating: Correlation Heatmap...")
fig, ax = plt.subplots(figsize=(10, 8))
corr_matrix = df_imputed.corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    mask=mask,
    square=True,
    ax=ax,
)
ax.set_title("Correlation Matrix (Lower Triangle)", fontsize=14)
plt.tight_layout()
plt.savefig(
    os.path.join(PLOTS_DIR, "correlation_heatmap.png"), dpi=150, bbox_inches="tight"
)
plt.close()
print("  ✓ Saved: plots/correlation_heatmap.png")

# ── PLOT 3: Diabetes Rate by BMI Category and Age Group ──────────────────
print("Generating: Diabetes Rate by BMI/Age...")


def get_bmi_category(bmi):
    if bmi < 18.5:
        return "Underweight"
    elif bmi < 25:
        return "Normal"
    elif bmi < 30:
        return "Overweight"
    else:
        return "Obese"


def get_age_group(age):
    if age < 25:
        return "21-24"
    elif age < 35:
        return "25-34"
    elif age < 50:
        return "35-49"
    else:
        return "50+"


df_eng = df_imputed.copy()
df_eng["BMI_Category"] = df_eng["BMI"].apply(get_bmi_category)
df_eng["Age_Group"] = df_eng["Age"].apply(get_age_group)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

bmi_order = ["Underweight", "Normal", "Overweight", "Obese"]
diabetes_by_bmi = df_eng.groupby("BMI_Category")["Outcome"].mean().reindex(bmi_order)
axes[0].bar(
    diabetes_by_bmi.index, diabetes_by_bmi.values, color=sns.color_palette("viridis", 4)
)
axes[0].set_title("Diabetes Rate by BMI Category", fontsize=13)
axes[0].set_ylabel("Diabetes Rate")
axes[0].set_ylim(0, 0.7)
for i, v in enumerate(diabetes_by_bmi.values):
    axes[0].text(i, v + 0.01, f"{v:.0%}", ha="center", fontsize=10)

age_order = ["21-24", "25-34", "35-49", "50+"]
diabetes_by_age = df_eng.groupby("Age_Group")["Outcome"].mean().reindex(age_order)
axes[1].bar(
    diabetes_by_age.index, diabetes_by_age.values, color=sns.color_palette("magma", 4)
)
axes[1].set_title("Diabetes Rate by Age Group", fontsize=13)
axes[1].set_ylabel("Diabetes Rate")
axes[1].set_ylim(0, 0.7)
for i, v in enumerate(diabetes_by_age.values):
    axes[1].text(i, v + 0.01, f"{v:.0%}", ha="center", fontsize=10)

plt.tight_layout()
plt.savefig(
    os.path.join(PLOTS_DIR, "diabetes_rate_bmi_age.png"), dpi=150, bbox_inches="tight"
)
plt.close()
print("  ✓ Saved: plots/diabetes_rate_bmi_age.png")

# ── 4. Prepare train / test data ────────────────────────────────────────
print("\nPreparing train/test splits...")
X = df_imputed[feature_cols].values
y = df_imputed["Outcome"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ── 5. Train models ─────────────────────────────────────────────────────
print("Training models...")

models = {}

# Logistic Regression
lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED)
lr.fit(X_train_scaled, y_train)
models["Logistic Regression"] = lr

# Random Forest
rf = RandomForestClassifier(
    n_estimators=200, class_weight="balanced", random_state=SEED, max_depth=6
)
rf.fit(X_train_scaled, y_train)
models["Random Forest"] = rf

# XGBoost
if HAS_XGB:
    n_pos = y_train.sum()
    n_neg = len(y_train) - n_pos
    xgb_model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        scale_pos_weight=n_neg / n_pos,
        random_state=SEED,
        eval_metric="logloss",
        use_label_encoder=False,
    )
    xgb_model.fit(X_train_scaled, y_train)
    models["XGBoost"] = xgb_model

# Collect results
results = {}
for name, model in models.items():
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    results[name] = {
        "y_pred": y_pred,
        "y_prob": y_prob,
        "f1": f1_score(y_test, y_pred),
        "roc_auc": auc(fpr, tpr),
        "pr_auc": average_precision_score(y_test, y_prob),
    }

print("  Models trained:", list(models.keys()))
for name, r in results.items():
    print(
        f"  {name}: F1={r['f1']:.3f}, ROC-AUC={r['roc_auc']:.3f}, PR-AUC={r['pr_auc']:.3f}"
    )

# ── PLOT 4: ROC Curves ──────────────────────────────────────────────────
print("\nGenerating: ROC Curves...")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
colors = ["#1f77b4", "#2ca02c", "#d62728"]

ax = axes[0]
for (name, r), color in zip(results.items(), colors):
    fpr, tpr, _ = roc_curve(y_test, r["y_prob"])
    ax.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC = {r['roc_auc']:.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves")
ax.legend(loc="lower right")
ax.grid(True, alpha=0.3)

ax = axes[1]
baseline = y_test.mean()
for (name, r), color in zip(results.items(), colors):
    precision, recall, _ = precision_recall_curve(y_test, r["y_prob"])
    ax.plot(
        recall, precision, color=color, lw=2, label=f"{name} (AP = {r['pr_auc']:.3f})"
    )
ax.axhline(
    y=baseline, color="k", linestyle="--", lw=1, label=f"Baseline ({baseline:.2f})"
)
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curves")
ax.legend(loc="upper right")
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "roc_pr_curves.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ Saved: plots/roc_pr_curves.png")

# ── PLOT 5: Calibration Curves ──────────────────────────────────────────
print("Generating: Calibration Curves...")
fig, ax = plt.subplots(figsize=(8, 8))

for (name, r), color in zip(results.items(), colors):
    brier = brier_score_loss(y_test, r["y_prob"])
    fraction_pos, mean_pred = calibration_curve(y_test, r["y_prob"], n_bins=10)
    ax.plot(
        mean_pred,
        fraction_pos,
        "s-",
        color=color,
        label=f"{name} (Brier = {brier:.3f})",
    )
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfectly Calibrated")
ax.set_xlabel("Mean Predicted Probability")
ax.set_ylabel("Fraction of Positives")
ax.set_title("Calibration Curves")
ax.legend(loc="upper left")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(
    os.path.join(PLOTS_DIR, "calibration_curves.png"), dpi=150, bbox_inches="tight"
)
plt.close()
print("  ✓ Saved: plots/calibration_curves.png")

# ── PLOT 6: Permutation Feature Importance ───────────────────────────────
print("Generating: Permutation Feature Importance (this may take a moment)...")
perm_results = {}
for name, model in models.items():
    perm = permutation_importance(
        model, X_test_scaled, y_test, n_repeats=30, random_state=SEED, scoring="f1"
    )
    perm_df = pd.DataFrame(
        {
            "Feature": feature_cols,
            "Importance": perm.importances_mean,
            "Std": perm.importances_std,
        }
    )
    perm_results[name] = perm_df

fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 5))
if len(models) == 1:
    axes = [axes]

for ax, (name, perm_df) in zip(axes, perm_results.items()):
    perm_df_sorted = perm_df.sort_values("Importance")
    ax.barh(
        perm_df_sorted["Feature"],
        perm_df_sorted["Importance"],
        xerr=1.96 * perm_df_sorted["Std"],
        capsize=3,
        alpha=0.8,
        color=sns.color_palette("viridis", len(feature_cols)),
    )
    ax.set_xlabel("Mean Decrease in F1-Score")
    ax.set_title(name)
    ax.axvline(x=0, color="k", linestyle="--", linewidth=0.5)

plt.suptitle("Permutation Feature Importance with 95% CI", fontsize=14)
plt.tight_layout()
plt.savefig(
    os.path.join(PLOTS_DIR, "permutation_importance.png"), dpi=150, bbox_inches="tight"
)
plt.close()
print("  ✓ Saved: plots/permutation_importance.png")

# ── PLOT 7: SHAP Summary ────────────────────────────────────────────────
if HAS_SHAP and HAS_XGB:
    print("Generating: SHAP Analysis...")
    model_for_shap = models["XGBoost"]
    explainer = shap.TreeExplainer(model_for_shap)
    shap_values = explainer.shap_values(X_test_scaled)

    # Beeswarm
    plt.figure(figsize=(10, 7))
    shap.summary_plot(
        shap_values, X_test_scaled, feature_names=feature_cols, show=False
    )
    plt.title("SHAP Feature Importance — XGBoost (Beeswarm)", fontsize=14)
    plt.tight_layout()
    plt.savefig(
        os.path.join(PLOTS_DIR, "shap_beeswarm.png"), dpi=150, bbox_inches="tight"
    )
    plt.close()
    print("  ✓ Saved: plots/shap_beeswarm.png")

    # Bar
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values,
        X_test_scaled,
        feature_names=feature_cols,
        plot_type="bar",
        show=False,
    )
    plt.title("Mean |SHAP| Feature Importance", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "shap_bar.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ Saved: plots/shap_bar.png")
else:
    print("  ⚠ Skipping SHAP plots (missing shap or xgboost)")

# ── PLOT 8: Missing Value Analysis ───────────────────────────────────────
print("Generating: Missing Value Analysis...")
fig, ax = plt.subplots(figsize=(10, 5))

cols_sorted = sorted(zero_cols, key=lambda c: zero_pcts[c], reverse=True)
bars = ax.barh(
    [c for c in cols_sorted],
    [zero_pcts[c] for c in cols_sorted],
    color=sns.color_palette("Reds_r", len(cols_sorted)),
)
for bar, col in zip(bars, cols_sorted):
    ax.text(
        bar.get_width() + 0.5,
        bar.get_y() + bar.get_height() / 2,
        f"{zero_counts[col]} ({zero_pcts[col]:.1f}%)",
        va="center",
        fontsize=10,
    )
ax.set_xlabel("Percentage of Zeros (%)")
ax.set_title("Biologically Impossible Zero Values by Feature", fontsize=13)
ax.set_xlim(0, 60)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "missing_values.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ Saved: plots/missing_values.png")

# ── PLOT 9: Model Performance Comparison ─────────────────────────────────
print("Generating: Model Performance Comparison...")
metrics_names = ["F1-Score", "ROC-AUC", "PR-AUC"]
fig, ax = plt.subplots(figsize=(10, 5))

x = np.arange(len(models))
width = 0.22

for i, metric_key in enumerate(["f1", "roc_auc", "pr_auc"]):
    vals = [results[m][metric_key] for m in results]
    bars = ax.bar(x + i * width, vals, width, label=metrics_names[i], alpha=0.85)
    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{bar.get_height():.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

ax.set_xticks(x + width)
ax.set_xticklabels(list(results.keys()))
ax.set_ylabel("Score")
ax.set_title("Model Performance Comparison (Test Set)", fontsize=13)
ax.legend()
ax.set_ylim(0, 1.0)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(
    os.path.join(PLOTS_DIR, "model_comparison.png"), dpi=150, bbox_inches="tight"
)
plt.close()
print("  ✓ Saved: plots/model_comparison.png")

# ── Done ─────────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"All plots saved to: {PLOTS_DIR}/")
print(f"{'='*60}")
for f in sorted(os.listdir(PLOTS_DIR)):
    print(f"  📊 {f}")
