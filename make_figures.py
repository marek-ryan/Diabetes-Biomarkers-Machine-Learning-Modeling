#!/usr/bin/env python3
"""
Regenerate the ten README figures from the analysis pipeline.

Output:
    images/*.png

Usage:
    python make_figures.py
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import gaussian_kde
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

import diabetes_pipeline as dp

IMAGES_DIR = dp.ROOT / "images"

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
GREEN = "#1baf7a"

OUTCOME_COLORS = {0: BLUE, 1: ORANGE}
OUTCOME_LABELS = {0: "No diabetes", 1: "Diabetes"}
MODEL_COLORS = {
    "Logistic regression": BLUE,
    "Random forest": ORANGE,
    "XGBoost": GREEN,
}
FEATURE_LABELS = {
    "Pregnancies": "Pregnancies",
    "Plasma_glucose_2h": "Glucose",
    "Blood_pressure": "Blood pressure",
    "Skin_thickness": "Skin thickness",
    "Insulin_2h": "Insulin",
    "BMI": "BMI",
    "Diabetes_pedigree": "Diabetes pedigree",
    "Age": "Age",
}
FEATURE_UNITS = {
    "Pregnancies": "Pregnancies (count)",
    "Plasma_glucose_2h": "Glucose, 2 h (mg/dL)",
    "Blood_pressure": "Diastolic blood pressure (mm Hg)",
    "Skin_thickness": "Triceps skinfold (mm)",
    "Insulin_2h": "Insulin, 2 h (µU/mL)",
    "BMI": "BMI (kg/m²)",
    "Diabetes_pedigree": "Diabetes pedigree function",
    "Age": "Age (years)",
}
AGE_TICKS = {"21-24": "21 to 24", "25-34": "25 to 34", "35-49": "35 to 49"}

plt.rcParams.update({
    "font.family": "Noto Sans",
    "font.size": 10,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2,
    "axes.titlecolor": INK,
    "axes.titlesize": 10.5,
    "axes.titleweight": "semibold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK_2,
    "ytick.labelcolor": INK_2,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "legend.labelcolor": INK_2,
    "savefig.dpi": 200,
    "savefig.facecolor": SURFACE,
})


def header(fig, title, subtitle):
    """Bold title and gray subtitle, left-aligned at the top of the figure."""
    height = fig.get_figheight()
    fig.text(0.012, 1 - 0.14 / height, title, fontsize=14,
             fontweight="semibold", color=INK, va="top")
    fig.text(0.012, 1 - 0.48 / height, subtitle, fontsize=10,
             color=INK_2, va="top")


def clean_y_axis(ax):
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def model_legend(fig, **kw):
    handles = [Line2D([], [], color=c, linewidth=2.5, label=name)
               for name, c in MODEL_COLORS.items()]
    fig.legend(handles=handles, ncol=3, handlelength=1.6, **kw)


# ============================================================================
# EXPLORATORY
# ============================================================================

def plot_feature_distributions(df) -> plt.Figure:
    """Density of each feature by outcome, observed values only."""
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.6))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.8, bottom=0.1,
                        wspace=0.12, hspace=0.55)
    for ax, col in zip(axes.flat, dp.FEATURE_COLS):
        values = df[col].dropna()
        grid = np.linspace(values.min(), values.max(), 300)
        for outcome, color in OUTCOME_COLORS.items():
            subset = values[df.loc[values.index, dp.TARGET_COL] == outcome]
            density = gaussian_kde(subset)(grid)
            ax.plot(grid, density, color=color, linewidth=1.8)
            ax.fill_between(grid, density, color=color, alpha=0.1,
                            linewidth=0)
        ax.set_xlim(grid[0], grid[-1])
        ax.set_ylim(bottom=0)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="x", labelsize=8.5)
        ax.set_title(FEATURE_LABELS[col], fontsize=10.5)
        ax.set_xlabel(FEATURE_UNITS[col], fontsize=8.5, color=MUTED)
    counts = df[dp.TARGET_COL].value_counts()
    handles = [Patch(color=OUTCOME_COLORS[k],
                     label=f"{OUTCOME_LABELS[k]} ({counts[k]})")
               for k in (1, 0)]
    fig.legend(handles=handles, loc="upper right", ncol=2,
               bbox_to_anchor=(0.985, 0.905), handlelength=1, handleheight=1)
    header(fig, "Glucose separates the two groups most clearly",
           f"Density of observed values by outcome, {len(df)} patients. "
           "Zeros that cannot be real are left out.")
    return fig


def plot_correlation_heatmap(df) -> plt.Figure:
    """Lower-triangle Pearson correlations, pairwise on observed values."""
    labels = {**FEATURE_LABELS, dp.TARGET_COL: "Diabetes"}
    corr = (df[dp.FEATURE_COLS + [dp.TARGET_COL]].corr()
            .rename(index=labels, columns=labels))
    rows, cols = corr.index[1:], corr.columns[:-1]
    grid = corr.loc[rows, cols].to_numpy()
    mask = np.triu(np.ones_like(grid, dtype=bool), k=1)
    limit = 0.7

    cmap = LinearSegmentedColormap.from_list("diverging",
                                             [ORANGE, SURFACE, BLUE])
    fig, ax = plt.subplots(figsize=(7.4, 7.2))
    fig.subplots_adjust(left=0.2, right=0.98, top=0.87, bottom=0.14)
    ax.set_anchor("W")
    ax.imshow(np.ma.masked_array(grid, mask), cmap=cmap,
              vmin=-limit, vmax=limit)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            if not mask[i, j]:
                label = f"{grid[i, j]:.2f}".replace("-0.00", "0.00")
                ax.text(j, i, label, ha="center",
                        va="center", fontsize=10, color=INK)
    ax.set_xticks(range(len(cols)), cols, rotation=40, ha="right",
                  rotation_mode="anchor")
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(length=0)
    for side in ["left", "bottom"]:
        ax.spines[side].set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=3)
    ax.tick_params(which="minor", length=0)
    ax.legend(handles=[Patch(color=ORANGE, label="Negative"),
                       Patch(color=BLUE, label="Positive")],
              loc="upper right", handlelength=1.2)
    header(fig, "Glucose has the strongest link with diabetes",
           f"Pearson r on observed values, {len(df)} patients. "
           f"Color scale -{limit} to {limit}.")
    return fig


def plot_diabetes_rate_bmi_age(df) -> plt.Figure:
    """Diabetes rate by BMI category and age group."""
    groups = dp.add_clinical_groups(df)
    overall = df[dp.TARGET_COL].mean()
    panels = [("BMI_category", "By BMI category"),
              ("Age_group", "By age group (years)")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.74, bottom=0.1,
                        wspace=0.12)
    for ax, (col, title) in zip(axes, panels):
        rates = dp.rate_by_group(groups, col)
        x = np.arange(len(rates))
        ax.bar(x, rates["rate"], width=0.62, color=ORANGE, zorder=2)
        for xi, row in zip(x, rates.itertuples()):
            ax.annotate(f"{row.rate:.0%}", (xi, row.rate), xytext=(0, 15),
                        textcoords="offset points", ha="center",
                        fontsize=10, fontweight="semibold", color=INK)
            ax.annotate(f"{row.n_diabetes} of {row.n}", (xi, row.rate),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=8.5, color=MUTED)
        ax.axhline(overall, color=INK_2, linewidth=1, linestyle=(0, (4, 3)),
                   zorder=3)
        ticks = [AGE_TICKS.get(str(v), str(v)) for v in rates[col]]
        ax.set_xticks(x, ticks)
        ax.tick_params(axis="x", length=0)
        ax.set_title(title, pad=8)
        ax.set_ylim(0, 0.66)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.yaxis.grid(True, zorder=0)
        ax.set_axisbelow(True)
    axes[0].annotate(f"all patients {overall:.0%}", (-0.45, overall),
                     xytext=(0, 4), textcoords="offset points",
                     fontsize=8.5, color=INK_2)
    axes[0].set_ylabel("Share with diabetes")
    clean_y_axis(axes[1])
    n_no_bmi = int(df["BMI"].isna().sum())
    header(fig, "Diabetes is most common in obese patients and from age 35",
           f"Share with diabetes per group, {len(df)} patients. "
           f"{n_no_bmi} patients without a BMI are left out of the left panel.")
    return fig


def plot_missing_values(df_raw) -> plt.Figure:
    """Share of impossible zeros per feature."""
    zeros = (
        dp.count_zeros(df_raw)
        .query("zero_means_missing")
        .sort_values("pct_zero")
    )
    n_any = int(dp.mark_missing(df_raw)[dp.FEATURE_COLS]
                .isna().any(axis=1).sum())
    fig, ax = plt.subplots(figsize=(9, 3.8))
    fig.subplots_adjust(left=0.16, right=0.97, top=0.76, bottom=0.18)
    y = np.arange(len(zeros))
    ax.barh(y, zeros["pct_zero"], height=0.6, color=ORANGE, zorder=2)
    for yi, row in zip(y, zeros.itertuples()):
        ax.annotate(f"{row.pct_zero:.1f}%", (row.pct_zero, yi),
                    xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=10, fontweight="semibold", color=INK)
        ax.annotate(f"{row.n_zero} of {len(df_raw)}", (row.pct_zero, yi),
                    xytext=(48, 0), textcoords="offset points", va="center",
                    fontsize=9, color=MUTED)
    ax.set_yticks(y, [FEATURE_LABELS[f] for f in zeros["feature"]])
    clean_y_axis(ax)
    ax.set_xlim(0, 62)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_xlabel("Patients with a zero recorded")
    ax.xaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    header(fig, "Insulin is missing for almost half the patients",
           f"Zeros that cannot be real measurements, treated as missing. "
           f"{n_any} of {len(df_raw)} patients have at least one gap.")
    return fig


# ============================================================================
# MODEL PERFORMANCE
# ============================================================================

def holdout_note(y_test) -> str:
    return (f"{len(y_test)} held-out patients, {int(y_test.sum())} "
            "with diabetes")


def plot_roc_pr_curves(holdout, y_test) -> plt.Figure:
    """Hold-out ROC and precision-recall curves."""
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(10, 5.2))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.76, bottom=0.11,
                        wspace=0.22)
    baseline = y_test.mean()
    for name, m in holdout.items():
        color = MODEL_COLORS[name]
        fpr, tpr, _ = roc_curve(y_test, m["y_prob"])
        ax_roc.plot(fpr, tpr, color=color, linewidth=1.8,
                    label=f"{m['roc_auc']:.3f}")
        precision, recall, _ = precision_recall_curve(y_test, m["y_prob"])
        ax_pr.plot(recall, precision, color=color, linewidth=1.8,
                   drawstyle="steps-post", label=f"{m['pr_auc']:.3f}")
    ax_roc.plot([0, 1], [0, 1], color=MUTED, linewidth=1,
                linestyle=(0, (4, 3)))
    ax_roc.annotate("chance", (0.62, 0.62), xytext=(4, -4),
                    textcoords="offset points", ha="left", va="top",
                    fontsize=8.5, color=MUTED, rotation=38)
    ax_pr.axhline(baseline, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax_pr.annotate(f"prevalence {baseline:.2f}", (1.0, baseline),
                   xytext=(0, -4), textcoords="offset points", ha="right",
                   va="top", fontsize=8.5, color=MUTED)
    ax_roc.set(xlabel="False positive rate", ylabel="True positive rate",
               title="ROC curve")
    ax_pr.set(xlabel="Recall", ylabel="Precision",
              title="Precision-recall curve")
    for ax, loc, metric in [(ax_roc, "lower right", "ROC-AUC"),
                            (ax_pr, "lower left", "PR-AUC")]:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(True)
        ax.set_axisbelow(True)
        ax.legend(loc=loc, title=metric, title_fontsize=9,
                  alignment="left", handlelength=1.4,
                  facecolor=SURFACE, framealpha=1, frameon=True,
                  edgecolor=SURFACE)
    model_legend(fig, loc="lower right", bbox_to_anchor=(0.98, 0.79))
    header(fig, "The three models trace near-identical curves",
           f"{holdout_note(y_test)}. Dashed lines show chance and "
           "the share with diabetes.")
    return fig


def plot_calibration_curves(holdout, y_test) -> plt.Figure:
    """Reliability curves on equal-size bins, with Brier scores."""
    n_bins = 5
    fig, ax = plt.subplots(figsize=(6.6, 6.6))
    fig.subplots_adjust(left=0.12, right=0.97, top=0.86, bottom=0.09)
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate("perfect calibration", (0.62, 0.62), xytext=(-8, 8),
                textcoords="offset points", ha="left", va="bottom",
                fontsize=8.5, color=MUTED, rotation=45,
                rotation_mode="anchor")
    for name, m in holdout.items():
        frac_pos, mean_pred = calibration_curve(
            y_test, m["y_prob"], n_bins=n_bins, strategy="quantile",
        )
        ax.plot(mean_pred, frac_pos, "o-", color=MODEL_COLORS[name],
                linewidth=1.8, markersize=5,
                label=f"{name}, Brier {m['brier']:.3f}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_anchor("W")
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Share with diabetes")
    ax.legend(loc="upper left", handlelength=1.6)
    header(fig, "All three models overstate risk in the top bin",
           f"{holdout_note(y_test)}, {n_bins} bins of about "
           f"{round(len(y_test) / n_bins)} patients. Lower Brier is better.")
    return fig


def plot_model_comparison(holdout, y_test) -> plt.Figure:
    """Hold-out ROC-AUC, PR-AUC and F1, one panel per metric."""
    metrics = {"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "f1": "F1"}
    names = list(holdout)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
    fig.subplots_adjust(left=0.15, right=0.97, top=0.71, bottom=0.12,
                        wspace=0.1)
    y = np.arange(len(names))
    for ax, (key, label) in zip(axes, metrics.items()):
        values = [holdout[n][key] for n in names]
        ax.barh(y, values, height=0.6,
                color=[MODEL_COLORS[n] for n in names], zorder=2)
        for yi, v in zip(y, values):
            ax.annotate(f"{v:.3f}", (v, yi), xytext=(5, 0),
                        textcoords="offset points", va="center",
                        fontsize=10, fontweight="semibold", color=INK)
        ax.set_xlim(0, 1.15)
        ax.set_xticks([0, 0.5, 1])
        ax.set_title(label, pad=6)
        ax.xaxis.grid(True, zorder=0)
        ax.set_axisbelow(True)
        clean_y_axis(ax)
    axes[0].set_yticks(y, names)
    axes[0].invert_yaxis()
    header(fig, "All three models reach 0.81 to 0.82 ROC-AUC; "
           "XGBoost has the lowest F1",
           f"{holdout_note(y_test)}. F1 at a 0.5 threshold.")
    return fig


# ============================================================================
# INTERPRETATION
# ============================================================================

def plot_permutation_importance(permutation) -> plt.Figure:
    """Permutation importance per model, mean with a 1.96 sd interval."""
    order = (pd.concat(permutation.values())
             .groupby("feature")["mean"].mean()
             .sort_values(ascending=False).index)
    lows = min((t["mean"] - 1.96 * t["sd"]).min() for t in permutation.values())
    highs = max((t["mean"] + 1.96 * t["sd"]).max()
                for t in permutation.values())
    fig, axes = plt.subplots(1, len(permutation), figsize=(10, 4.8),
                             sharey=True)
    fig.subplots_adjust(left=0.15, right=0.98, top=0.76, bottom=0.12,
                        wspace=0.1)
    y = np.arange(len(order))
    for ax, (name, table) in zip(axes, permutation.items()):
        table = table.set_index("feature").loc[order]
        color = MODEL_COLORS[name]
        half = 1.96 * table["sd"]
        ax.hlines(y, table["mean"] - half, table["mean"] + half,
                  color=color, alpha=0.35, linewidth=4, zorder=2)
        ax.scatter(table["mean"], y, s=34, color=color, edgecolors=SURFACE,
                   linewidths=1.2, zorder=3)
        ax.axvline(0, color=INK_2, linewidth=0.8, zorder=1)
        ax.set_xlim(lows - 0.02, highs + 0.02)
        ax.set_title(name, pad=6, color=color)
        ax.set_xlabel("Drop in F1")
        ax.xaxis.grid(True, zorder=0)
        ax.set_axisbelow(True)
        clean_y_axis(ax)
    axes[0].set_yticks(y, [FEATURE_LABELS[f] for f in order])
    axes[0].invert_yaxis()
    header(fig, "Glucose matters most for every model; the rest varies",
           "Drop in hold-out F1 when one feature is shuffled, 30 repeats. "
           "Dot is the mean, bar is ±1.96 sd. Rows in order of mean drop "
           "across the three models.")
    return fig


def plot_shap_beeswarm(shap_values, X_test_shap) -> plt.Figure:
    """SHAP beeswarm for XGBoost on hold-out rows."""
    cmap = LinearSegmentedColormap.from_list("feature", [BLUE, "#c9c6bd",
                                                         ORANGE])
    np.random.seed(dp.SEED)  # beeswarm jitter is random
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        shap.summary_plot(
            shap_values, X_test_shap.rename(columns=FEATURE_LABELS),
            show=False, plot_size=(10, 5.8), cmap=cmap,
            color_bar_label="Feature value (scaled)",
        )
    fig = plt.gcf()
    fig.subplots_adjust(left=0.17, right=0.9, top=0.84, bottom=0.11)
    ax = fig.axes[0]
    ax.set_xlabel("SHAP value (log-odds); right pushes toward diabetes",
                  fontsize=10, color=INK_2)
    ax.tick_params(axis="y", labelsize=10, labelcolor=INK_2)
    ax.tick_params(axis="x", labelsize=9, labelcolor=INK_2, colors=MUTED)
    ax.spines["bottom"].set_color(AXIS)
    for line in ax.get_lines():
        line.set_color(GRID)
    colorbar = fig.axes[-1]
    colorbar.tick_params(labelsize=9, labelcolor=INK_2)
    colorbar.yaxis.label.set_color(INK_2)
    colorbar.yaxis.label.set_size(9)
    header(fig, "High glucose pushes XGBoost toward a diabetes call",
           f"SHAP values for {len(X_test_shap)} held-out patients, "
           "one dot per patient. Rows sorted by mean |SHAP|.")
    return fig


def plot_shap_bar(shap_summary, n_patients) -> plt.Figure:
    """Mean absolute SHAP per feature for XGBoost."""
    table = shap_summary.sort_values("mean_abs_shap", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    fig.subplots_adjust(left=0.17, right=0.97, top=0.78, bottom=0.16)
    y = np.arange(len(table))
    ax.barh(y, table["mean_abs_shap"], height=0.62,
            color=[BLUE if i == 0 else "#8fb6e6" for i in y], zorder=2)
    for yi, v in zip(y, table["mean_abs_shap"]):
        ax.annotate(f"{v:.2f}", (v, yi), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=10,
                    fontweight="semibold", color=INK)
    ax.set_yticks(y, [FEATURE_LABELS[f] for f in table["feature"]])
    ax.invert_yaxis()
    clean_y_axis(ax)
    ax.set_xlim(0, table["mean_abs_shap"].max() * 1.12)
    ax.set_xlabel("Mean |SHAP value|, log-odds")
    ax.xaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    header(fig, "Glucose carries the most weight in XGBoost",
           f"Mean absolute SHAP value over {n_patients} held-out patients. "
           "Pedigree and age tie at 0.48.")
    return fig


# ============================================================================
# MAIN
# ============================================================================

def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(IMAGES_DIR / name)
    plt.close(fig)
    print(f"Saved images/{name}")


def main() -> None:
    plt.switch_backend("Agg")
    IMAGES_DIR.mkdir(exist_ok=True)
    res = dp.run_analysis()
    df, y_test, holdout = res["df"], res["y_test"], res["holdout"]

    save(plot_feature_distributions(df), "feature_distributions.png")
    save(plot_correlation_heatmap(df), "correlation_heatmap.png")
    save(plot_diabetes_rate_bmi_age(df), "diabetes_rate_bmi_age.png")
    save(plot_missing_values(res["df_raw"]), "missing_values.png")
    save(plot_roc_pr_curves(holdout, y_test), "roc_pr_curves.png")
    save(plot_calibration_curves(holdout, y_test), "calibration_curves.png")
    save(plot_model_comparison(holdout, y_test), "model_comparison.png")
    save(plot_permutation_importance(res["permutation"]),
         "permutation_importance.png")
    save(plot_shap_beeswarm(res["shap_values"], res["X_test_shap"]),
         "shap_beeswarm.png")
    save(plot_shap_bar(res["shap_summary"], len(res["X_test_shap"])),
         "shap_bar.png")


if __name__ == "__main__":
    main()
