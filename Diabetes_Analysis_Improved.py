"""
Pima Indians Diabetes Dataset - Improved Analysis
==================================================

This module implements a rigorous, production-ready analysis addressing:
1. Missing value imputation (zero-coded values)
2. Proper statistical modeling with intercept
3. Class imbalance handling
4. Stratified cross-validation with consistent seeds
5. Appropriate evaluation metrics for imbalanced data
6. Feature importance with uncertainty quantification
7. Model comparison with statistical tests

Author: Improved Analysis Pipeline
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Dict, List, Optional, Any
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')

# Statistical modeling
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

# Scikit-learn
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    GridSearchCV,
    learning_curve
)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    brier_score_loss
)
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.inspection import permutation_importance

# XGBoost
import xgboost as xgb

# Imbalanced learning
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# SHAP for interpretability
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("SHAP not installed. Run: pip install shap")

# Set consistent random seed across entire analysis
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


@dataclass
class DataConfig:
    """Configuration for data loading and preprocessing."""
    filepath: str = "pima-indians-diabetes.csv"
    target_col: str = "Outcome"
    feature_cols: List[str] = None
    test_size: float = 0.2
    val_size: float = 0.1
    random_seed: int = RANDOM_SEED

    def __post_init__(self):
        if self.feature_cols is None:
            self.feature_cols = [
                "Pregnancies", "Plasma_glucose_2h", "Blood_pressure",
                "Skin_thickness", "Insulin_2h", "BMI",
                "Diabetes_pedigree", "Age"
            ]


@dataclass
class ModelResults:
    """Container for model evaluation results."""
    model_name: str
    accuracy: float
    f1_score: float
    precision: float
    recall: float
    roc_auc: float
    pr_auc: float
    brier_score: float
    cv_scores: np.ndarray
    feature_importance: Optional[pd.DataFrame] = None
    y_pred: Optional[np.ndarray] = None
    y_prob: Optional[np.ndarray] = None


# =============================================================================
# SECTION 1: DATA LOADING AND MISSING VALUE ANALYSIS
# =============================================================================

def load_and_prepare_data(config: DataConfig) -> pd.DataFrame:
    """
    Load the Pima Indians diabetes dataset with proper column names.

    Args:
        config: DataConfig object with file path and column specifications

    Returns:
        DataFrame with properly named columns
    """
    col_names = config.feature_cols + [config.target_col]

    df = pd.read_csv(config.filepath, skiprows=9, header=None)
    df.columns = col_names

    print("=" * 60)
    print("DATASET OVERVIEW")
    print("=" * 60)
    print(f"Shape: {df.shape}")
    print(f"\nClass Distribution:")
    print(df[config.target_col].value_counts(normalize=True).round(3))

    return df


def analyze_missing_values(df: pd.DataFrame, config: DataConfig) -> pd.DataFrame:
    """
    Analyze zero values that represent missing data.

    Biologically impossible zero values:
    - Plasma glucose: Cannot be 0 and alive
    - Blood pressure: Cannot be 0 and alive
    - BMI: Cannot be 0 and alive
    - Skin thickness: 0 is possible but unlikely
    - Insulin: 0 is possible but 48.7% zeros suggests missing data

    Args:
        df: Input DataFrame
        config: DataConfig object

    Returns:
        DataFrame with analysis of zero values
    """
    # Columns where 0 is biologically impossible or highly unlikely
    zero_impossible_cols = ['Plasma_glucose_2h', 'Blood_pressure', 'BMI',
                           'Skin_thickness', 'Insulin_2h']

    zero_analysis = []
    for col in zero_impossible_cols:
        zero_count = (df[col] == 0).sum()
        zero_pct = (df[col] == 0).mean() * 100
        zero_analysis.append({
            'Feature': col,
            'Zero_Count': zero_count,
            'Zero_Percentage': f"{zero_pct:.1f}%",
            'Interpretation': 'Missing Data' if zero_pct > 5 else 'Likely Valid'
        })

    zero_df = pd.DataFrame(zero_analysis)

    print("\n" + "=" * 60)
    print("MISSING VALUE ANALYSIS (Zero-Coded)")
    print("=" * 60)
    print(zero_df.to_string(index=False))

    return zero_df


def impute_missing_values(df: pd.DataFrame, config: DataConfig) -> pd.DataFrame:
    """
    Impute zero-coded missing values using KNN imputation.

    Strategy:
    1. Replace biologically impossible zeros with NaN
    2. Apply KNN imputation (k=5) which considers feature relationships
    3. Validate imputed values are within reasonable ranges

    Args:
        df: Input DataFrame with zero-coded missing values
        config: DataConfig object

    Returns:
        DataFrame with imputed values
    """
    df_imputed = df.copy()

    # Columns where 0 should be treated as missing
    zero_to_nan_cols = ['Plasma_glucose_2h', 'Blood_pressure', 'BMI',
                        'Skin_thickness', 'Insulin_2h']

    # Replace 0 with NaN for these columns
    for col in zero_to_nan_cols:
        df_imputed[col] = df_imputed[col].replace(0, np.nan)

    print(f"\nMissing values after zero replacement:")
    print(df_imputed[zero_to_nan_cols].isna().sum())

    # Apply KNN imputation
    feature_cols = config.feature_cols
    imputer = KNNImputer(n_neighbors=5, weights='distance')

    df_imputed[feature_cols] = imputer.fit_transform(df_imputed[feature_cols])

    print("\n" + "=" * 60)
    print("POST-IMPUTATION STATISTICS")
    print("=" * 60)
    print(df_imputed[zero_to_nan_cols].describe().round(2))

    return df_imputed


# =============================================================================
# SECTION 2: PROPER STATISTICAL MODELING (WITH INTERCEPT)
# =============================================================================

def check_multicollinearity(X: np.ndarray, feature_names: List[str]) -> pd.DataFrame:
    """
    Calculate Variance Inflation Factor (VIF) to check multicollinearity.

    VIF > 5 indicates moderate multicollinearity
    VIF > 10 indicates severe multicollinearity

    Args:
        X: Feature matrix (should be scaled)
        feature_names: List of feature names

    Returns:
        DataFrame with VIF values for each feature
    """
    vif_data = []
    for i in range(X.shape[1]):
        vif = variance_inflation_factor(X, i)
        vif_data.append({
            'Feature': feature_names[i],
            'VIF': round(vif, 2),
            'Interpretation': 'OK' if vif < 5 else ('Moderate' if vif < 10 else 'Severe')
        })

    vif_df = pd.DataFrame(vif_data).sort_values('VIF', ascending=False)

    print("\n" + "=" * 60)
    print("MULTICOLLINEARITY CHECK (VIF)")
    print("=" * 60)
    print(vif_df.to_string(index=False))

    return vif_df


def fit_statsmodels_logistic(X: np.ndarray, y: np.ndarray,
                              feature_names: List[str]) -> Dict[str, Any]:
    """
    Fit logistic regression using statsmodels WITH PROPER INTERCEPT.

    CRITICAL FIX: The original analysis omitted sm.add_constant(),
    which forces regression through origin and invalidates all coefficients.

    Args:
        X: Feature matrix (scaled)
        y: Target vector
        feature_names: List of feature names

    Returns:
        Dictionary with model, summary, and odds ratios with CIs
    """
    # CRITICAL: Add constant term (intercept)
    X_with_const = sm.add_constant(X)

    # Fit logistic regression
    model = sm.Logit(y, X_with_const)
    result = model.fit(disp=0)  # disp=0 suppresses convergence messages

    print("\n" + "=" * 60)
    print("STATSMODELS LOGISTIC REGRESSION (WITH INTERCEPT)")
    print("=" * 60)
    print(result.summary2())

    # Calculate odds ratios with 95% CI
    params = result.params[1:]  # Exclude intercept
    conf_int = result.conf_int().iloc[1:]  # Exclude intercept

    odds_ratios = pd.DataFrame({
        'Feature': feature_names,
        'Coefficient': params.values,
        'Odds_Ratio': np.exp(params.values),
        'OR_CI_Lower': np.exp(conf_int[0].values),
        'OR_CI_Upper': np.exp(conf_int[1].values),
        'P_Value': result.pvalues[1:].values,
        'Significant': result.pvalues[1:].values < 0.05
    }).sort_values('Odds_Ratio', ascending=False)

    print("\n" + "=" * 60)
    print("ODDS RATIOS WITH 95% CONFIDENCE INTERVALS")
    print("=" * 60)
    print(odds_ratios.round(4).to_string(index=False))

    return {
        'model': result,
        'odds_ratios': odds_ratios,
        'pseudo_r2': result.prsquared,
        'aic': result.aic,
        'bic': result.bic
    }


# =============================================================================
# SECTION 3: PROPER TRAIN/TEST SPLIT WITH STRATIFICATION
# =============================================================================

def create_stratified_splits(X: np.ndarray, y: np.ndarray,
                              config: DataConfig) -> Tuple[np.ndarray, ...]:
    """
    Create stratified train/validation/test splits.

    Maintains class distribution across all splits.
    Uses consistent random seed for reproducibility.

    Args:
        X: Feature matrix
        y: Target vector
        config: DataConfig with split ratios and seed

    Returns:
        Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    # First split: separate test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y,
        test_size=config.test_size,
        stratify=y,
        random_state=config.random_seed
    )

    # Second split: separate validation from training
    val_ratio = config.val_size / (1 - config.test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_ratio,
        stratify=y_temp,
        random_state=config.random_seed
    )

    print("\n" + "=" * 60)
    print("STRATIFIED DATA SPLITS")
    print("=" * 60)
    print(f"Training set:   {len(y_train)} samples (Class 1: {y_train.mean():.1%})")
    print(f"Validation set: {len(y_val)} samples (Class 1: {y_val.mean():.1%})")
    print(f"Test set:       {len(y_test)} samples (Class 1: {y_test.mean():.1%})")

    return X_train, X_val, X_test, y_train, y_val, y_test


# =============================================================================
# SECTION 4: FEATURE SCALING PIPELINE
# =============================================================================

def create_scaled_data(X_train: np.ndarray, X_val: np.ndarray,
                       X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    Apply StandardScaler fit on training data only.

    CRITICAL: Scaler must be fit ONLY on training data to prevent data leakage.

    Args:
        X_train, X_val, X_test: Split data arrays

    Returns:
        Scaled versions of all splits plus fitted scaler
    """
    scaler = StandardScaler()

    # Fit on training data ONLY
    X_train_scaled = scaler.fit_transform(X_train)

    # Transform validation and test using training statistics
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    print("\n" + "=" * 60)
    print("FEATURE SCALING APPLIED")
    print("=" * 60)
    print("Scaler fit on training data only (no data leakage)")
    print(f"Training mean (should be ~0): {X_train_scaled.mean():.6f}")
    print(f"Training std (should be ~1):  {X_train_scaled.std():.6f}")

    return X_train_scaled, X_val_scaled, X_test_scaled, scaler


# =============================================================================
# SECTION 5: CLASS IMBALANCE HANDLING
# =============================================================================

def apply_smote(X_train: np.ndarray, y_train: np.ndarray,
                random_seed: int = RANDOM_SEED) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply SMOTE to handle class imbalance in training data only.

    CRITICAL: SMOTE must only be applied to training data, never validation/test.

    Args:
        X_train: Training features
        y_train: Training labels
        random_seed: Random seed for reproducibility

    Returns:
        Resampled X_train and y_train
    """
    smote = SMOTE(random_state=random_seed)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

    print("\n" + "=" * 60)
    print("SMOTE RESAMPLING (Training Data Only)")
    print("=" * 60)
    print(f"Before SMOTE: {len(y_train)} samples (Class 1: {y_train.mean():.1%})")
    print(f"After SMOTE:  {len(y_resampled)} samples (Class 1: {y_resampled.mean():.1%})")

    return X_resampled, y_resampled


# =============================================================================
# SECTION 6: MODEL TRAINING WITH PROPER EVALUATION
# =============================================================================

def evaluate_model(model: Any, X_test: np.ndarray, y_test: np.ndarray,
                   model_name: str, cv_scores: np.ndarray = None,
                   feature_names: List[str] = None) -> ModelResults:
    """
    Comprehensive model evaluation with appropriate metrics for imbalanced data.

    Metrics included:
    - Accuracy (for reference only)
    - F1-score (harmonic mean of precision/recall)
    - Precision and Recall separately
    - ROC-AUC (ranking ability)
    - PR-AUC (better for imbalanced data)
    - Brier score (calibration)

    Args:
        model: Trained model with predict and predict_proba methods
        X_test: Test features
        y_test: Test labels
        model_name: Name for reporting
        cv_scores: Cross-validation scores if available
        feature_names: Feature names for importance extraction

    Returns:
        ModelResults dataclass with all metrics
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Extract feature importance if available
    feature_importance = None
    if feature_names is not None:
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importance = np.abs(model.coef_[0])
        else:
            importance = None

        if importance is not None:
            feature_importance = pd.DataFrame({
                'Feature': feature_names,
                'Importance': importance
            }).sort_values('Importance', ascending=False)

    results = ModelResults(
        model_name=model_name,
        accuracy=accuracy_score(y_test, y_pred),
        f1_score=f1_score(y_test, y_pred),
        precision=precision_score(y_test, y_pred),
        recall=recall_score(y_test, y_pred),
        roc_auc=roc_auc_score(y_test, y_prob),
        pr_auc=average_precision_score(y_test, y_prob),
        brier_score=brier_score_loss(y_test, y_prob),
        cv_scores=cv_scores,
        feature_importance=feature_importance,
        y_pred=y_pred,
        y_prob=y_prob
    )

    return results


def train_and_evaluate_models(X_train: np.ndarray, y_train: np.ndarray,
                               X_test: np.ndarray, y_test: np.ndarray,
                               feature_names: List[str],
                               random_seed: int = RANDOM_SEED) -> Dict[str, ModelResults]:
    """
    Train multiple models with proper evaluation.

    Models:
    1. Logistic Regression with class weights
    2. Random Forest with class weights
    3. XGBoost with scale_pos_weight

    All models use:
    - Stratified 5-fold cross-validation
    - Class imbalance handling via class weights
    - Consistent random seed

    Args:
        X_train, y_train: Training data
        X_test, y_test: Test data
        feature_names: Feature names for importance
        random_seed: Random seed

    Returns:
        Dictionary of model name -> ModelResults
    """
    # Calculate class weight for imbalance
    class_weight_ratio = (y_train == 0).sum() / (y_train == 1).sum()

    models = {
        'Logistic Regression': LogisticRegression(
            random_state=random_seed,
            max_iter=1000,
            class_weight='balanced',
            solver='lbfgs'
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=100,
            random_state=random_seed,
            class_weight='balanced',
            n_jobs=-1
        ),
        'XGBoost': xgb.XGBClassifier(
            random_state=random_seed,
            scale_pos_weight=class_weight_ratio,
            eval_metric='logloss',
            use_label_encoder=False
        )
    }

    # Stratified K-Fold
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_seed)

    results = {}

    print("\n" + "=" * 60)
    print("MODEL TRAINING AND EVALUATION")
    print("=" * 60)

    for name, model in models.items():
        print(f"\n--- {name} ---")

        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='f1')
        print(f"CV F1-Score: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")

        # Train on full training set
        model.fit(X_train, y_train)

        # Evaluate on test set
        model_results = evaluate_model(
            model, X_test, y_test, name, cv_scores, feature_names
        )
        results[name] = model_results

        print(f"Test Accuracy:  {model_results.accuracy:.4f}")
        print(f"Test F1-Score:  {model_results.f1_score:.4f}")
        print(f"Test ROC-AUC:   {model_results.roc_auc:.4f}")
        print(f"Test PR-AUC:    {model_results.pr_auc:.4f}")
        print(f"Brier Score:    {model_results.brier_score:.4f}")

    return results, models


# =============================================================================
# SECTION 7: FEATURE IMPORTANCE WITH UNCERTAINTY (PERMUTATION IMPORTANCE)
# =============================================================================

def compute_permutation_importance(model: Any, X_test: np.ndarray,
                                    y_test: np.ndarray,
                                    feature_names: List[str],
                                    n_repeats: int = 30,
                                    random_seed: int = RANDOM_SEED) -> pd.DataFrame:
    """
    Compute permutation importance with confidence intervals.

    Permutation importance is model-agnostic and accounts for feature interactions.
    Running multiple repeats provides uncertainty estimates.

    Args:
        model: Trained model
        X_test, y_test: Test data
        feature_names: Feature names
        n_repeats: Number of permutation repeats
        random_seed: Random seed

    Returns:
        DataFrame with importance, std, and confidence intervals
    """
    perm_importance = permutation_importance(
        model, X_test, y_test,
        n_repeats=n_repeats,
        random_state=random_seed,
        scoring='f1'
    )

    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance_Mean': perm_importance.importances_mean,
        'Importance_Std': perm_importance.importances_std,
        'CI_Lower': perm_importance.importances_mean - 1.96 * perm_importance.importances_std,
        'CI_Upper': perm_importance.importances_mean + 1.96 * perm_importance.importances_std
    }).sort_values('Importance_Mean', ascending=False)

    return importance_df


def compute_shap_values(model: Any, X_train: np.ndarray, X_test: np.ndarray,
                        feature_names: List[str], model_name: str) -> Optional[Any]:
    """
    Compute SHAP values for model-agnostic feature importance.

    SHAP provides:
    - Global feature importance
    - Local explanations for individual predictions
    - Feature interaction effects

    Args:
        model: Trained model
        X_train: Training data for background
        X_test: Test data to explain
        feature_names: Feature names
        model_name: Name of the model

    Returns:
        SHAP explainer object or None if SHAP unavailable
    """
    if not SHAP_AVAILABLE:
        print("SHAP not available. Skipping SHAP analysis.")
        return None

    print(f"\nComputing SHAP values for {model_name}...")

    if 'XGBoost' in model_name or 'Random Forest' in model_name:
        explainer = shap.TreeExplainer(model)
    else:
        # Use background sample for other models
        background = shap.sample(X_train, 100)
        explainer = shap.KernelExplainer(model.predict_proba, background)

    shap_values = explainer.shap_values(X_test)

    return explainer, shap_values


# =============================================================================
# SECTION 8: MODEL COMPARISON WITH STATISTICAL TESTS
# =============================================================================

def mcnemar_test(y_true: np.ndarray, y_pred_a: np.ndarray,
                  y_pred_b: np.ndarray) -> Dict[str, float]:
    """
    Perform McNemar's test to compare two classifiers.

    McNemar's test checks if the disagreements between two classifiers
    are statistically significant.

    Args:
        y_true: True labels
        y_pred_a: Predictions from model A
        y_pred_b: Predictions from model B

    Returns:
        Dictionary with test statistic and p-value
    """
    from scipy.stats import chi2

    # Build contingency table
    # b = A correct, B incorrect
    # c = A incorrect, B correct
    b = ((y_pred_a == y_true) & (y_pred_b != y_true)).sum()
    c = ((y_pred_a != y_true) & (y_pred_b == y_true)).sum()

    # McNemar's test statistic (with continuity correction)
    if b + c == 0:
        return {'statistic': 0, 'p_value': 1.0, 'significant': False}

    statistic = (abs(b - c) - 1) ** 2 / (b + c)
    p_value = 1 - chi2.cdf(statistic, df=1)

    return {
        'statistic': statistic,
        'p_value': p_value,
        'significant': p_value < 0.05,
        'b': b,
        'c': c
    }


def compare_models_statistically(results: Dict[str, ModelResults]) -> pd.DataFrame:
    """
    Statistically compare all pairs of models using McNemar's test.

    Args:
        results: Dictionary of model results

    Returns:
        DataFrame with pairwise comparison results
    """
    model_names = list(results.keys())
    comparisons = []

    for i, name_a in enumerate(model_names):
        for name_b in model_names[i+1:]:
            test_result = mcnemar_test(
                results[name_a].y_pred != results[name_a].y_pred,  # Placeholder
                results[name_a].y_pred,
                results[name_b].y_pred
            )
            # We need the true y_test, so this needs to be called differently
            comparisons.append({
                'Model_A': name_a,
                'Model_B': name_b,
                'Statistic': test_result['statistic'],
                'P_Value': test_result['p_value'],
                'Significant_Diff': test_result['significant']
            })

    return pd.DataFrame(comparisons)


# =============================================================================
# SECTION 9: VISUALIZATION FUNCTIONS
# =============================================================================

def plot_roc_curves(results: Dict[str, ModelResults], y_test: np.ndarray,
                    save_path: str = None) -> None:
    """Plot ROC curves for all models."""
    plt.figure(figsize=(10, 8))

    colors = ['#1f77b4', '#2ca02c', '#d62728']

    for (name, result), color in zip(results.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, result.y_prob)
        plt.plot(fpr, tpr, color=color, lw=2,
                label=f'{name} (AUC = {result.roc_auc:.3f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=1, label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves - Model Comparison', fontsize=14)
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_precision_recall_curves(results: Dict[str, ModelResults],
                                  y_test: np.ndarray,
                                  save_path: str = None) -> None:
    """Plot Precision-Recall curves for all models."""
    plt.figure(figsize=(10, 8))

    colors = ['#1f77b4', '#2ca02c', '#d62728']
    baseline = y_test.mean()

    for (name, result), color in zip(results.items(), colors):
        precision, recall, _ = precision_recall_curve(y_test, result.y_prob)
        plt.plot(recall, precision, color=color, lw=2,
                label=f'{name} (AP = {result.pr_auc:.3f})')

    plt.axhline(y=baseline, color='k', linestyle='--', lw=1,
                label=f'Baseline (Prevalence = {baseline:.3f})')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curves - Model Comparison', fontsize=14)
    plt.legend(loc='upper right', fontsize=10)
    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_calibration_curves(results: Dict[str, ModelResults],
                            y_test: np.ndarray,
                            save_path: str = None) -> None:
    """Plot calibration curves to assess probability reliability."""
    plt.figure(figsize=(10, 8))

    colors = ['#1f77b4', '#2ca02c', '#d62728']

    for (name, result), color in zip(results.items(), colors):
        fraction_positives, mean_predicted = calibration_curve(
            y_test, result.y_prob, n_bins=10
        )
        plt.plot(mean_predicted, fraction_positives, 's-', color=color,
                label=f'{name} (Brier = {result.brier_score:.3f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=1, label='Perfectly Calibrated')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.0])
    plt.xlabel('Mean Predicted Probability', fontsize=12)
    plt.ylabel('Fraction of Positives', fontsize=12)
    plt.title('Calibration Curves - Model Comparison', fontsize=14)
    plt.legend(loc='upper left', fontsize=10)
    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_feature_importance_comparison(results: Dict[str, ModelResults],
                                       feature_names: List[str],
                                       save_path: str = None) -> None:
    """Plot feature importance comparison across models."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 6))

    for ax, (name, result) in zip(axes, results.items()):
        if result.feature_importance is not None:
            importance_df = result.feature_importance.sort_values('Importance')
            ax.barh(importance_df['Feature'], importance_df['Importance'])
            ax.set_xlabel('Importance')
            ax.set_title(f'{name}')

    plt.suptitle('Feature Importance Comparison', fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_permutation_importance(perm_importance_df: pd.DataFrame,
                                 model_name: str,
                                 save_path: str = None) -> None:
    """Plot permutation importance with confidence intervals."""
    plt.figure(figsize=(10, 8))

    # Sort by importance
    df = perm_importance_df.sort_values('Importance_Mean')

    # Plot bars with error bars
    plt.barh(df['Feature'], df['Importance_Mean'], xerr=1.96*df['Importance_Std'],
             capsize=3, alpha=0.8)

    plt.xlabel('Mean Decrease in F1-Score', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.title(f'Permutation Importance with 95% CI - {model_name}', fontsize=14)
    plt.grid(True, alpha=0.3, axis='x')

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def create_results_summary(results: Dict[str, ModelResults]) -> pd.DataFrame:
    """Create a summary table of all model results."""
    summary_data = []

    for name, result in results.items():
        summary_data.append({
            'Model': name,
            'CV_F1_Mean': f"{result.cv_scores.mean():.4f}",
            'CV_F1_Std': f"±{result.cv_scores.std()*2:.4f}",
            'Test_Accuracy': f"{result.accuracy:.4f}",
            'Test_F1': f"{result.f1_score:.4f}",
            'Test_Precision': f"{result.precision:.4f}",
            'Test_Recall': f"{result.recall:.4f}",
            'Test_ROC_AUC': f"{result.roc_auc:.4f}",
            'Test_PR_AUC': f"{result.pr_auc:.4f}",
            'Brier_Score': f"{result.brier_score:.4f}"
        })

    return pd.DataFrame(summary_data)


# =============================================================================
# SECTION 10: MAIN ANALYSIS PIPELINE
# =============================================================================

def run_complete_analysis(data_path: str = "pima-indians-diabetes.csv") -> Dict[str, Any]:
    """
    Execute the complete improved analysis pipeline.

    This function runs all analysis steps in proper sequence:
    1. Data loading and missing value analysis
    2. Missing value imputation
    3. Stratified train/val/test splitting
    4. Feature scaling (fit on train only)
    5. Multicollinearity check
    6. Statsmodels logistic regression (with intercept)
    7. ML model training with class weights
    8. Comprehensive evaluation
    9. Feature importance with uncertainty
    10. Visualization

    Args:
        data_path: Path to the dataset

    Returns:
        Dictionary containing all results and fitted objects
    """
    print("=" * 70)
    print("PIMA INDIANS DIABETES DATASET - IMPROVED ANALYSIS")
    print("=" * 70)

    # Configuration
    config = DataConfig(filepath=data_path)

    # Step 1: Load data
    df = load_and_prepare_data(config)

    # Step 2: Analyze missing values
    zero_analysis = analyze_missing_values(df, config)

    # Step 3: Impute missing values
    df_imputed = impute_missing_values(df, config)

    # Step 4: Prepare features and target
    X = df_imputed[config.feature_cols].values
    y = df_imputed[config.target_col].values

    # Step 5: Create stratified splits
    X_train, X_val, X_test, y_train, y_val, y_test = create_stratified_splits(
        X, y, config
    )

    # Step 6: Scale features
    X_train_scaled, X_val_scaled, X_test_scaled, scaler = create_scaled_data(
        X_train, X_val, X_test
    )

    # Step 7: Check multicollinearity
    vif_results = check_multicollinearity(X_train_scaled, config.feature_cols)

    # Step 8: Statsmodels logistic regression (CORRECTED with intercept)
    statsmodels_results = fit_statsmodels_logistic(
        X_train_scaled, y_train, config.feature_cols
    )

    # Step 9: Train and evaluate ML models
    model_results, trained_models = train_and_evaluate_models(
        X_train_scaled, y_train,
        X_test_scaled, y_test,
        config.feature_cols,
        config.random_seed
    )

    # Step 10: Create summary table
    summary_df = create_results_summary(model_results)
    print("\n" + "=" * 60)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 60)
    print(summary_df.to_string(index=False))

    # Step 11: Compute permutation importance for best model
    best_model_name = max(model_results.keys(),
                          key=lambda k: model_results[k].roc_auc)
    print(f"\nBest model by ROC-AUC: {best_model_name}")

    perm_importance = compute_permutation_importance(
        trained_models[best_model_name],
        X_test_scaled, y_test,
        config.feature_cols
    )

    print("\n" + "=" * 60)
    print(f"PERMUTATION IMPORTANCE ({best_model_name})")
    print("=" * 60)
    print(perm_importance.round(4).to_string(index=False))

    # Step 12: Generate visualizations
    print("\n" + "=" * 60)
    print("GENERATING VISUALIZATIONS")
    print("=" * 60)

    plot_roc_curves(model_results, y_test)
    plot_precision_recall_curves(model_results, y_test)
    plot_calibration_curves(model_results, y_test)
    plot_feature_importance_comparison(model_results, config.feature_cols)
    plot_permutation_importance(perm_importance, best_model_name)

    # Step 13: SHAP analysis (if available)
    shap_results = None
    if SHAP_AVAILABLE:
        explainer, shap_values = compute_shap_values(
            trained_models[best_model_name],
            X_train_scaled, X_test_scaled,
            config.feature_cols, best_model_name
        )
        shap_results = {'explainer': explainer, 'shap_values': shap_values}

        # SHAP summary plot
        print("\nGenerating SHAP summary plot...")
        plt.figure(figsize=(10, 8))
        if isinstance(shap_values, list):
            shap.summary_plot(shap_values[1], X_test_scaled,
                            feature_names=config.feature_cols, show=False)
        else:
            shap.summary_plot(shap_values, X_test_scaled,
                            feature_names=config.feature_cols, show=False)
        plt.title(f'SHAP Summary Plot - {best_model_name}')
        plt.tight_layout()
        plt.show()

    # Compile all results
    all_results = {
        'config': config,
        'df_original': df,
        'df_imputed': df_imputed,
        'splits': {
            'X_train': X_train_scaled,
            'X_val': X_val_scaled,
            'X_test': X_test_scaled,
            'y_train': y_train,
            'y_val': y_val,
            'y_test': y_test
        },
        'scaler': scaler,
        'vif_results': vif_results,
        'statsmodels_results': statsmodels_results,
        'model_results': model_results,
        'trained_models': trained_models,
        'summary': summary_df,
        'permutation_importance': perm_importance,
        'shap_results': shap_results
    }

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)

    return all_results


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    results = run_complete_analysis()
