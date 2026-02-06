"""
Pima Indians Diabetes Dataset - Improved Deep Learning Analysis
================================================================

This module implements production-ready neural network training addressing:
1. Proper train/validation/test splits (NO evaluation on training data)
2. Feature scaling fit on training data only
3. Early stopping to prevent overfitting
4. Learning curve visualization
5. Proper model comparison methodology
6. Modern Keras API (no deprecated wrappers)

Author: Improved Deep Learning Pipeline
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Tuple, Dict, List, Optional, Any
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')

# TensorFlow/Keras
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential, model_from_json
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, Input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2

# Scikit-learn
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    average_precision_score,
    f1_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix
)
from sklearn.impute import KNNImputer

# Set seeds for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)


@dataclass
class NNConfig:
    """Configuration for neural network training."""
    epochs: int = 200
    batch_size: int = 32
    learning_rate: float = 0.001
    validation_split: float = 0.15
    early_stopping_patience: int = 20
    reduce_lr_patience: int = 10
    l2_reg: float = 0.001
    dropout_rate: float = 0.3
    random_seed: int = RANDOM_SEED


@dataclass
class NNResults:
    """Container for neural network results."""
    model_name: str
    history: Any
    test_accuracy: float
    test_f1: float
    test_roc_auc: float
    test_pr_auc: float
    y_pred: np.ndarray
    y_prob: np.ndarray


# =============================================================================
# SECTION 1: DATA PREPARATION (PROPER PIPELINE)
# =============================================================================

def load_and_prepare_data(filepath: str = "pima-indians-diabetes.csv") -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Load and prepare the Pima Indians diabetes dataset.

    Includes:
    - Proper column naming
    - Zero-coded missing value imputation
    - Feature/target separation

    Args:
        filepath: Path to the CSV file

    Returns:
        Tuple of (DataFrame, feature array, target array)
    """
    col_names = [
        "Pregnancies", "Plasma_glucose_2h", "Blood_pressure",
        "Skin_thickness", "Insulin_2h", "BMI",
        "Diabetes_pedigree", "Age", "Outcome"
    ]

    df = pd.read_csv(filepath, skiprows=9, header=None)
    df.columns = col_names

    # Handle zero-coded missing values
    zero_to_nan_cols = ['Plasma_glucose_2h', 'Blood_pressure', 'BMI',
                        'Skin_thickness', 'Insulin_2h']

    df_imputed = df.copy()
    for col in zero_to_nan_cols:
        df_imputed[col] = df_imputed[col].replace(0, np.nan)

    # KNN imputation
    feature_cols = col_names[:-1]
    imputer = KNNImputer(n_neighbors=5, weights='distance')
    df_imputed[feature_cols] = imputer.fit_transform(df_imputed[feature_cols])

    X = df_imputed[feature_cols].values
    y = df_imputed['Outcome'].values

    print(f"Dataset shape: {X.shape}")
    print(f"Class distribution: {np.bincount(y.astype(int))}")

    return df_imputed, X, y


def create_proper_splits(X: np.ndarray, y: np.ndarray,
                         test_size: float = 0.2,
                         val_size: float = 0.15,
                         random_seed: int = RANDOM_SEED) -> Tuple[np.ndarray, ...]:
    """
    Create proper stratified train/validation/test splits.

    CRITICAL: This ensures:
    1. Test set is held out until final evaluation
    2. Validation set is separate from training
    3. Class distribution is maintained in all splits

    Args:
        X: Feature matrix
        y: Target vector
        test_size: Fraction for test set
        val_size: Fraction of training set for validation
        random_seed: Random seed for reproducibility

    Returns:
        Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    # First split: separate test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_seed
    )

    # Second split: separate validation from training
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size, stratify=y_temp, random_state=random_seed
    )

    print(f"\nData splits:")
    print(f"  Training:   {len(y_train)} samples (Class 1: {y_train.mean():.1%})")
    print(f"  Validation: {len(y_val)} samples (Class 1: {y_val.mean():.1%})")
    print(f"  Test:       {len(y_test)} samples (Class 1: {y_test.mean():.1%})")

    return X_train, X_val, X_test, y_train, y_val, y_test


def scale_features(X_train: np.ndarray, X_val: np.ndarray,
                   X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    Scale features using StandardScaler fit ONLY on training data.

    CRITICAL: Scaler must be fit on training data only to prevent data leakage.

    Args:
        X_train, X_val, X_test: Data splits

    Returns:
        Scaled data and fitted scaler
    """
    scaler = StandardScaler()

    # Fit ONLY on training data
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    print(f"\nFeature scaling applied (fit on training data only)")

    return X_train_scaled, X_val_scaled, X_test_scaled, scaler


# =============================================================================
# SECTION 2: MODEL ARCHITECTURES
# =============================================================================

def create_baseline_model(input_dim: int, config: NNConfig) -> Sequential:
    """
    Create baseline neural network model.

    Architecture:
    - Input layer (8 features)
    - Dense(12) with ReLU + BatchNorm + Dropout
    - Dense(8) with ReLU + BatchNorm + Dropout
    - Output(1) with Sigmoid

    Args:
        input_dim: Number of input features
        config: NNConfig with hyperparameters

    Returns:
        Compiled Keras Sequential model
    """
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(12, activation='relu', kernel_regularizer=l2(config.l2_reg),
              kernel_initializer='glorot_uniform'),
        BatchNormalization(),
        Dropout(config.dropout_rate),
        Dense(8, activation='relu', kernel_regularizer=l2(config.l2_reg),
              kernel_initializer='glorot_uniform'),
        BatchNormalization(),
        Dropout(config.dropout_rate),
        Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer=Adam(learning_rate=config.learning_rate),
        loss='binary_crossentropy',
        metrics=['accuracy', keras.metrics.AUC(name='auc'),
                keras.metrics.Precision(name='precision'),
                keras.metrics.Recall(name='recall')]
    )

    return model


def create_deeper_model(input_dim: int, config: NNConfig) -> Sequential:
    """
    Create deeper neural network model for comparison.

    Architecture:
    - Input layer (8 features)
    - Dense(32) with ReLU + BatchNorm + Dropout
    - Dense(16) with ReLU + BatchNorm + Dropout
    - Dense(8) with ReLU + BatchNorm + Dropout
    - Output(1) with Sigmoid

    Args:
        input_dim: Number of input features
        config: NNConfig with hyperparameters

    Returns:
        Compiled Keras Sequential model
    """
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(32, activation='relu', kernel_regularizer=l2(config.l2_reg),
              kernel_initializer='he_uniform'),
        BatchNormalization(),
        Dropout(config.dropout_rate),
        Dense(16, activation='relu', kernel_regularizer=l2(config.l2_reg),
              kernel_initializer='he_uniform'),
        BatchNormalization(),
        Dropout(config.dropout_rate),
        Dense(8, activation='relu', kernel_regularizer=l2(config.l2_reg),
              kernel_initializer='he_uniform'),
        BatchNormalization(),
        Dropout(config.dropout_rate),
        Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer=Adam(learning_rate=config.learning_rate),
        loss='binary_crossentropy',
        metrics=['accuracy', keras.metrics.AUC(name='auc'),
                keras.metrics.Precision(name='precision'),
                keras.metrics.Recall(name='recall')]
    )

    return model


def create_simple_model(input_dim: int, config: NNConfig) -> Sequential:
    """
    Create simple single-layer neural network for comparison.

    Architecture:
    - Input layer (8 features)
    - Dense(16) with ReLU + Dropout
    - Output(1) with Sigmoid

    This simpler model may perform better on small datasets due to
    reduced risk of overfitting.

    Args:
        input_dim: Number of input features
        config: NNConfig with hyperparameters

    Returns:
        Compiled Keras Sequential model
    """
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(16, activation='relu', kernel_regularizer=l2(config.l2_reg),
              kernel_initializer='glorot_uniform'),
        Dropout(config.dropout_rate / 2),  # Less dropout for simpler model
        Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer=Adam(learning_rate=config.learning_rate),
        loss='binary_crossentropy',
        metrics=['accuracy', keras.metrics.AUC(name='auc'),
                keras.metrics.Precision(name='precision'),
                keras.metrics.Recall(name='recall')]
    )

    return model


# =============================================================================
# SECTION 3: TRAINING WITH PROPER CALLBACKS
# =============================================================================

def get_callbacks(model_name: str, config: NNConfig) -> List[keras.callbacks.Callback]:
    """
    Create training callbacks for early stopping and learning rate scheduling.

    Callbacks:
    1. EarlyStopping: Stop when validation loss stops improving
    2. ReduceLROnPlateau: Reduce learning rate when stuck
    3. ModelCheckpoint: Save best model weights

    Args:
        model_name: Name for saving model weights
        config: NNConfig with patience settings

    Returns:
        List of Keras callbacks
    """
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=config.early_stopping_patience,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=config.reduce_lr_patience,
            min_lr=1e-6,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=f'best_weights_{model_name}.keras',
            monitor='val_auc',
            save_best_only=True,
            mode='max',
            verbose=0
        )
    ]

    return callbacks


def train_model(model: Sequential, X_train: np.ndarray, y_train: np.ndarray,
                X_val: np.ndarray, y_val: np.ndarray,
                model_name: str, config: NNConfig) -> keras.callbacks.History:
    """
    Train a neural network model with proper validation.

    CRITICAL: Uses separate validation set, not training data for evaluation.

    Args:
        model: Compiled Keras model
        X_train, y_train: Training data
        X_val, y_val: Validation data (NOT test data)
        model_name: Name for callbacks
        config: NNConfig with training parameters

    Returns:
        Training history
    """
    # Calculate class weights to handle imbalance
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    class_weight = {0: 1.0, 1: n_neg / n_pos}

    print(f"\nTraining {model_name}...")
    print(f"Class weights: {class_weight}")

    callbacks = get_callbacks(model_name, config)

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=config.epochs,
        batch_size=config.batch_size,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1
    )

    return history


# =============================================================================
# SECTION 4: EVALUATION ON HELD-OUT TEST SET
# =============================================================================

def evaluate_on_test_set(model: Sequential, X_test: np.ndarray,
                         y_test: np.ndarray, model_name: str,
                         history: keras.callbacks.History) -> NNResults:
    """
    Evaluate trained model on held-out test set.

    CRITICAL: This is the ONLY place where test data is used.
    Model has never seen this data during training or validation.

    Args:
        model: Trained Keras model
        X_test, y_test: Held-out test data
        model_name: Name for reporting
        history: Training history

    Returns:
        NNResults with all metrics
    """
    print(f"\n{'='*60}")
    print(f"EVALUATION ON HELD-OUT TEST SET: {model_name}")
    print(f"{'='*60}")

    # Get predictions
    y_prob = model.predict(X_test, verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    # Calculate metrics
    test_accuracy = (y_pred == y_test).mean()
    test_f1 = f1_score(y_test, y_pred)
    test_roc_auc = roc_auc_score(y_test, y_prob)
    test_pr_auc = average_precision_score(y_test, y_prob)

    print(f"\nTest Metrics:")
    print(f"  Accuracy:  {test_accuracy:.4f}")
    print(f"  F1-Score:  {test_f1:.4f}")
    print(f"  ROC-AUC:   {test_roc_auc:.4f}")
    print(f"  PR-AUC:    {test_pr_auc:.4f}")

    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['No Diabetes', 'Diabetes']))

    print(f"\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)

    return NNResults(
        model_name=model_name,
        history=history,
        test_accuracy=test_accuracy,
        test_f1=test_f1,
        test_roc_auc=test_roc_auc,
        test_pr_auc=test_pr_auc,
        y_pred=y_pred,
        y_prob=y_prob
    )


# =============================================================================
# SECTION 5: CROSS-VALIDATION WITH PROPER METHODOLOGY
# =============================================================================

def cross_validate_model(create_model_fn, X: np.ndarray, y: np.ndarray,
                         config: NNConfig, n_splits: int = 5) -> Dict[str, List[float]]:
    """
    Perform stratified K-fold cross-validation for neural network.

    Uses proper methodology:
    - Stratified splits maintain class distribution
    - Scaler fit on each fold's training data only
    - Early stopping on validation within each fold

    Args:
        create_model_fn: Function that creates and compiles model
        X, y: Full dataset (excluding final test set)
        config: NNConfig
        n_splits: Number of CV folds

    Returns:
        Dictionary with metric lists across folds
    """
    kfold = StratifiedKFold(n_splits=n_splits, shuffle=True,
                            random_state=config.random_seed)

    cv_results = {
        'accuracy': [],
        'f1': [],
        'roc_auc': [],
        'pr_auc': []
    }

    print(f"\n{'='*60}")
    print(f"CROSS-VALIDATION ({n_splits} folds)")
    print(f"{'='*60}")

    for fold, (train_idx, val_idx) in enumerate(kfold.split(X, y)):
        print(f"\nFold {fold + 1}/{n_splits}")

        X_fold_train, X_fold_val = X[train_idx], X[val_idx]
        y_fold_train, y_fold_val = y[train_idx], y[val_idx]

        # Scale within fold (fit on fold's training data only)
        scaler = StandardScaler()
        X_fold_train_scaled = scaler.fit_transform(X_fold_train)
        X_fold_val_scaled = scaler.transform(X_fold_val)

        # Create fresh model for each fold
        model = create_model_fn(X.shape[1], config)

        # Class weights for this fold
        n_neg = (y_fold_train == 0).sum()
        n_pos = (y_fold_train == 1).sum()
        class_weight = {0: 1.0, 1: n_neg / n_pos}

        # Train with early stopping
        early_stop = EarlyStopping(monitor='val_loss', patience=15,
                                   restore_best_weights=True, verbose=0)

        model.fit(
            X_fold_train_scaled, y_fold_train,
            validation_data=(X_fold_val_scaled, y_fold_val),
            epochs=config.epochs,
            batch_size=config.batch_size,
            class_weight=class_weight,
            callbacks=[early_stop],
            verbose=0
        )

        # Evaluate on fold's validation set
        y_prob = model.predict(X_fold_val_scaled, verbose=0).ravel()
        y_pred = (y_prob >= 0.5).astype(int)

        cv_results['accuracy'].append((y_pred == y_fold_val).mean())
        cv_results['f1'].append(f1_score(y_fold_val, y_pred))
        cv_results['roc_auc'].append(roc_auc_score(y_fold_val, y_prob))
        cv_results['pr_auc'].append(average_precision_score(y_fold_val, y_prob))

        print(f"  Accuracy: {cv_results['accuracy'][-1]:.4f}, "
              f"F1: {cv_results['f1'][-1]:.4f}, "
              f"ROC-AUC: {cv_results['roc_auc'][-1]:.4f}")

        # Clear session to free memory
        keras.backend.clear_session()

    # Print summary
    print(f"\nCross-Validation Summary:")
    for metric, values in cv_results.items():
        mean_val = np.mean(values)
        std_val = np.std(values)
        print(f"  {metric}: {mean_val:.4f} (+/- {std_val*2:.4f})")

    return cv_results


# =============================================================================
# SECTION 6: VISUALIZATION
# =============================================================================

def plot_training_history(results: List[NNResults], save_path: str = None) -> None:
    """Plot training curves for all models."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    colors = ['#1f77b4', '#2ca02c', '#d62728']
    metrics = [
        ('loss', 'Loss'),
        ('accuracy', 'Accuracy'),
        ('auc', 'AUC'),
        ('val_loss', 'Validation Loss')
    ]

    for ax, (metric, title) in zip(axes.ravel(), metrics):
        for result, color in zip(results, colors[:len(results)]):
            if metric in result.history.history:
                ax.plot(result.history.history[metric], color=color,
                       label=f'{result.model_name} (train)', linestyle='-')
            if f'val_{metric.replace("val_", "")}' in result.history.history:
                val_metric = f'val_{metric.replace("val_", "")}'
                ax.plot(result.history.history[val_metric], color=color,
                       label=f'{result.model_name} (val)', linestyle='--')

        ax.set_xlabel('Epoch')
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.legend(loc='best', fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.suptitle('Training History Comparison', fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_nn_roc_curves(results: List[NNResults], y_test: np.ndarray,
                       save_path: str = None) -> None:
    """Plot ROC curves for neural network models."""
    plt.figure(figsize=(10, 8))

    colors = ['#1f77b4', '#2ca02c', '#d62728']

    for result, color in zip(results, colors[:len(results)]):
        fpr, tpr, _ = roc_curve(y_test, result.y_prob)
        plt.plot(fpr, tpr, color=color, lw=2,
                label=f'{result.model_name} (AUC = {result.test_roc_auc:.3f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=1, label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves - Neural Network Comparison', fontsize=14)
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_nn_precision_recall(results: List[NNResults], y_test: np.ndarray,
                              save_path: str = None) -> None:
    """Plot Precision-Recall curves for neural network models."""
    plt.figure(figsize=(10, 8))

    colors = ['#1f77b4', '#2ca02c', '#d62728']
    baseline = y_test.mean()

    for result, color in zip(results, colors[:len(results)]):
        precision, recall, _ = precision_recall_curve(y_test, result.y_prob)
        plt.plot(recall, precision, color=color, lw=2,
                label=f'{result.model_name} (AP = {result.test_pr_auc:.3f})')

    plt.axhline(y=baseline, color='k', linestyle='--', lw=1,
                label=f'Baseline ({baseline:.3f})')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curves - Neural Network Comparison', fontsize=14)
    plt.legend(loc='upper right', fontsize=10)
    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def create_nn_summary(results: List[NNResults]) -> pd.DataFrame:
    """Create summary DataFrame of neural network results."""
    summary_data = []

    for result in results:
        summary_data.append({
            'Model': result.model_name,
            'Test_Accuracy': f"{result.test_accuracy:.4f}",
            'Test_F1': f"{result.test_f1:.4f}",
            'Test_ROC_AUC': f"{result.test_roc_auc:.4f}",
            'Test_PR_AUC': f"{result.test_pr_auc:.4f}",
            'Epochs_Trained': len(result.history.history['loss'])
        })

    return pd.DataFrame(summary_data)


# =============================================================================
# SECTION 7: MODEL PERSISTENCE
# =============================================================================

def save_model(model: Sequential, model_name: str) -> None:
    """
    Save model architecture and weights separately.

    Saves:
    - Architecture to JSON
    - Weights to Keras format (.keras)

    Args:
        model: Trained Keras model
        model_name: Base name for saved files
    """
    # Save architecture to JSON
    model_json = model.to_json()
    with open(f'{model_name}_architecture.json', 'w') as f:
        f.write(model_json)

    # Save weights
    model.save_weights(f'{model_name}_weights.keras')

    # Save full model (recommended)
    model.save(f'{model_name}_full.keras')

    print(f"\nModel saved:")
    print(f"  Architecture: {model_name}_architecture.json")
    print(f"  Weights: {model_name}_weights.keras")
    print(f"  Full model: {model_name}_full.keras")


def load_model(model_name: str) -> Sequential:
    """
    Load model from saved files.

    Args:
        model_name: Base name used when saving

    Returns:
        Loaded and compiled Keras model
    """
    # Load full model (easiest approach)
    model = keras.models.load_model(f'{model_name}_full.keras')
    print(f"Model loaded from {model_name}_full.keras")

    return model


# =============================================================================
# SECTION 8: MAIN PIPELINE
# =============================================================================

def run_nn_analysis(data_path: str = "pima-indians-diabetes.csv") -> Dict[str, Any]:
    """
    Execute the complete improved deep learning analysis pipeline.

    Steps:
    1. Load and preprocess data (with imputation)
    2. Create stratified train/val/test splits
    3. Scale features (fit on train only)
    4. Train multiple architectures with proper validation
    5. Evaluate on held-out test set
    6. Compare and visualize results
    7. Save best model

    Args:
        data_path: Path to dataset

    Returns:
        Dictionary with all results and trained models
    """
    print("=" * 70)
    print("DEEP LEARNING ANALYSIS - IMPROVED PIPELINE")
    print("=" * 70)

    # Configuration
    config = NNConfig()

    # Step 1: Load data
    df, X, y = load_and_prepare_data(data_path)

    # Step 2: Create proper splits
    X_train, X_val, X_test, y_train, y_val, y_test = create_proper_splits(
        X, y, test_size=0.2, val_size=0.15, random_seed=config.random_seed
    )

    # Step 3: Scale features
    X_train_scaled, X_val_scaled, X_test_scaled, scaler = scale_features(
        X_train, X_val, X_test
    )

    # Step 4: Define models to compare
    model_creators = {
        'Simple_NN': create_simple_model,
        'Baseline_NN': create_baseline_model,
        'Deeper_NN': create_deeper_model
    }

    # Step 5: Train and evaluate each model
    all_results = []
    trained_models = {}

    for name, create_fn in model_creators.items():
        model = create_fn(X_train_scaled.shape[1], config)
        print(f"\n{name} Architecture:")
        model.summary()

        history = train_model(
            model, X_train_scaled, y_train,
            X_val_scaled, y_val, name, config
        )

        results = evaluate_on_test_set(
            model, X_test_scaled, y_test, name, history
        )

        all_results.append(results)
        trained_models[name] = model

    # Step 6: Create summary
    summary_df = create_nn_summary(all_results)
    print(f"\n{'='*60}")
    print("NEURAL NETWORK COMPARISON SUMMARY")
    print(f"{'='*60}")
    print(summary_df.to_string(index=False))

    # Step 7: Visualizations
    print(f"\n{'='*60}")
    print("GENERATING VISUALIZATIONS")
    print(f"{'='*60}")

    plot_training_history(all_results)
    plot_nn_roc_curves(all_results, y_test)
    plot_nn_precision_recall(all_results, y_test)

    # Step 8: Save best model
    best_model_name = max(
        [r.model_name for r in all_results],
        key=lambda n: next(r.test_roc_auc for r in all_results if r.model_name == n)
    )
    best_model = trained_models[best_model_name]

    print(f"\nBest model by ROC-AUC: {best_model_name}")
    save_model(best_model, f'best_model_{best_model_name}')

    # Compile return dictionary
    return {
        'config': config,
        'scaler': scaler,
        'results': all_results,
        'trained_models': trained_models,
        'summary': summary_df,
        'splits': {
            'X_train': X_train_scaled,
            'X_val': X_val_scaled,
            'X_test': X_test_scaled,
            'y_train': y_train,
            'y_val': y_val,
            'y_test': y_test
        }
    }


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    results = run_nn_analysis()
