#!/usr/bin/env python3
"""
Small Keras networks on the same hold-out split as the main pipeline.

The training part is split again (85/15) for early stopping. Imputation and
scaling are fit on the inner training rows only; the test rows are used once.

Output:
    "deep_learning" key in results/metrics.json

Usage:
    python deep_learning.py
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2

import diabetes_pipeline as dp

VAL_SIZE = 0.15
EPOCHS = 200
BATCH_SIZE = 32
LEARNING_RATE = 0.001
L2_REG = 0.001
DROPOUT = 0.3
EARLY_STOP_PATIENCE = 20
REDUCE_LR_PATIENCE = 10


def _dense(units: int, init: str) -> Dense:
    return Dense(units, activation="relu", kernel_initializer=init,
                 kernel_regularizer=l2(L2_REG))


def build_simple(n_features: int) -> keras.Sequential:
    """One hidden layer of 16 units."""
    return keras.Sequential([
        Input(shape=(n_features,)),
        _dense(16, "glorot_uniform"),
        Dropout(DROPOUT / 2),
        Dense(1, activation="sigmoid"),
    ])


def build_baseline(n_features: int) -> keras.Sequential:
    """Two hidden layers (12, 8) with batch norm and dropout."""
    layers = [Input(shape=(n_features,))]
    for units in (12, 8):
        layers += [_dense(units, "glorot_uniform"), BatchNormalization(),
                   Dropout(DROPOUT)]
    return keras.Sequential(layers + [Dense(1, activation="sigmoid")])


def build_deeper(n_features: int) -> keras.Sequential:
    """Three hidden layers (32, 16, 8) with batch norm and dropout."""
    layers = [Input(shape=(n_features,))]
    for units in (32, 16, 8):
        layers += [_dense(units, "he_uniform"), BatchNormalization(),
                   Dropout(DROPOUT)]
    return keras.Sequential(layers + [Dense(1, activation="sigmoid")])


ARCHITECTURES = {
    "Simple NN (16)": build_simple,
    "Baseline NN (12-8)": build_baseline,
    "Deeper NN (32-16-8)": build_deeper,
}


def train(model: keras.Sequential, X_fit, y_fit, X_val, y_val) -> int:
    """Fit with class weights and early stopping; return epochs run."""
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(name="auc")],
    )
    history = model.fit(
        X_fit, y_fit,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight={0: 1.0, 1: (y_fit == 0).sum() / (y_fit == 1).sum()},
        callbacks=[
            EarlyStopping(monitor="val_loss", patience=EARLY_STOP_PATIENCE,
                          restore_best_weights=True),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                              patience=REDUCE_LR_PATIENCE, min_lr=1e-6),
        ],
        verbose=0,
    )
    return len(history.history["loss"])


class _KerasProba:
    """Expose predict_proba so dp.evaluate works unchanged."""

    def __init__(self, model, preprocessor):
        self.model = model
        self.preprocessor = preprocessor

    def predict_proba(self, X):
        X_t = self.preprocessor.transform(X).astype("float32")
        p = self.model(X_t, training=False).numpy().ravel()
        return np.column_stack([1 - p, p])


def run_networks() -> dict:
    """Train each architecture and evaluate on the shared hold-out set."""
    keras.utils.set_random_seed(dp.SEED)
    tf.config.experimental.enable_op_determinism()

    df = dp.mark_missing(dp.load_data())
    X_train, X_test, y_train, y_test = dp.split_data(df)
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=VAL_SIZE, stratify=y_train,
        random_state=dp.SEED,
    )
    preprocessor = dp.make_preprocessor().fit(X_fit)
    X_fit_t = preprocessor.transform(X_fit)
    X_val_t = preprocessor.transform(X_val)

    results = {}
    for name, build in ARCHITECTURES.items():
        keras.utils.set_random_seed(dp.SEED)
        model = build(len(dp.FEATURE_COLS))
        epochs = train(model, X_fit_t, y_fit.to_numpy(), X_val_t,
                       y_val.to_numpy())
        metrics = dp.evaluate(_KerasProba(model, preprocessor), X_test,
                              y_test)
        metrics.pop("y_prob")
        results[name] = {
            **{k: v if k == "confusion" else round(float(v), 6)
               for k, v in metrics.items()},
            "epochs_run": epochs,
        }
        keras.backend.clear_session()

    return {
        "split": "same 80/20 hold-out; training part split 85/15 "
                 "for early stopping",
        "n_fit": len(y_fit),
        "n_val": len(y_val),
        "n_test": len(y_test),
        "threshold": dp.THRESHOLD,
        "tensorflow": tf.__version__,
        "models": results,
    }


def main() -> None:
    summary = run_networks()
    dp.save_metrics({"deep_learning": summary})
    for name, m in summary["models"].items():
        print(f"{name:<22} hold-out ROC-AUC {m['roc_auc']:.3f}  "
              f"F1 {m['f1']:.3f}  epochs {m['epochs_run']}")


if __name__ == "__main__":
    main()
