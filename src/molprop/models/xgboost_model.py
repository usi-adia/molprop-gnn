"""XGBoost baseline model for molecular property prediction.

Provides a simple but effective baseline using concentration-weighted
molecular fingerprints and descriptors as features with XGBoost for
regression or classification. This is the recommended starting point
for formulation stability prediction tasks where dataset size is limited.

This module was originally developed for predicting small-molecule
accumulation in Gram-negative bacteria from molecular structure, where
Edge-Conditioned GCNs showed strong training performance but poor OOD
generalization — motivating the switch to gradient-boosted trees with
explicit applicability domain checks.
"""

from __future__ import annotations

import json
import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import pearsonr
from xgboost import XGBRegressor, XGBClassifier

logger = logging.getLogger(__name__)


@dataclass
class XGBoostConfig:
    """Configuration for XGBoost model.

    Attributes:
        task: "regression" or "classification".
        n_estimators: Number of boosting rounds.
        max_depth: Maximum tree depth.
        learning_rate: Boosting learning rate (eta).
        subsample: Subsample ratio of the training instance.
        colsample_bytree: Subsample ratio of columns per tree.
        reg_alpha: L1 regularization term on weights.
        reg_lambda: L2 regularization term on weights.
        random_state: Random seed for reproducibility.
    """

    task: str = "regression"
    n_estimators: int = 500
    max_depth: int = 6
    learning_rate: float = 0.1
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_alpha: float = 0.0
    reg_lambda: float = 1.0
    random_state: int = 42
    early_stopping_rounds: int = 50

    def to_xgb_params(self) -> dict[str, Any]:
        """Convert to XGBoost parameter dictionary."""
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "reg_alpha": self.reg_alpha,
            "reg_lambda": self.reg_lambda,
            "random_state": self.random_state,
        }


class MolPropertyPredictor:
    """XGBoost-based molecular property predictor.

    Wraps XGBoost with domain-specific utilities for molecular property
    prediction, including model serialization, feature importance
    analysis, and integration with the applicability domain checker.

    Example::

        from molprop.models.xgboost_model import MolPropertyPredictor, XGBoostConfig
        from molprop.data.loaders import load_solubility_dataset

        X, y, smiles = load_solubility_dataset()
        model = MolPropertyPredictor(XGBoostConfig(task="regression"))
        model.fit(X, y)
        predictions = model.predict(X)
    """

    def __init__(self, config: Optional[XGBoostConfig] = None) -> None:
        """Initialize the predictor.

        Args:
            config: Model configuration. Uses defaults if None.
        """
        self.config = config or XGBoostConfig()
        self.model: XGBRegressor | XGBClassifier | None = None
        self._is_fitted = False

    def fit(
        self,
        X_train: NDArray[np.float64],
        y_train: NDArray[np.float64],
        X_val: Optional[NDArray[np.float64]] = None,
        y_val: Optional[NDArray[np.float64]] = None,
    ) -> dict[str, float]:
        """Train the model.

        Args:
            X_train: Training features, shape (n_train, n_features).
            y_train: Training targets, shape (n_train,).
            X_val: Optional validation features for early stopping.
            y_val: Optional validation targets.

        Returns:
            Dictionary of training metrics.
        """
        params = self.config.to_xgb_params()

        if self.config.task == "regression":
            self.model = XGBRegressor(**params)
        else:
            self.model = XGBClassifier(**params)

        fit_kwargs: dict[str, Any] = {}
        if X_val is not None and y_val is not None:
            fit_kwargs["eval_set"] = [(X_val, y_val)]
            fit_kwargs["verbose"] = False

        self.model.fit(X_train, y_train, **fit_kwargs)
        self._is_fitted = True

        # Compute training metrics
        y_pred = self.model.predict(X_train)
        metrics = self._compute_metrics(y_train, y_pred)

        logger.info(
            "Training complete: RMSE=%.4f, R²=%.4f, r=%.4f",
            metrics["rmse"],
            metrics["r2"],
            metrics["pearson_r"],
        )

        return metrics

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """Generate predictions.

        Args:
            X: Feature matrix, shape (n_samples, n_features).

        Returns:
            Predictions, shape (n_samples,).

        Raises:
            RuntimeError: If model has not been fitted.
        """
        if not self._is_fitted or self.model is None:
            raise RuntimeError("Model must be fitted before prediction.")
        return self.model.predict(X)

    def evaluate(
        self,
        X: NDArray[np.float64],
        y: NDArray[np.float64],
    ) -> dict[str, float]:
        """Evaluate model on a test set.

        Args:
            X: Test features.
            y: Test targets.

        Returns:
            Dictionary of evaluation metrics.
        """
        y_pred = self.predict(X)
        metrics = self._compute_metrics(y, y_pred)

        logger.info(
            "Evaluation: RMSE=%.4f, R²=%.4f, r=%.4f",
            metrics["rmse"],
            metrics["r2"],
            metrics["pearson_r"],
        )

        return metrics

    def get_feature_importance(
        self,
        feature_names: Optional[list[str]] = None,
        top_n: int = 20,
    ) -> list[tuple[str, float]]:
        """Get feature importance scores.

        Args:
            feature_names: Names of features. If None, uses indices.
            top_n: Number of top features to return.

        Returns:
            List of (feature_name, importance) tuples, sorted by importance.
        """
        if not self._is_fitted or self.model is None:
            raise RuntimeError("Model must be fitted first.")

        importances = self.model.feature_importances_
        if feature_names is None:
            feature_names = [f"f_{i}" for i in range(len(importances))]

        pairs = list(zip(feature_names, importances))
        pairs.sort(key=lambda x: x[1], reverse=True)
        return pairs[:top_n]

    def save(self, filepath: str | Path) -> None:
        """Save the fitted model to disk.

        Args:
            filepath: Path for the saved model (.pkl).
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "wb") as f:
            pickle.dump({"model": self.model, "config": self.config}, f)
        logger.info("Model saved to %s", filepath)

    @classmethod
    def load(cls, filepath: str | Path) -> "MolPropertyPredictor":
        """Load a fitted model from disk.

        Args:
            filepath: Path to the saved model (.pkl).

        Returns:
            Loaded MolPropertyPredictor instance.
        """
        filepath = Path(filepath)
        with open(filepath, "rb") as f:
            data = pickle.load(f)

        instance = cls(config=data["config"])
        instance.model = data["model"]
        instance._is_fitted = True
        return instance

    @staticmethod
    def _compute_metrics(
        y_true: NDArray[np.float64],
        y_pred: NDArray[np.float64],
    ) -> dict[str, float]:
        """Compute regression metrics.

        Args:
            y_true: Ground truth values.
            y_pred: Predicted values.

        Returns:
            Dictionary with RMSE, R², MAE, Pearson r.
        """
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        r2 = float(r2_score(y_true, y_pred))
        mae = float(np.mean(np.abs(y_true - y_pred)))
        r, _ = pearsonr(y_true, y_pred)

        return {
            "rmse": rmse,
            "r2": r2,
            "mae": mae,
            "pearson_r": float(r),
        }
