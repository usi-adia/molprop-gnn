"""Training pipeline with cross-validation and hyperparameter tuning.

Orchestrates the end-to-end training workflow:
    1. Load and featurize data
    2. Run k-fold cross-validation
    3. Report per-fold and aggregate metrics
    4. Train final model on full data
    5. Save model and results

Originally developed for 10-fold CV on Hergenrother accumulation data,
where we observed training R² of 0.87 collapsing to 0.03 on validation
folds when chemical space coverage was sparse — a key insight that
motivated the applicability domain check in the inference pipeline.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from molprop.data.featurizers import FeaturizerConfig
from molprop.data.loaders import get_cv_splits, load_csv_dataset
from molprop.models.xgboost_model import MolPropertyPredictor, XGBoostConfig

logger = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    """Configuration for the training pipeline.

    Attributes:
        data_path: Path to the CSV dataset.
        smiles_col: Column name for SMILES strings.
        target_col: Column name for target values.
        n_cv_folds: Number of cross-validation folds.
        output_dir: Directory for saving results.
        featurizer: Featurization configuration.
        model: XGBoost model configuration.
    """

    data_path: str = ""
    smiles_col: str = "smiles"
    target_col: str = "target"
    n_cv_folds: int = 10
    output_dir: str = "results"
    featurizer: FeaturizerConfig = None  # type: ignore[assignment]
    model: XGBoostConfig = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.featurizer is None:
            self.featurizer = FeaturizerConfig()
        if self.model is None:
            self.model = XGBoostConfig()


def run_cross_validation(
    X: NDArray[np.float64],
    y: NDArray[np.float64],
    config: TrainConfig,
) -> dict:
    """Run k-fold cross-validation and report metrics.

    Args:
        X: Feature matrix, shape (n_samples, n_features).
        y: Target array, shape (n_samples,).
        config: Training configuration.

    Returns:
        Dictionary with per-fold and aggregate metrics.
    """
    splits = get_cv_splits(X, y, n_splits=config.n_cv_folds)

    train_metrics_all = []
    val_metrics_all = []

    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        model = MolPropertyPredictor(config.model)
        train_metrics = model.fit(X_train, y_train, X_val, y_val)
        val_metrics = model.evaluate(X_val, y_val)

        train_metrics_all.append(train_metrics)
        val_metrics_all.append(val_metrics)

        logger.info(
            "Fold %d/%d — Train RMSE: %.4f, R²: %.4f | "
            "Val RMSE: %.4f, R²: %.4f",
            fold_idx + 1,
            config.n_cv_folds,
            train_metrics["rmse"],
            train_metrics["r2"],
            val_metrics["rmse"],
            val_metrics["r2"],
        )

    # Aggregate metrics
    results = {
        "n_folds": config.n_cv_folds,
        "n_samples": len(y),
        "n_features": X.shape[1],
        "per_fold": {
            "train": train_metrics_all,
            "validation": val_metrics_all,
        },
        "aggregate": {
            "train": _aggregate_metrics(train_metrics_all),
            "validation": _aggregate_metrics(val_metrics_all),
        },
    }

    _print_summary(results)
    return results


def train_final_model(
    X: NDArray[np.float64],
    y: NDArray[np.float64],
    config: TrainConfig,
    output_dir: Optional[str | Path] = None,
) -> MolPropertyPredictor:
    """Train the final model on the full dataset and save it.

    Args:
        X: Full feature matrix.
        y: Full target array.
        config: Training configuration.
        output_dir: Directory to save the model. Uses config.output_dir if None.

    Returns:
        Fitted MolPropertyPredictor.
    """
    output_dir = Path(output_dir or config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = MolPropertyPredictor(config.model)
    metrics = model.fit(X, y)

    # Save model
    model_path = output_dir / "model.pkl"
    model.save(model_path)

    # Save training config and metrics
    results = {
        "config": {
            "n_samples": len(y),
            "n_features": X.shape[1],
            "n_cv_folds": config.n_cv_folds,
            "model": config.model.__dict__,
            "featurizer": config.featurizer.__dict__,
        },
        "final_training_metrics": metrics,
    }

    results_path = output_dir / "training_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    logger.info("Final model saved to %s", model_path)
    logger.info("Training results saved to %s", results_path)

    return model


def run_full_pipeline(config: TrainConfig) -> None:
    """Run the complete training pipeline.

    1. Load and featurize data
    2. Run cross-validation
    3. Train final model on full data
    4. Save everything

    Args:
        config: Training configuration.
    """
    logger.info("Loading data from %s", config.data_path)
    X, y, smiles = load_csv_dataset(
        config.data_path,
        smiles_col=config.smiles_col,
        target_col=config.target_col,
        config=config.featurizer,
    )

    logger.info("Running %d-fold cross-validation...", config.n_cv_folds)
    cv_results = run_cross_validation(X, y, config)

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cv_path = output_dir / "cv_results.json"
    with open(cv_path, "w") as f:
        json.dump(cv_results, f, indent=2, default=str)

    logger.info("Training final model on full dataset...")
    train_final_model(X, y, config, output_dir)

    logger.info("Pipeline complete. Results saved to %s", output_dir)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _aggregate_metrics(metrics_list: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Compute mean and std of metrics across folds."""
    keys = metrics_list[0].keys()
    agg = {}
    for key in keys:
        values = [m[key] for m in metrics_list]
        agg[key] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }
    return agg


def _print_summary(results: dict) -> None:
    """Print a formatted summary of cross-validation results."""
    agg = results["aggregate"]

    print("\n" + "=" * 70)
    print(f"  Cross-Validation Summary ({results['n_folds']} folds, "
          f"{results['n_samples']} samples, {results['n_features']} features)")
    print("=" * 70)

    print(f"\n  {'Metric':<12} {'Train (mean±std)':<24} {'Val (mean±std)':<24}")
    print(f"  {'-'*12} {'-'*24} {'-'*24}")

    for metric in ["rmse", "r2", "pearson_r", "mae"]:
        t = agg["train"][metric]
        v = agg["validation"][metric]
        print(
            f"  {metric.upper():<12} "
            f"{t['mean']:>8.4f} ± {t['std']:<8.4f}   "
            f"{v['mean']:>8.4f} ± {v['std']:<8.4f}"
        )

    print("=" * 70 + "\n")
