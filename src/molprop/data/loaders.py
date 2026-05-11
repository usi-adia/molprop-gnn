"""Data loading utilities for molecular property prediction datasets.

Supports loading from CSV files containing SMILES strings and target
properties, as well as SDF molecular structure files. Handles the
conversion from raw data formats to featurized arrays ready for model
training.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.model_selection import KFold, train_test_split

from molprop.data.featurizers import FeaturizerConfig, featurize_smiles

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_csv_dataset(
    filepath: str | Path,
    smiles_col: str = "smiles",
    target_col: str | list[str] = "target",
    config: Optional[FeaturizerConfig] = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[str]]:
    """Load a molecular property dataset from a CSV file.

    Reads SMILES strings and target values from a CSV, featurizes each
    molecule, and returns arrays suitable for model training. Molecules
    that fail featurization are silently dropped with a log warning.

    Args:
        filepath: Path to the CSV file.
        smiles_col: Name of the column containing SMILES strings.
        target_col: Name(s) of the column(s) containing target values.
        config: Featurization configuration.

    Returns:
        Tuple of:
            - X: Feature matrix, shape (n_samples, n_features).
            - y: Target array, shape (n_samples,) or (n_samples, n_targets).
            - smiles_list: List of successfully featurized SMILES strings.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Dataset not found: {filepath}")

    df = pd.read_csv(filepath)

    if smiles_col not in df.columns:
        raise ValueError(
            f"SMILES column '{smiles_col}' not found. "
            f"Available columns: {list(df.columns)}"
        )

    if isinstance(target_col, str):
        target_cols = [target_col]
    else:
        target_cols = target_col

    for col in target_cols:
        if col not in df.columns:
            raise ValueError(
                f"Target column '{col}' not found. "
                f"Available columns: {list(df.columns)}"
            )

    if config is None:
        config = FeaturizerConfig()

    features_list = []
    targets_list = []
    smiles_list = []
    n_failed = 0

    for _, row in df.iterrows():
        smiles = str(row[smiles_col]).strip()
        feat = featurize_smiles(smiles, config)

        if feat is None:
            n_failed += 1
            continue

        target_vals = [float(row[col]) for col in target_cols]
        features_list.append(feat)
        targets_list.append(target_vals)
        smiles_list.append(smiles)

    if n_failed > 0:
        logger.warning(
            "Failed to featurize %d/%d molecules (%.1f%%)",
            n_failed,
            len(df),
            100 * n_failed / len(df),
        )

    X = np.array(features_list, dtype=np.float64)
    y = np.array(targets_list, dtype=np.float64).squeeze()

    logger.info(
        "Loaded %d molecules: X shape=%s, y shape=%s",
        len(smiles_list),
        X.shape,
        y.shape,
    )

    return X, y, smiles_list


# ---------------------------------------------------------------------------
# Data splitting
# ---------------------------------------------------------------------------

def split_data(
    X: NDArray[np.float64],
    y: NDArray[np.float64],
    test_size: float = 0.1,
    random_state: int = 42,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Split data into train and test sets.

    Args:
        X: Feature matrix.
        y: Target array.
        test_size: Fraction of data for testing.
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def get_cv_splits(
    X: NDArray[np.float64],
    y: NDArray[np.float64],
    n_splits: int = 10,
    random_state: int = 42,
) -> list[tuple[NDArray[np.int64], NDArray[np.int64]]]:
    """Generate k-fold cross-validation split indices.

    Args:
        X: Feature matrix (used only for shape).
        y: Target array (used only for shape).
        n_splits: Number of CV folds.
        random_state: Random seed for reproducibility.

    Returns:
        List of (train_indices, val_indices) tuples.
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return list(kf.split(X, y))


# ---------------------------------------------------------------------------
# Built-in datasets
# ---------------------------------------------------------------------------

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "raw"


def load_accumulation_dataset(
    config: Optional[FeaturizerConfig] = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[str]]:
    """Load the small-molecule accumulation dataset.

    This dataset contains SMILES strings and measured accumulation values
    for compounds tested against Gram-negative bacteria. Originally derived
    from Hergenrother et al.'s compound library with 297 molecular
    descriptors and mass spectrometry measurements.

    Args:
        config: Featurization configuration.

    Returns:
        Tuple of (X, y, smiles_list).
    """
    filepath = DATA_DIR / "accumulation.csv"
    return load_csv_dataset(
        filepath,
        smiles_col="smiles",
        target_col="accumulation",
        config=config,
    )


def load_solubility_dataset(
    config: Optional[FeaturizerConfig] = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[str]]:
    """Load the Delaney aqueous solubility dataset.

    A standard benchmark for molecular property prediction containing
    ~1,100 compounds with measured log aqueous solubility values.

    Reference:
        Delaney, J.S. "ESOL: Estimating Aqueous Solubility Directly from
        Molecular Structure." J. Chem. Inf. Comput. Sci. 44, 1000-1005 (2004).

    Args:
        config: Featurization configuration.

    Returns:
        Tuple of (X, y, smiles_list).
    """
    filepath = DATA_DIR / "delaney_solubility.csv"
    return load_csv_dataset(
        filepath,
        smiles_col="smiles",
        target_col="measured log(solubility:mol/L)",
        config=config,
    )
