"""Molecular featurization pipeline.

Converts SMILES strings into numerical feature representations using RDKit.
Supports Morgan fingerprints (ECFP), physicochemical descriptors, and
concentration-weighted aggregation for mixture/formulation inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from numpy.typing import NDArray
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class FeaturizerConfig:
    """Configuration for molecular featurization.

    Attributes:
        fp_radius: Radius for Morgan fingerprint (3 = ECFP6).
        fp_nbits: Number of bits in the fingerprint vector.
        use_descriptors: Whether to compute RDKit 2D descriptors.
        descriptor_names: Specific descriptors to compute. If None, uses a
            curated default set of physicochemical descriptors.
    """

    fp_radius: int = 3
    fp_nbits: int = 2048
    use_descriptors: bool = True
    descriptor_names: Optional[list[str]] = None

    def __post_init__(self) -> None:
        if self.descriptor_names is None:
            self.descriptor_names = [
                "MolWt",
                "MolLogP",
                "TPSA",
                "NumHDonors",
                "NumHAcceptors",
                "NumRotatableBonds",
                "NumAromaticRings",
                "FractionCSP3",
                "HeavyAtomCount",
                "RingCount",
            ]


# ---------------------------------------------------------------------------
# Core featurization
# ---------------------------------------------------------------------------

def smiles_to_mol(smiles: str) -> Optional[Chem.Mol]:
    """Parse a SMILES string into an RDKit Mol object.

    Args:
        smiles: SMILES string to parse.

    Returns:
        RDKit Mol object, or None if parsing fails.
    """
    if not smiles or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    return mol


def compute_morgan_fingerprint(
    mol: Chem.Mol,
    radius: int = 3,
    n_bits: int = 2048,
) -> NDArray[np.float64]:
    """Compute Morgan (ECFP) fingerprint as a numpy array.

    Args:
        mol: RDKit Mol object.
        radius: Fingerprint radius. Radius 3 corresponds to ECFP6.
        n_bits: Length of the bit vector.

    Returns:
        Binary fingerprint vector of shape (n_bits,).
    """
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    arr = np.zeros(n_bits, dtype=np.float64)
    Chem.DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def compute_descriptors(
    mol: Chem.Mol,
    descriptor_names: list[str],
) -> NDArray[np.float64]:
    """Compute selected RDKit 2D molecular descriptors.

    Args:
        mol: RDKit Mol object.
        descriptor_names: Names of descriptors to compute (must be valid
            RDKit descriptor names from ``Descriptors.descList``).

    Returns:
        Array of descriptor values of shape (len(descriptor_names),).
    """
    desc_dict = {name: func for name, func in Descriptors.descList}
    values = []
    for name in descriptor_names:
        if name in desc_dict:
            try:
                val = desc_dict[name](mol)
                values.append(float(val) if val is not None else 0.0)
            except Exception:
                values.append(0.0)
        else:
            raise ValueError(f"Unknown descriptor: {name}")
    return np.array(values, dtype=np.float64)


def featurize_smiles(
    smiles: str,
    config: Optional[FeaturizerConfig] = None,
) -> Optional[NDArray[np.float64]]:
    """Convert a single SMILES string to a feature vector.

    Computes Morgan fingerprint (ECFP6 by default) and optionally appends
    RDKit 2D physicochemical descriptors.

    Args:
        smiles: SMILES string.
        config: Featurization configuration. Uses defaults if None.

    Returns:
        Feature vector of shape (fp_nbits + n_descriptors,), or None if
        SMILES parsing fails.
    """
    if config is None:
        config = FeaturizerConfig()

    mol = smiles_to_mol(smiles)
    if mol is None:
        return None

    fp = compute_morgan_fingerprint(mol, config.fp_radius, config.fp_nbits)

    if config.use_descriptors and config.descriptor_names:
        desc = compute_descriptors(mol, config.descriptor_names)
        return np.concatenate([fp, desc])

    return fp


# ---------------------------------------------------------------------------
# Formulation / mixture featurization
# ---------------------------------------------------------------------------

@dataclass
class FormulationIngredient:
    """A single ingredient in a formulation recipe.

    Attributes:
        name: Ingredient name (e.g., INCI name).
        smiles: SMILES string (may be None for unresolvable ingredients).
        concentration: Weight percentage in the formulation (0–100).
        ingredient_class: Category for ingredients without SMILES
            (e.g., "extract", "polymer", "mixture").
    """

    name: str
    smiles: Optional[str] = None
    concentration: float = 0.0
    ingredient_class: Optional[str] = None


# Known ingredient classes for ingredients without single SMILES
INGREDIENT_CLASSES = [
    "surfactant",
    "emulsifier",
    "preservative",
    "extract",
    "polymer",
    "mixture",
    "fragrance",
    "colorant",
    "unknown",
]


def featurize_formulation(
    ingredients: list[FormulationIngredient],
    config: Optional[FeaturizerConfig] = None,
) -> NDArray[np.float64]:
    """Compute a concentration-weighted feature vector for a formulation.

    For ingredients with valid SMILES, computes molecular features and
    weights them by concentration. For ingredients without SMILES (extracts,
    polymers, mixtures), encodes the ingredient class as a one-hot vector.

    The final feature vector is:
        [weighted_sum(fingerprints) | weighted_mean(descriptors) | class_encoding]

    Args:
        ingredients: List of formulation ingredients with concentrations.
        config: Featurization configuration.

    Returns:
        Formulation feature vector.
    """
    if config is None:
        config = FeaturizerConfig()

    n_classes = len(INGREDIENT_CLASSES)
    fp_dim = config.fp_nbits
    desc_dim = len(config.descriptor_names) if config.use_descriptors else 0

    # Accumulate weighted features
    weighted_fp = np.zeros(fp_dim, dtype=np.float64)
    weighted_desc = np.zeros(desc_dim, dtype=np.float64)
    class_encoding = np.zeros(n_classes, dtype=np.float64)
    total_resolved_weight = 0.0

    for ing in ingredients:
        w = ing.concentration / 100.0  # Normalize to 0–1

        if ing.smiles is not None:
            features = featurize_smiles(ing.smiles, config)
            if features is not None:
                weighted_fp += w * features[:fp_dim]
                if desc_dim > 0:
                    weighted_desc += w * features[fp_dim:]
                total_resolved_weight += w
                continue

        # Unresolvable ingredient — encode class
        cls = ing.ingredient_class or "unknown"
        if cls in INGREDIENT_CLASSES:
            class_encoding[INGREDIENT_CLASSES.index(cls)] += w

    # Normalize descriptors by resolved weight (avoid division by zero)
    if total_resolved_weight > 0:
        weighted_desc /= total_resolved_weight

    return np.concatenate([weighted_fp, weighted_desc, class_encoding])


# ---------------------------------------------------------------------------
# Applicability domain
# ---------------------------------------------------------------------------

def compute_tanimoto_similarity(
    fp_query: NDArray[np.float64],
    fp_training_set: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute Tanimoto similarity between a query and a training set.

    Args:
        fp_query: Query fingerprint, shape (n_bits,).
        fp_training_set: Training set fingerprints, shape (n_train, n_bits).

    Returns:
        Array of Tanimoto similarities, shape (n_train,).
    """
    # Tanimoto for binary vectors: |A ∩ B| / |A ∪ B|
    query = fp_query.reshape(1, -1)
    intersection = np.dot(fp_training_set, query.T).flatten()
    query_bits = np.sum(fp_query)
    train_bits = np.sum(fp_training_set, axis=1)
    union = query_bits + train_bits - intersection

    # Avoid division by zero for all-zero vectors
    similarities = np.where(union > 0, intersection / union, 0.0)
    return similarities


def check_applicability_domain(
    fp_query: NDArray[np.float64],
    fp_training_set: NDArray[np.float64],
    threshold: float = 0.3,
) -> dict:
    """Check whether a molecule falls within the applicability domain.

    Uses Tanimoto similarity against the training set fingerprints.
    A molecule is considered "in domain" if its maximum similarity to
    any training molecule exceeds the threshold.

    Args:
        fp_query: Query fingerprint, shape (n_bits,).
        fp_training_set: Training set fingerprints, shape (n_train, n_bits).
        threshold: Minimum Tanimoto similarity for domain membership.

    Returns:
        Dictionary with:
            - ``in_domain``: Whether the molecule is in domain.
            - ``max_similarity``: Maximum Tanimoto similarity found.
            - ``mean_similarity``: Mean similarity to training set.
            - ``nearest_neighbor_idx``: Index of the most similar training molecule.
    """
    similarities = compute_tanimoto_similarity(fp_query, fp_training_set)

    max_sim = float(np.max(similarities))
    max_idx = int(np.argmax(similarities))
    mean_sim = float(np.mean(similarities))

    return {
        "in_domain": max_sim >= threshold,
        "max_similarity": max_sim,
        "mean_similarity": mean_sim,
        "nearest_neighbor_idx": max_idx,
    }
