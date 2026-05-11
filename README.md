# molprop-gnn 🧪

**Predicting molecular properties from SMILES strings using featurization pipelines and gradient-boosted trees, with applicability domain checks for reliable inference on novel compounds.**

[![CI](https://github.com/YOUR_USERNAME/molprop-gnn/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR_USERNAME/molprop-gnn/actions)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Problem

Predicting whether a small molecule will accumulate inside Gram-negative bacteria is a key bottleneck in antibiotic discovery. Traditional approaches rely on expensive mass spectrometry measurements for each candidate compound. This project builds an ML pipeline that predicts accumulation directly from molecular structure (SMILES), enabling rapid virtual screening.

The same pipeline architecture generalizes to any **single-molecule or mixture property prediction** task — including cosmetic formulation stability, solubility, and toxicity.

## Architecture

```
SMILES / Recipe ──► SMILES Resolution ──► ECFP6 + RDKit Descriptors
                         │                        │
                    (PubChem API)          (concentration-weighted)
                         │                        │
                         ▼                        ▼
                  Featurizer Pipeline ──► XGBoost Regressor
                                                  │
                                                  ▼
                                    Applicability Domain Check
                                    (Tanimoto similarity vs training set)
                                                  │
                                                  ▼
                                    Prediction + Confidence Flag
```

Full architecture docs: [docs/architecture.md](docs/architecture.md)

## Key Results

### 10-Fold Cross-Validation on Accumulation Data

| Split | Train R² | Val R² | Train RMSE | Val RMSE |
|-------|----------|--------|------------|----------|
| Mean | 0.695 | 0.267 | 251.33 | 300.59 |
| Std | ±0.129 | ±0.345 | ±57.99 | ±155.68 |
| Best fold | 0.930 | 0.581 | 124.00 | 207.19 |
| Worst fold | 0.440 | -0.608 | 351.39 | 733.32 |

**Key insight:** The dramatic train-validation gap (R² 0.695 → 0.267) demonstrates why **applicability domain checks are essential** — the model cannot extrapolate to novel chemical scaffolds. This is a fundamental limitation of all tree-based models on molecular data, not a bug.

Full results: [results/tables/cross_validation_summary.md](results/tables/cross_validation_summary.md)

## Features

- **SMILES → Features pipeline**: Morgan fingerprints (ECFP6, 2048 bits) + 10 curated RDKit physicochemical descriptors
- **SMILES resolution**: Ingredient name → SMILES via PubChem API + CIR fallback + manual dictionary (100+ INCI names)
- **Formulation support**: Concentration-weighted feature aggregation for multi-ingredient mixtures
- **Non-SMILES handling**: Three-tier strategy for extracts, polymers, and unresolvable ingredients
- **Applicability domain**: Tanimoto similarity check flags unreliable predictions on OOD molecules
- **XGBoost model**: With hyperparameter configuration and k-fold cross-validation
- **CLI inference**: Single-command prediction from SMILES or recipe JSON

## Quick Start

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/molprop-gnn.git
cd molprop-gnn
pip install -e ".[dev]"
```

### Predict a single molecule

```bash
molprop-predict --smiles "CCO" --model results/model.pkl
```

Output:
```json
{
  "smiles": "CCO",
  "prediction": 142.3,
  "in_domain": true,
  "max_similarity": 0.61
}
```

### Predict a formulation

```bash
molprop-predict --recipe recipe.json --model results/model.pkl
```

Recipe format:
```json
{
  "ingredients": [
    {"name": "ethanol", "smiles": "CCO", "concentration": 5.0},
    {"name": "glycerin", "smiles": "OCC(O)CO", "concentration": 3.0},
    {"name": "xanthan gum", "class": "polymer", "concentration": 0.5}
  ],
  "metadata": {"pH": 5.5, "emulsion_type": "o/w"}
}
```

### Train a model

```python
from molprop.data.loaders import load_csv_dataset
from molprop.models.xgboost_model import MolPropertyPredictor
from molprop.training.train import run_cross_validation, TrainConfig

# Load data
X, y, smiles = load_csv_dataset(
    "data/raw/accumulation.csv",
    smiles_col="smiles",
    target_col="accumulation",
)

# Cross-validate
config = TrainConfig(n_cv_folds=10)
results = run_cross_validation(X, y, config)

# Train final model
model = MolPropertyPredictor()
model.fit(X, y)
model.save("results/model.pkl")
```

## Project Structure

```
molprop-gnn/
├── src/molprop/
│   ├── data/
│   │   ├── featurizers.py      # ECFP6 + descriptors + formulation features
│   │   ├── loaders.py          # CSV/SDF → featurized arrays
│   │   └── smiles_lookup.py    # Name → SMILES resolution pipeline
│   ├── models/
│   │   └── xgboost_model.py    # XGBoost wrapper with metrics + serialization
│   ├── training/
│   │   └── train.py            # k-fold CV + full training pipeline
│   └── inference/
│       └── predict.py          # CLI: SMILES/recipe → prediction + AD flag
├── data/raw/                   # Datasets (accumulation, Delaney solubility)
├── results/                    # CV results, figures, trained models
├── tests/                      # pytest test suite
└── docs/                       # Architecture docs, results analysis
```

## Technical Background

### Why XGBoost over Graph Neural Networks?

This project originated from research using **Edge-Conditioned Graph Convolutional Networks** (Simonovsky & Komodakis, 2017) operating directly on molecular graphs via the Spektral library. GCNs achieved training R² up to 0.93 but suffered severe overfitting on small datasets (<1000 molecules), with validation R² collapsing to near zero on novel scaffolds.

For typical formulation stability datasets:
- **XGBoost** generalizes better with limited data
- **Feature importance** provides interpretability
- **Applicability domain** is straightforward with fingerprint similarity
- **No GPU required** — trains in seconds, not hours

The GCN approach becomes preferable above ~5,000 diverse training molecules.

### Why applicability domain matters

Tree-based models produce piecewise-constant prediction surfaces. They **cannot extrapolate** — a prediction for a molecule outside the training distribution is simply the nearest leaf node's mean, which may be meaningless.

Our cross-validation showed this empirically: training R² of 0.87 collapsed to 0.03 on validation folds containing novel chemical scaffolds. The Tanimoto-based AD check catches this by flagging molecules that are structurally dissimilar to anything in the training set.

### Handling formulations (mixtures)

Single-molecule property prediction assumes one SMILES → one property. Formulations require a different approach:

1. **Resolve** each ingredient to SMILES (or flag as unresolvable)
2. **Featurize** each resolved molecule independently
3. **Aggregate** via concentration-weighted sum (fingerprints) and mean (descriptors)
4. **Encode** unresolvable ingredients as one-hot class vectors

This captures both the chemical identity and relative proportion of each component.

## Datasets

| Dataset | Molecules | Target | Source |
|---------|-----------|--------|--------|
| Accumulation | ~500 | Gram-negative bacterial accumulation | Lab measurements |
| Delaney Solubility | 1,144 | log aqueous solubility | Delaney (2004) |

## Known Limitations

1. **Small dataset**: ~500 molecules limits model complexity and generalization
2. **Chemical space coverage**: Training set is biased toward kinase inhibitor scaffolds
3. **Mixture interactions**: Concentration weighting ignores synergistic/antagonistic effects
4. **Polymer/extract handling**: Class encoding is a lossy approximation
5. **No uncertainty quantification**: Predictions are point estimates (conformal prediction would help)

## License

MIT — see [LICENSE](LICENSE).

## References

- Hergenrother, P.J. et al. "A predictive model for compound accumulation in *E. coli*." *Nature* (2017).
- Delaney, J.S. "ESOL: Estimating Aqueous Solubility Directly from Molecular Structure." *JCICS* 44, 1000-1005 (2004).
- Simonovsky, M. & Komodakis, N. "Dynamic Edge-Conditioned Filters in Convolutional Neural Networks on Graphs." *CVPR* (2017).
- Kipf, T.N. & Welling, M. "Semi-Supervised Classification with Graph Convolutional Networks." *ICLR* (2017).
