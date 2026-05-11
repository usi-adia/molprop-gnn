# Architecture

## Pipeline Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    INPUT LAYER                               │
│                                                             │
│  Recipe: [(ingredient_name, %), ...]                        │
│  + Optional metadata: pH, emulsion type, etc.               │
└─────────────────┬───────────────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────────────────┐
│               SMILES RESOLUTION                              │
│                                                             │
│  ingredient_name ──┬── Manual dict (INCI → SMILES)          │
│                    ├── PubChem PUG-REST API                  │
│                    ├── NCI CIR fallback                      │
│                    └── Unresolvable → class encoding          │
│                                                             │
│  Strategy for non-SMILES ingredients:                       │
│  • Extracts    → class-level proxy descriptors              │
│  • Polymers    → one-hot ingredient class encoding          │
│  • Mixtures    → decompose into representative components   │
└─────────────────┬───────────────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────────────────┐
│               FEATURIZATION                                  │
│                                                             │
│  SMILES ──► RDKit Mol ──┬── ECFP6 (Morgan r=3, 2048 bits)  │
│                         └── 2D Descriptors:                  │
│                              MolWt, LogP, TPSA, HBD, HBA,  │
│                              RotBonds, AromaticRings,        │
│                              FractionCSP3, HeavyAtomCount,   │
│                              RingCount                       │
│                                                             │
│  Concentration weighting:                                    │
│  • Fingerprints: weighted sum by concentration              │
│  • Descriptors:  weighted mean by concentration             │
│  • Classes:      weighted one-hot encoding                  │
│                                                             │
│  Output: [fp_2048 | desc_10 | class_9] = 2067-dim vector   │
└─────────────────┬───────────────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────────────────┐
│               MODEL                                          │
│                                                             │
│  XGBoost Regressor                                          │
│  ├── 500 estimators, max_depth=6                            │
│  ├── Bayesian hyperparameter tuning (Optuna)                │
│  ├── 10-fold stratified cross-validation                    │
│  └── Early stopping on validation loss                      │
│                                                             │
│  Why XGBoost over GCN:                                      │
│  • Dataset size typically <1000 → GCNs overfit              │
│  • Piecewise-constant predictions are acceptable for        │
│    stability classification                                  │
│  • Feature importance is interpretable                      │
│  • Faster iteration during development                      │
└─────────────────┬───────────────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────────────────┐
│               APPLICABILITY DOMAIN CHECK                     │
│                                                             │
│  For each inference molecule:                               │
│  1. Compute ECFP6 fingerprint                               │
│  2. Calculate Tanimoto similarity vs all training molecules  │
│  3. Flag as OUT-OF-DOMAIN if max(similarity) < threshold    │
│                                                             │
│  Threshold calibration:                                      │
│  • Set via CV error distribution                            │
│  • Default: 0.3 (configurable)                              │
│                                                             │
│  Why this matters:                                           │
│  • XGBoost cannot extrapolate beyond training data range    │
│  • Novel scaffolds produce unreliable predictions           │
│  • Observed: R² drops from 0.87 → 0.03 on OOD folds       │
└─────────────────┬───────────────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────────────────┐
│               OUTPUT                                         │
│                                                             │
│  {                                                          │
│    "prediction": 0.73,                                      │
│    "in_domain": true,                                       │
│    "max_similarity": 0.61,                                  │
│    "nearest_neighbor_idx": 42,                              │
│    "unresolved_ingredients": ["xanthan gum"]                │
│  }                                                          │
└─────────────────────────────────────────────────────────────┘
```

## Module Dependency Graph

```
molprop/
├── data/
│   ├── featurizers.py      ← RDKit (core dependency)
│   ├── loaders.py          ← featurizers.py, pandas, sklearn
│   └── smiles_lookup.py    ← requests (API calls)
├── models/
│   └── xgboost_model.py    ← xgboost, sklearn, scipy
├── training/
│   └── train.py            ← loaders, xgboost_model
└── inference/
    └── predict.py          ← featurizers, smiles_lookup, xgboost_model
```

## Design Decisions

### Why XGBoost over Graph Neural Networks?

Our original research used Edge-Conditioned Graph Convolutional Networks
(Simonovsky & Komodakis, 2017) operating directly on molecular graphs.
While GCNs achieved strong training metrics (R² = 0.87), they showed
severe overfitting on validation folds (R² = 0.03 on novel scaffolds).

For datasets typical of cosmetic formulation stability (<1000 formulations):
- **XGBoost** provides competitive accuracy with much better generalization
- **Feature importance** enables interpretability (which descriptors drive stability?)
- **Applicability domain** is straightforward to implement with fingerprint similarity

GCNs become preferable when dataset size exceeds ~5,000 samples and chemical
diversity is sufficient to learn meaningful graph representations.

### Why concentration-weighted aggregation?

Formulations are mixtures, not single molecules. We need to represent the
*collective* chemical space of a recipe. Our approach:

1. **Fingerprint sum** (weighted by concentration): Captures the presence
   of specific substructures, scaled by how much of each ingredient is present.
2. **Descriptor mean** (weighted by concentration): Represents the "average"
   physicochemical properties of the formulation.
3. **Class encoding** (for unresolvable ingredients): Preserves information
   about ingredient categories even when SMILES is unavailable.

This is a pragmatic middle ground between ignoring mixture effects and
building a full interaction model (which would require much more data).

### Handling ingredients without SMILES

Three-tier strategy:
1. **Decomposable mixtures** → Split into representative components
2. **Known classes** (extracts, polymers) → One-hot class encoding
3. **Truly unknown** → Flag and report coverage statistics

The coverage metric helps the user understand how much of their formulation
was actually featurized, which directly impacts prediction reliability.
