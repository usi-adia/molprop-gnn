# Cross-Validation Results Summary

Results from 10-fold cross-validation on the molecular accumulation prediction task
using recursive neural networks on SMILES-derived molecular features.

## Regression (Accumulation Prediction)

10-fold CV on the Hergenrother accumulation dataset.

| Fold | Train RMSE | Train R² | Train r | Val RMSE | Val R² | Val r |
|------|-----------|----------|---------|----------|--------|-------|
| 1 | 225.14 | 0.740 | 0.864 | 733.32 | -0.608 | 0.303 |
| 2 | 293.62 | 0.609 | 0.786 | 263.49 | 0.323 | 0.603 |
| 3 | 254.29 | 0.707 | 0.843 | 210.89 | 0.566 | 0.762 |
| 4 | 234.61 | 0.750 | 0.870 | 234.89 | 0.462 | 0.702 |
| 5 | 204.57 | 0.810 | 0.904 | 217.45 | 0.539 | 0.750 |
| 6 | 124.00 | 0.930 | 0.965 | 207.19 | 0.581 | 0.800 |
| 7 | 286.98 | 0.627 | 0.795 | 300.80 | 0.118 | 0.573 |
| 8 | 351.39 | 0.440 | 0.666 | 258.39 | 0.349 | 0.620 |
| 9 | 241.50 | 0.736 | 0.863 | 252.29 | 0.379 | 0.674 |
| 10 | 297.15 | 0.600 | 0.781 | 327.19 | -0.044 | 0.494 |
| **Mean** | **251.33** | **0.695** | **0.834** | **300.59** | **0.267** | **0.628** |
| **Std** | **57.99** | **0.129** | **0.078** | **155.68** | **0.345** | **0.150** |

> **Key Insight:** The dramatic gap between training R² (0.695 mean) and
> validation R² (0.267 mean) demonstrates the challenge of out-of-distribution
> generalization in molecular property prediction. Fold 1 shows the most extreme
> case: training R² = 0.740 but validation R² = -0.608, indicating the model
> performs worse than a mean predictor on novel chemical scaffolds.
>
> This observation directly motivates the **applicability domain check**
> implemented in this pipeline — flagging predictions on molecules that are
> structurally dissimilar to the training set.

## Classification (Active/Inactive Accumulation)

10-fold CV on the binarized accumulation dataset.

| Fold | Train Acc | Train AUC | Val Acc | Val AUC |
|------|----------|-----------|---------|---------|
| 1 | 1.000 | 1.000 | 0.870 | 0.776 |
| 2 | 0.990 | 1.000 | 0.870 | 0.933 |
| 3 | 1.000 | 1.000 | 0.783 | 0.833 |
| 4 | 1.000 | 1.000 | 0.957 | 0.950 |
| 5 | 1.000 | 1.000 | 0.870 | 0.850 |
| 6 | 1.000 | 1.000 | 0.957 | 0.950 |
| 7 | 1.000 | 1.000 | 0.870 | 0.933 |
| 8 | 1.000 | 1.000 | 0.783 | 0.833 |
| 9 | 1.000 | 1.000 | 0.957 | 1.000 |
| 10 | 0.990 | 1.000 | 0.913 | 0.983 |
| **Mean** | **0.998** | **1.000** | **0.883** | **0.904** |

> Classification performs better than regression because the binarized target
> is more tolerant of prediction error. However, the near-perfect training
> accuracy (0.998) versus 0.883 validation accuracy still signals overfitting
> that an applicability domain check can help mitigate.

## Regression with Batch Size Tuning (b=10)

| Fold | Train RMSE | Train R² | Val RMSE | Val R² |
|------|-----------|----------|----------|--------|
| 1 | 253.32 | 0.688 | 472.57 | 0.031 |
| 2 | 233.01 | 0.734 | 495.66 | 0.035 |
| 3 | 159.18 | 0.876 | 370.02 | 0.462 |
| 4 | 189.78 | 0.824 | 474.21 | 0.117 |
| 5 | 236.10 | 0.727 | 396.81 | 0.381 |
| 6 | 260.79 | 0.667 | 431.66 | 0.268 |
| 7 | 276.08 | 0.627 | 567.19 | -0.264 |
| 8 | 282.86 | 0.608 | 440.86 | 0.237 |
| 9 | 183.33 | 0.835 | 428.48 | 0.279 |
| 10 | 219.02 | 0.765 | 418.43 | 0.312 |
| **Mean** | **229.35** | **0.735** | **449.59** | **0.186** |

> Increasing batch size to 10 improved training R² (0.735 vs 0.695) but
> further degraded validation R² (0.186 vs 0.267), confirming increased
> overfitting. This pattern is characteristic of tree models and neural
> networks on small, chemically diverse datasets.
