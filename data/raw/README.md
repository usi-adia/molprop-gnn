# Data Directory

This directory contains the datasets used for training and evaluation.

## Datasets

### `accumulation.csv`
Small-molecule accumulation measurements in Gram-negative bacteria.
Originally curated from Hergenrother et al.'s compound library with mass
spectrometry measurements. Contains SMILES strings and quantitative
accumulation values.

- **Columns:** `smiles`, `accumulation`, `standard`
- **Source:** Lab measurements (anonymized)
- **Size:** ~500 compounds

### `delaney_solubility.csv`
Delaney aqueous solubility benchmark dataset. A standard benchmark for
molecular property prediction models.

- **Columns:** `smiles`, `measured log(solubility:mol/L)`
- **Source:** Delaney, J.S. JCICS 44, 1000-1005 (2004)
- **Size:** ~1,100 compounds

## Data Format

All datasets are CSV files with at minimum:
- A `smiles` column containing valid SMILES strings
- One or more target property columns

## Privacy

All data in this directory has been anonymized. No proprietary identifiers
or unpublished experimental details are included.
