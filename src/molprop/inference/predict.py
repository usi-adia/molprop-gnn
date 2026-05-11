"""CLI inference script for molecular property prediction.

Takes a recipe (list of ingredients with SMILES and concentrations) or
a single SMILES string and returns a property prediction with an
applicability domain flag.

Usage::

    # Single molecule
    molprop-predict --smiles "CCO" --model results/model.pkl

    # Formulation recipe from JSON
    molprop-predict --recipe recipe.json --model results/model.pkl

    # Recipe JSON format:
    # {
    #   "ingredients": [
    #     {"name": "ethanol", "smiles": "CCO", "concentration": 5.0},
    #     {"name": "glycerin", "smiles": "OCC(O)CO", "concentration": 3.0}
    #   ],
    #   "metadata": {"pH": 5.5, "emulsion_type": "o/w"}
    # }
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np

from molprop.data.featurizers import (
    FeaturizerConfig,
    FormulationIngredient,
    check_applicability_domain,
    featurize_formulation,
    featurize_smiles,
)
from molprop.data.smiles_lookup import resolve_name_to_smiles
from molprop.models.xgboost_model import MolPropertyPredictor

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def predict_single(
    smiles: str,
    model: MolPropertyPredictor,
    training_fps: Optional[np.ndarray] = None,
    config: Optional[FeaturizerConfig] = None,
) -> dict:
    """Predict property for a single molecule.

    Args:
        smiles: SMILES string.
        model: Fitted model.
        training_fps: Training set fingerprints for AD check.
        config: Featurization config.

    Returns:
        Prediction result dictionary.
    """
    config = config or FeaturizerConfig()
    features = featurize_smiles(smiles, config)

    if features is None:
        return {
            "smiles": smiles,
            "prediction": None,
            "error": "Failed to parse SMILES",
            "in_domain": False,
        }

    prediction = float(model.predict(features.reshape(1, -1))[0])

    result: dict = {
        "smiles": smiles,
        "prediction": prediction,
    }

    # Applicability domain check
    if training_fps is not None:
        fp = features[: config.fp_nbits]
        ad = check_applicability_domain(fp, training_fps)
        result["in_domain"] = ad["in_domain"]
        result["max_similarity"] = ad["max_similarity"]
        result["nearest_neighbor_idx"] = ad["nearest_neighbor_idx"]
    else:
        result["in_domain"] = None
        result["ad_note"] = "No training fingerprints provided for AD check"

    return result


def predict_formulation(
    recipe_path: str | Path,
    model: MolPropertyPredictor,
    training_fps: Optional[np.ndarray] = None,
    config: Optional[FeaturizerConfig] = None,
) -> dict:
    """Predict property for a formulation recipe.

    Args:
        recipe_path: Path to the recipe JSON file.
        model: Fitted model.
        training_fps: Training set fingerprints for AD check.
        config: Featurization config.

    Returns:
        Prediction result dictionary.
    """
    config = config or FeaturizerConfig()

    with open(recipe_path) as f:
        recipe = json.load(f)

    ingredients = []
    resolved_count = 0
    unresolved = []

    for item in recipe.get("ingredients", []):
        name = item.get("name", "")
        smiles = item.get("smiles")
        concentration = item.get("concentration", 0.0)
        ing_class = item.get("class")

        # Resolve SMILES if not provided
        if smiles is None:
            smiles, source = resolve_name_to_smiles(name, use_api=True)
            if smiles:
                resolved_count += 1
            else:
                unresolved.append(name)

        ingredients.append(
            FormulationIngredient(
                name=name,
                smiles=smiles,
                concentration=concentration,
                ingredient_class=ing_class,
            )
        )

    features = featurize_formulation(ingredients, config)
    prediction = float(model.predict(features.reshape(1, -1))[0])

    result: dict = {
        "prediction": prediction,
        "n_ingredients": len(ingredients),
        "n_resolved": len(ingredients) - len(unresolved),
        "unresolved_ingredients": unresolved,
        "metadata": recipe.get("metadata", {}),
    }

    if training_fps is not None:
        fp = features[: config.fp_nbits]
        ad = check_applicability_domain(fp, training_fps)
        result["in_domain"] = ad["in_domain"]
        result["max_similarity"] = ad["max_similarity"]

    return result


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Predict molecular properties from SMILES or formulation recipes.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--smiles", type=str, help="SMILES string for single molecule")
    group.add_argument("--recipe", type=str, help="Path to recipe JSON file")

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to the trained model (.pkl)",
    )
    parser.add_argument(
        "--training-fps",
        type=str,
        default=None,
        help="Path to training fingerprints (.npy) for AD check",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save results as JSON (prints to stdout if not specified)",
    )

    args = parser.parse_args()

    # Load model
    model = MolPropertyPredictor.load(args.model)
    logger.info("Loaded model from %s", args.model)

    # Load training fingerprints if provided
    training_fps = None
    if args.training_fps:
        training_fps = np.load(args.training_fps)
        logger.info(
            "Loaded %d training fingerprints for AD check", len(training_fps)
        )

    # Run prediction
    if args.smiles:
        result = predict_single(args.smiles, model, training_fps)
    else:
        result = predict_formulation(args.recipe, model, training_fps)

    # Output
    output_json = json.dumps(result, indent=2, default=str)

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            f.write(output_json)
        logger.info("Results saved to %s", args.output)
    else:
        print(output_json)


if __name__ == "__main__":
    main()
