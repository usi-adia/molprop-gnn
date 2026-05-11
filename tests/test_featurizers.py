"""Tests for molecular featurization pipeline."""

import numpy as np
import pytest

from molprop.data.featurizers import (
    FeaturizerConfig,
    FormulationIngredient,
    check_applicability_domain,
    compute_morgan_fingerprint,
    compute_tanimoto_similarity,
    featurize_formulation,
    featurize_smiles,
    smiles_to_mol,
)


class TestSmilesToMol:
    """Test SMILES parsing."""

    def test_valid_smiles(self) -> None:
        mol = smiles_to_mol("CCO")
        assert mol is not None

    def test_invalid_smiles(self) -> None:
        mol = smiles_to_mol("INVALID_SMILES_STRING")
        assert mol is None

    def test_empty_smiles(self) -> None:
        mol = smiles_to_mol("")
        assert mol is None

    def test_complex_smiles(self) -> None:
        # Caffeine
        mol = smiles_to_mol("Cn1c(=O)c2c(ncn2C)n(C)c1=O")
        assert mol is not None

    def test_smiles_with_stereo(self) -> None:
        # L-alanine
        mol = smiles_to_mol("[C@@H](N)(C)C(=O)O")
        assert mol is not None


class TestMorganFingerprint:
    """Test Morgan fingerprint computation."""

    def test_output_shape(self) -> None:
        mol = smiles_to_mol("CCO")
        fp = compute_morgan_fingerprint(mol, radius=3, n_bits=2048)
        assert fp.shape == (2048,)

    def test_binary_values(self) -> None:
        mol = smiles_to_mol("CCO")
        fp = compute_morgan_fingerprint(mol)
        assert set(np.unique(fp)).issubset({0.0, 1.0})

    def test_different_molecules_differ(self) -> None:
        fp1 = compute_morgan_fingerprint(smiles_to_mol("CCO"))
        fp2 = compute_morgan_fingerprint(smiles_to_mol("c1ccccc1"))
        assert not np.array_equal(fp1, fp2)

    def test_same_molecule_same_fp(self) -> None:
        fp1 = compute_morgan_fingerprint(smiles_to_mol("CCO"))
        fp2 = compute_morgan_fingerprint(smiles_to_mol("OCC"))
        assert np.array_equal(fp1, fp2)

    def test_custom_bits(self) -> None:
        mol = smiles_to_mol("CCO")
        fp = compute_morgan_fingerprint(mol, n_bits=1024)
        assert fp.shape == (1024,)


class TestFeaturizeSmiles:
    """Test full SMILES featurization."""

    def test_default_config_shape(self) -> None:
        config = FeaturizerConfig()
        feat = featurize_smiles("CCO", config)
        assert feat is not None
        expected_len = config.fp_nbits + len(config.descriptor_names)
        assert feat.shape == (expected_len,)

    def test_fp_only(self) -> None:
        config = FeaturizerConfig(use_descriptors=False)
        feat = featurize_smiles("CCO", config)
        assert feat is not None
        assert feat.shape == (config.fp_nbits,)

    def test_invalid_smiles_returns_none(self) -> None:
        feat = featurize_smiles("NOT_A_MOLECULE")
        assert feat is None

    def test_descriptors_are_finite(self) -> None:
        feat = featurize_smiles("CCO")
        assert feat is not None
        assert np.all(np.isfinite(feat))


class TestFormulationFeaturization:
    """Test formulation / mixture featurization."""

    def test_single_ingredient(self) -> None:
        ingredients = [
            FormulationIngredient(name="ethanol", smiles="CCO", concentration=100.0),
        ]
        feat = featurize_formulation(ingredients)
        assert feat is not None
        assert len(feat) > 0

    def test_mixed_ingredients(self) -> None:
        ingredients = [
            FormulationIngredient(name="ethanol", smiles="CCO", concentration=50.0),
            FormulationIngredient(
                name="xanthan gum",
                smiles=None,
                concentration=50.0,
                ingredient_class="polymer",
            ),
        ]
        feat = featurize_formulation(ingredients)
        assert feat is not None
        assert np.all(np.isfinite(feat))

    def test_concentration_weighting(self) -> None:
        # Higher concentration should shift the feature vector
        ing_high = [
            FormulationIngredient(name="a", smiles="CCO", concentration=90.0),
            FormulationIngredient(name="b", smiles="c1ccccc1", concentration=10.0),
        ]
        ing_low = [
            FormulationIngredient(name="a", smiles="CCO", concentration=10.0),
            FormulationIngredient(name="b", smiles="c1ccccc1", concentration=90.0),
        ]
        feat_high = featurize_formulation(ing_high)
        feat_low = featurize_formulation(ing_low)
        assert not np.array_equal(feat_high, feat_low)


class TestApplicabilityDomain:
    """Test Tanimoto similarity and applicability domain checks."""

    def test_identical_molecule_similarity_one(self) -> None:
        mol = smiles_to_mol("CCO")
        fp = compute_morgan_fingerprint(mol)
        sim = compute_tanimoto_similarity(fp, fp.reshape(1, -1))
        assert np.isclose(sim[0], 1.0)

    def test_different_molecules_less_than_one(self) -> None:
        fp1 = compute_morgan_fingerprint(smiles_to_mol("CCO"))
        fp2 = compute_morgan_fingerprint(smiles_to_mol("c1ccccc1"))
        sim = compute_tanimoto_similarity(fp1, fp2.reshape(1, -1))
        assert sim[0] < 1.0

    def test_ad_in_domain(self) -> None:
        fp = compute_morgan_fingerprint(smiles_to_mol("CCO"))
        training_set = fp.reshape(1, -1)  # Same molecule in training
        result = check_applicability_domain(fp, training_set, threshold=0.3)
        assert result["in_domain"] is True
        assert np.isclose(result["max_similarity"], 1.0)

    def test_ad_out_of_domain(self) -> None:
        fp_query = compute_morgan_fingerprint(smiles_to_mol("CCO"))
        # Create a very different training set
        fp_train = np.zeros((1, 2048))  # All zeros — nothing in common
        result = check_applicability_domain(fp_query, fp_train, threshold=0.3)
        assert result["in_domain"] is False
