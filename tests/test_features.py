import pytest

from src.features import extract_features, smiles_to_molecule


def test_valid_smiles_produces_feature_vector():
    features = extract_features("CC(=O)O")
    assert features.shape == (len(features),)


def test_invalid_smiles_raises_value_error():
    with pytest.raises(ValueError, match="Invalid SMILES"):
        smiles_to_molecule("not_a_smiles_string")
