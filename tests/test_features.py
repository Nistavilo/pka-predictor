import pytest

from pka_predictor.features import (
    _DESCRIPTOR_CLIP_LIMIT,
    extract_feature_matrix,
    extract_features,
    smiles_to_molecule,
)


def test_valid_smiles_produces_feature_vector():
    features = extract_features("CC(=O)O")
    assert features.shape == (len(features),)


def test_invalid_smiles_raises_value_error():
    with pytest.raises(ValueError, match="Invalid SMILES"):
        smiles_to_molecule("not_a_smiles_string")


def test_non_finite_descriptors_become_nan_and_extreme_values_are_clipped(monkeypatch):
    from rdkit.Chem import Descriptors

    monkeypatch.setattr(
        Descriptors,
        "descList",
        [
            ("infinite", lambda molecule: float("inf")),
            ("extreme", lambda molecule: _DESCRIPTOR_CLIP_LIMIT * 10),
        ],
    )
    features = extract_features("CC")
    assert features[0] != features[0]
    assert features[1] == _DESCRIPTOR_CLIP_LIMIT


def test_feature_matrix_reports_invalid_and_non_string_smiles():
    extracted = extract_feature_matrix(["CCO", "bad smiles", float("nan"), 42])
    assert extracted.matrix.shape[0] == 4
    assert extracted.valid_mask.tolist() == [True, False, False, False]
    assert extracted.errors[0] is None
    assert all(extracted.errors[index] for index in (1, 2, 3))
