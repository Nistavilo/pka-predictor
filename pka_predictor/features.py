"""Molecular feature extraction from SMILES."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

_descriptor_names = [name for name, _ in Descriptors.descList]
_DESCRIPTOR_CLIP_LIMIT = 1e12


@dataclass(frozen=True)
class FeatureMatrix:
    matrix: np.ndarray
    valid_mask: np.ndarray
    errors: list[str | None]


def descriptor_names() -> list[str]:
    """Return the descriptor names used by the predictor."""
    return list(_descriptor_names)


def smiles_to_molecule(smiles: object) -> Chem.Mol:
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("SMILES must be a non-empty string")

    molecule = Chem.MolFromSmiles(smiles.strip())
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    return molecule


def extract_features(smiles: object) -> np.ndarray:
    molecule = smiles_to_molecule(smiles)
    values = []
    for _, descriptor in Descriptors.descList:
        try:
            value = float(descriptor(molecule))
        except Exception:
            value = float("nan")
        values.append(value)

    features = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(features)
    features[~finite] = np.nan
    features[finite] = np.clip(
        features[finite], -_DESCRIPTOR_CLIP_LIMIT, _DESCRIPTOR_CLIP_LIMIT
    )
    return features


def extract_feature_matrix(smiles_values: Iterable[object]) -> FeatureMatrix:
    """Extract one feature row per input and retain invalid-row diagnostics."""
    values = list(smiles_values)
    matrix = np.full((len(values), len(_descriptor_names)), np.nan, dtype=np.float64)
    valid_mask = np.zeros(len(values), dtype=bool)
    errors: list[str | None] = [None] * len(values)

    for index, smiles in enumerate(values):
        try:
            matrix[index] = extract_features(smiles)
            valid_mask[index] = True
        except ValueError as exc:
            errors[index] = str(exc)

    return FeatureMatrix(matrix=matrix, valid_mask=valid_mask, errors=errors)
