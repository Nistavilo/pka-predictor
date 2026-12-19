"""Molecular feature extraction from SMILES."""

from __future__ import annotations

from typing import Iterable

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors


_descriptor_names = [name for name, _ in Descriptors.descList]


def descriptor_names() -> list[str]:
    """Return the descriptor names used by the predictor."""
    return list(_descriptor_names)


def smiles_to_molecule(smiles: str) -> "Chem.Mol":
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("SMILES must be a non-empty string")

    molecule = Chem.MolFromSmiles(smiles.strip())
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    return molecule


def extract_features(smiles: str) -> np.ndarray:
    molecule = smiles_to_molecule(smiles)
    values = []
    for _, descriptor in Descriptors.descList:
        try:
            value = float(descriptor(molecule))
        except (TypeError, ValueError, OverflowError):
            value = float("nan")
        values.append(value)
    return np.asarray(values, dtype=np.float64)


def extract_feature_matrix(smiles_values: Iterable[str]) -> tuple[np.ndarray, list[str]]:
    smiles_values = list(smiles_values)
    matrix = np.vstack([extract_features(smiles) for smiles in smiles_values])

    # RDKit returns NaN for a few descriptors on exceptional structures.
    # Replacing with the training median is also possible and is implemented
    # in the model pipeline, so retain NaNs here instead of silently losing rows.
    return matrix, list(smiles_values)