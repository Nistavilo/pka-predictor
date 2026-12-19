"""Train a pKa prediction model from a CSV file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .features import descriptor_names, extract_feature_matrix
from .model import PkaModel


def train(
    data_path: str | Path,
    smiles_column: str = "smiles",
    target_column: str = "pka",
    model_path: str | Path = "models/pka_model.joblib",
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, float]:
    data_path = Path(data_path)
    if not data_path.is_file():
        raise FileNotFoundError(f"Training data not found: {data_path}")

    frame = pd.read_csv(data_path)
    missing = [column for column in (smiles_column, target_column) if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required CSV columns: {', '.join(missing)}")

    frame = frame[[smiles_column, target_column]].dropna()
    if len(frame) < 2:
        raise ValueError("At least two rows with valid SMILES and pKa values are required")

    targets = pd.to_numeric(frame[target_column], errors="coerce").to_numpy(dtype=np.float64)
    smiles_values: list[str] = []
    target_values: list[float] = []
    invalid_smiles = 0
    for smiles, target in zip(frame[smiles_column].astype(str), targets):
        if not np.isfinite(target):
            continue
        try:
            extract_feature_matrix([smiles])
        except ValueError:
            invalid_smiles += 1
            continue
        smiles_values.append(smiles)
        target_values.append(float(target))

    smiles = smiles_values
    targets = np.asarray(target_values, dtype=np.float64)
    if invalid_smiles:
        print(f"Skipped {invalid_smiles} invalid SMILES row(s)")
    if len(targets) < 2:
        raise ValueError("At least two finite pKa values are required")

    x, _ = extract_feature_matrix(smiles)
    model = PkaModel(random_state=random_state)
    model.feature_names = descriptor_names()

    if len(targets) >= 5:
        train_x, test_x, train_y, test_y = train_test_split(
            x,
            targets,
            test_size=test_size,
            random_state=random_state,
        )
        model.fit(train_x, train_y)
        metrics = model.evaluate(test_x, test_y)
        model.fit(x, targets)
    else:
        model.fit(x, targets)
        metrics = model.evaluate(x, targets)

    model.save(model_path)
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a pKa predictor")
    parser.add_argument("data", help="CSV containing SMILES and pKa values")
    parser.add_argument("--smiles-column", default="smiles")
    parser.add_argument("--target-column", default="pka")
    parser.add_argument("--model", default="models/pka_model.joblib")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not 0.0 < args.test_size < 1.0:
        raise SystemExit("--test-size must be between 0 and 1")
    metrics = train(
        args.data,
        smiles_column=args.smiles_column,
        target_column=args.target_column,
        model_path=args.model,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    print(json.dumps(metrics, indent=2))
    print(f"Model saved to {args.model}")


if __name__ == "__main__":
    main()