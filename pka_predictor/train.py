"""Train a pKa prediction model from a CSV file."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DEFAULT_TRAINING_CONFIG
from .features import descriptor_names, extract_feature_matrix
from .model import PkaModel

logger = logging.getLogger(__name__)


def train(
    data_path: str | Path,
    smiles_column: str = "smiles",
    target_column: str = "pka",
    model_path: str | Path = "models/pka_model.joblib",
    test_size: float = DEFAULT_TRAINING_CONFIG.test_size,
    random_state: int = DEFAULT_TRAINING_CONFIG.random_state,
) -> dict[str, float]:
    data_path = Path(data_path)
    if not data_path.is_file():
        raise FileNotFoundError(f"Training data not found: {data_path}")

    frame = pd.read_csv(data_path)
    missing = [
        column
        for column in (smiles_column, target_column)
        if column not in frame.columns
    ]
    if missing:
        raise ValueError(f"Missing required CSV columns: {', '.join(missing)}")
    frame = frame[[smiles_column, target_column]]
    targets = pd.to_numeric(frame[target_column], errors="coerce").to_numpy(
        dtype=np.float64
    )
    valid_targets = np.isfinite(targets)
    for row_index in np.flatnonzero(~valid_targets):
        logger.warning(
            "Skipping training row %s: pKa target is missing or not finite",
            frame.index[row_index],
        )

    eligible = frame.loc[valid_targets]
    eligible_targets = targets[valid_targets]
    extracted = extract_feature_matrix(eligible[smiles_column].tolist())
    for row_index, error in zip(eligible.index, extracted.errors, strict=True):
        if error is not None:
            logger.warning("Skipping training row %s: %s", row_index, error)

    valid = extracted.valid_mask
    x = extracted.matrix[valid]
    y = eligible_targets[valid]
    if len(y) < 2:
        raise ValueError(
            "At least two rows with valid SMILES and finite pKa values are required"
        )

    model = PkaModel(random_state=random_state)
    model.descriptor_names = descriptor_names()

    if len(y) >= 5:
        train_x, test_x, train_y, test_y = train_test_split(
            x,
            y,
            test_size=test_size,
            random_state=random_state,
        )
        model.fit(train_x, train_y)
        metrics = model.evaluate(test_x, test_y)
        model.fit(x, y)
    else:
        model.fit(x, y)
        metrics = model.evaluate(x, y)

    model.metadata.update(
        {
            "training_metrics": metrics,
            "dataset_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
            "training_rows": int(len(y)),
        }
    )
    model.save(model_path)
    logger.info("Model saved to %s", model_path)
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a pKa predictor")
    parser.add_argument("data", help="CSV containing SMILES and pKa values")
    parser.add_argument("--smiles-column", default="smiles")
    parser.add_argument("--target-column", default="pka")
    parser.add_argument("--model", default="models/pka_model.joblib")
    parser.add_argument(
        "--test-size", type=float, default=DEFAULT_TRAINING_CONFIG.test_size
    )
    parser.add_argument(
        "--random-state", type=int, default=DEFAULT_TRAINING_CONFIG.random_state
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )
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


if __name__ == "__main__":
    main()
