"""Run pKa predictions for SMILES strings."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .features import extract_feature_matrix
from .model import PkaModel

logger = logging.getLogger(__name__)


def predict_smiles(model_path: str | Path, smiles_values: list[str]) -> list[float]:
    model = PkaModel.load(model_path)
    extracted = extract_feature_matrix(smiles_values)
    for row_index, error in enumerate(extracted.errors):
        if error is not None:
            raise ValueError(f"Invalid SMILES at input index {row_index}: {error}")
    return [float(value) for value in model.predict(extracted.matrix)]


def predict_csv(
    model_path: str | Path,
    input_path: str | Path,
    smiles_column: str = "smiles",
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    input_path = Path(input_path)
    frame = pd.read_csv(input_path)
    if smiles_column not in frame.columns:
        raise ValueError(f"Missing required CSV column: {smiles_column}")

    extracted = extract_feature_matrix(frame[smiles_column].tolist())
    valid_rows = np.flatnonzero(extracted.valid_mask)
    predictions = np.full(len(frame), np.nan, dtype=np.float64)
    if valid_rows.size:
        model = PkaModel.load(model_path)
        predictions[valid_rows] = model.predict(extracted.matrix[valid_rows])

    for row_index, error in zip(frame.index, extracted.errors, strict=True):
        if error is not None:
            logger.warning("Skipping prediction row %s: %s", row_index, error)

    frame["predicted_pka"] = predictions
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(output_path, index=False)
        logger.info("Predictions saved to %s", output_path)
    return frame


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict pKa values")
    parser.add_argument("smiles", nargs="*", help="One or more SMILES strings")
    parser.add_argument("--model", default="models/pka_model.joblib")
    parser.add_argument("--input", help="Input CSV file")
    parser.add_argument("--smiles-column", default="smiles")
    parser.add_argument("--output", help="Optional output CSV file")
    parser.add_argument("--json", action="store_true", help="Print JSON")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    if args.input:
        frame = predict_csv(
            args.model,
            args.input,
            smiles_column=args.smiles_column,
            output_path=args.output,
        )
        if not args.output:
            print(frame.to_csv(index=False), end="")
    elif args.smiles:
        predictions = predict_smiles(args.model, args.smiles)
        if args.json:
            print(
                json.dumps(
                    [
                        {"smiles": smiles, "pka": pka}
                        for smiles, pka in zip(args.smiles, predictions, strict=True)
                    ]
                )
            )
        else:
            for smiles, pka in zip(args.smiles, predictions, strict=True):
                print(f"{smiles}\t{pka:.4f}")
    else:
        raise SystemExit("Provide at least one SMILES argument or --input CSV")


if __name__ == "__main__":
    main()
