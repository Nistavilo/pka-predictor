"""Run pKa predictions for SMILES strings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .features import extract_feature_matrix
from .model import PkaModel


def predict_smiles(model_path: str | Path, smiles_values: list[str]) -> list[float]:
    model = PkaModel.load(model_path)
    x, _ = extract_feature_matrix(smiles_values)
    return model.predict(x).tolist()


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

    predictions = []
    invalid_rows = []
    model = PkaModel.load(model_path)
    for index, smiles in frame[smiles_column].items():
        try:
            x, _ = extract_feature_matrix([smiles])
            predictions.append(float(model.predict(x)[0]))
        except ValueError:
            predictions.append(float("nan"))
            invalid_rows.append(index)

    frame["predicted_pka"] = predictions
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(output_path, index=False)
    if invalid_rows:
        print(f"Skipped {len(invalid_rows)} invalid SMILES row(s)")
    return frame


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict pKa values")
    parser.add_argument("smiles", nargs="*", help="One or more SMILES strings")
    parser.add_argument("--model", default="models/pka_model.joblib")
    parser.add_argument("--input", help="Input CSV file")
    parser.add_argument("--smiles-column", default="smiles")
    parser.add_argument("--output", help="Optional output CSV file")
    parser.add_argument("--json", action="store_true", help="Print JSON")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.input:
        frame = predict_csv(
            args.model,
            args.input,
            smiles_column=args.smiles_column,
            output_path=args.output,
        )
        print(frame.to_csv(index=False) if not args.output else f"Predictions saved to {args.output}")
    elif args.smiles:
        predictions = predict_smiles(args.model, args.smiles)
        if args.json:
            print(json.dumps([{"smiles": smiles, "pka": pka} for smiles, pka in zip(args.smiles, predictions)]))
        else:
            for smiles, pka in zip(args.smiles, predictions):
                print(f"{smiles}\t{pka:.4f}")
    else:
        raise SystemExit("Provide at least one SMILES argument or --input CSV")


if __name__ == "__main__":
    main()