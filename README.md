# pKa Predictor

A Python command-line project for training and using molecular pKa regression models from SMILES strings.

## Setup

```bash
conda env create -f environment.yml
conda activate pka-predictor
```

## Training

Create a CSV with `smiles` and `pka` columns:

```csv
smiles,pka
CC(=O)O,4.76
CCO,15.9
```

Then train:

```bash
python -m src.train data.csv
python -m src.train data.csv --target-column pKa --model models/my_model.joblib
```

The training report includes MAE, RMSE, and R². With fewer than five rows, metrics are reported on the training set.

## Prediction

Predict one or more SMILES values:

```bash
python -m src.predict "CC(=O)O" "CCO" --json
```

Predict a CSV and append `predicted_pka`:

```bash
python -m src.predict --input molecules.csv --output predictions.csv
```

Use `--smiles-column` when the input column is not named `smiles`.
