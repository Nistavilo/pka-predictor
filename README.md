# pKa Predictor

`pka-predictor` is a Python package and CLI for training molecular pKa regression
models from SMILES and using them to predict pKa values for new molecules.

## Installation

With pip:

```bash
python -m pip install -e .
```

For development:

```bash
python -m pip install -e ".[dev]"
pre-commit install
```

Or create the Conda environment:

```bash
conda env create -f environment.yml
conda activate pka-predictor
python -m pip install -e .
```

## Quickstart

Prepare a CSV with `smiles` and `pka` columns:

```csv
smiles,pka
CC(=O)O,4.76
CCO,15.9
```

Train a model and create `models/pka_model.joblib`:

```bash
pka-train data.csv
# Equivalent module invocation:
python -m pka_predictor.train data.csv
```

Predict from SMILES:

```bash
pka-predict "CC(=O)O" "CCO" --json
```

Or predict a CSV, preserving its columns and adding `predicted_pka`:

```bash
pka-predict --input molecules.csv --output predictions.csv
```

## CLI reference

`pka-train DATA` accepts `--smiles-column` (default `smiles`),
`--target-column` (default `pka`), `--model` (default
`models/pka_model.joblib`), `--test-size` (default `0.2`), `--random-state`
(default `42`), and `--verbose`.

`pka-predict [SMILES ...]` accepts `--model`, `--json`, and `--verbose`.
For CSV prediction use `--input FILE`, optionally set `--smiles-column`, and
provide `--output FILE` to save results. The module form
`python -m pka_predictor.predict` is also supported.

Training reports MAE, RMSE, and R². With fewer than five valid rows, these
metrics are measured on the training data and should not be interpreted as
unbiased performance estimates. Invalid SMILES or missing inputs are logged;
invalid prediction rows receive `NaN`.

## Limitations

- The model uses RDKit 2D molecular descriptors and an ExtraTrees regressor; it
  does not explicitly model solvent, temperature, ionic strength, tautomers,
  protonation states, or measurement protocol.
- Predictions depend on the quality, chemical domain, and pKa convention of the
  data used to train the model. A model trained on one chemical family may not
  generalize to another.
- The default random train/test split is not scaffold- or time-based. Use
  appropriate external or structure-aware validation for scientific claims.
- The model returns point predictions only, without calibrated uncertainty.
- No training dataset or pretrained model is included in this repository.

## Model card

**Intended use:** Train a reproducible baseline regressor on a labeled,
domain-relevant SMILES/pKa dataset and generate exploratory predictions.

**Architecture:** RDKit 2D descriptors, median imputation, constant/all-missing
feature removal, and `ExtraTreesRegressor`. Training metrics, dependency
versions, dataset SHA-256, and timestamp are stored with each model.

**Evaluation:** MAE, RMSE, and R² are reported on a held-out random split when
there are at least five valid observations. Smaller datasets use in-sample
metrics; neither evaluation mode replaces independent validation.

**Out of scope:** Clinical, regulatory, safety-critical, or other decisions
requiring validated pKa measurements. Verify predictions experimentally and
validate on data representative of the intended application.
