import hashlib

import joblib
import pandas as pd

from pka_predictor.predict import predict_csv
from pka_predictor.train import train


def test_train_and_predict_csv(tmp_path, caplog, monkeypatch):
    import pka_predictor.train as train_module
    from pka_predictor.features import (
        extract_feature_matrix as original_extract_feature_matrix,
    )
    from pka_predictor.model import PkaModel

    data = tmp_path / "train.csv"
    pd.DataFrame(
        {
            "smiles": [
                "CC(=O)O",
                "CCO",
                "CCCN",
                "CCCC(=O)O",
                "CC(C)O",
                "O=C(O)c1ccccc1",
                "invalid",
                None,
            ],
            "pka": [4.76, 15.9, 10.6, 4.82, 17.1, 4.2, 8.0, 9.0],
        }
    ).to_csv(data, index=False)

    extraction_calls = 0

    def counting_extract(smiles):
        nonlocal extraction_calls
        extraction_calls += 1
        return original_extract_feature_matrix(smiles)

    monkeypatch.setattr(train_module, "extract_feature_matrix", counting_extract)
    model = tmp_path / "model.joblib"
    metrics = train(data, model_path=model)
    assert set(metrics) == {"mae", "rmse", "r2"}
    assert extraction_calls == 1
    assert "training row 6" in caplog.text
    assert "training row 7" in caplog.text
    metadata = joblib.load(model)["metadata"]
    assert metadata["training_metrics"] == metrics
    assert metadata["dataset_sha256"] == hashlib.sha256(data.read_bytes()).hexdigest()
    assert metadata["rdkit_version"]
    assert metadata["scikit_learn_version"]
    assert metadata["created_at"]

    input_csv = tmp_path / "input.csv"
    pd.DataFrame({"smiles": ["CC(=O)O", "not_a_smiles_string", None, 42]}).to_csv(
        input_csv, index=False
    )
    output_csv = tmp_path / "predictions.csv"

    prediction_calls = 0
    original_predict = PkaModel.predict

    def counting_predict(self, features):
        nonlocal prediction_calls
        prediction_calls += 1
        return original_predict(self, features)

    monkeypatch.setattr(PkaModel, "predict", counting_predict)
    frame = predict_csv(model, input_csv, output_path=output_csv)

    assert "predicted_pka" in frame.columns
    assert output_csv.is_file()
    assert frame["predicted_pka"].iloc[1:].isna().all()
    assert prediction_calls == 1
    assert "Skipping prediction row 1" in caplog.text
    assert "Skipping prediction row 2" in caplog.text
    assert "Skipping prediction row 3" in caplog.text
