import pandas as pd

from src.predict import predict_csv
from src.train import train


def test_train_and_predict_csv(tmp_path):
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
            ],
            "pka": [4.76, 15.9, 10.6, 4.82, 17.1, 4.2],
        }
    ).to_csv(data, index=False)

    model = tmp_path / "model.joblib"
    metrics = train(data, model_path=model)
    assert set(metrics) == {"mae", "rmse", "r2"}

    input_csv = tmp_path / "input.csv"
    pd.DataFrame({"smiles": ["CC(=O)O", "not_a_smiles_string"]}).to_csv(
        input_csv, index=False
    )
    output_csv = tmp_path / "predictions.csv"
    frame = predict_csv(model, input_csv, output_path=output_csv)

    assert "predicted_pka" in frame.columns
    assert output_csv.is_file()
