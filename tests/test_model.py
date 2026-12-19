import numpy as np

from src.model import PkaModel


def test_model_fit_predict_and_save(tmp_path):
    x = np.arange(24, dtype=np.float64).reshape(12, 2)
    y = np.arange(12, dtype=np.float64)

    model = PkaModel(n_estimators=10, random_state=42)
    model.feature_names = ["a", "b"]
    model.fit(x, y)

    predictions = model.predict(x)
    assert predictions.shape == (12,)

    metrics = model.evaluate(x, y)
    assert set(metrics) == {"mae", "rmse", "r2"}

    path = tmp_path / "model.joblib"
    model.save(path)
    loaded = PkaModel.load(path)
    assert loaded.feature_names == ["a", "b"]
    assert loaded.predict(x).shape == (12,)
