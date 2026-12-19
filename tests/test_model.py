import numpy as np
import pytest

from pka_predictor.features import descriptor_names
from pka_predictor.model import PkaModel


def test_model_fit_predict_and_save(tmp_path):
    x = np.arange(24, dtype=np.float64).reshape(12, 2)
    y = np.arange(12, dtype=np.float64)

    model = PkaModel(n_estimators=10, random_state=42)
    model.descriptor_names = ["a", "b"]
    model.fit(x, y)

    predictions = model.predict(x)
    assert predictions.shape == (12,)

    metrics = model.evaluate(x, y)
    assert set(metrics) == {"mae", "rmse", "r2"}

    path = tmp_path / "model.joblib"
    model.save(path)
    with pytest.warns(RuntimeWarning, match="descriptor names"):
        loaded = PkaModel.load(path)
    assert loaded.feature_names == ["a", "b"]
    assert loaded.predict(x).shape == (12,)


def test_fit_drops_constant_and_all_nan_columns():
    x = np.array(
        [
            [1.0, 7.0, np.nan, np.inf],
            [2.0, 7.0, np.nan, 3.0],
            [3.0, 7.0, np.nan, 4.0],
        ]
    )
    model = PkaModel(n_estimators=10)
    model.descriptor_names = ["varying", "constant", "all_nan", "non_finite"]
    model.fit(x, np.array([1.0, 2.0, 3.0]))

    assert model.feature_names == ["varying", "non_finite"]
    assert model.kept_indices == [0, 3]
    assert np.isfinite(model.predict(x)).all()


def test_load_warns_when_dependency_versions_differ(tmp_path, monkeypatch):
    import pka_predictor.model as model_module

    model = PkaModel(n_estimators=10)
    names = descriptor_names()
    x = np.tile(np.arange(len(names), dtype=float), (3, 1))
    x[:, 0] += np.array([0.0, 1.0, 2.0])
    model.descriptor_names = names
    model.fit(x, np.array([1.0, 2.0, 3.0]))
    model.save(tmp_path / "model.joblib")

    monkeypatch.setattr(model_module.sklearn, "__version__", "0.0-test")
    with pytest.warns(RuntimeWarning, match="scikit_learn_version"):
        PkaModel.load(tmp_path / "model.joblib")
