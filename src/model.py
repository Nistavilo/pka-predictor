"""Model persistence and prediction utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


class PkaModel:
    def __init__(
        self,
        n_estimators: int = 400,
        random_state: int = 42,
        max_features: str | float | None = "sqrt",
    ) -> None:
        self.pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "estimator",
                    ExtraTreesRegressor(
                        n_estimators=n_estimators,
                        random_state=random_state,
                        max_features=max_features,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        self.feature_names: list[str] = []

    def fit(self, x: np.ndarray, y: np.ndarray) -> "PkaModel":
        self.pipeline.fit(x, np.asarray(y, dtype=np.float64))
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.pipeline.predict(x)

    def evaluate(self, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
        predictions = self.predict(x)
        actual = np.asarray(y, dtype=np.float64)
        return {
            "mae": float(mean_absolute_error(actual, predictions)),
            "rmse": float(np.sqrt(mean_squared_error(actual, predictions))),
            "r2": float(r2_score(actual, predictions)),
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": self.pipeline,
                "feature_names": self.feature_names,
                "model_type": "pka-extra-trees",
                "descriptor_count": len(self.feature_names),
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "PkaModel":
        payload: dict[str, Any] = joblib.load(Path(path))
        if not isinstance(payload, dict) or "model" not in payload:
            raise ValueError("Unrecognized pKa model file")
        model = cls()
        model.pipeline = payload["model"]
        model.feature_names = payload.get("feature_names", [])
        return model