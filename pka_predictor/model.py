"""Model persistence and prediction utilities."""

from __future__ import annotations

import logging
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import rdkit
import sklearn
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from .config import DEFAULT_MODEL_CONFIG, ModelConfig
from .features import descriptor_names

logger = logging.getLogger(__name__)


class PkaModel:
    def __init__(
        self,
        n_estimators: int = DEFAULT_MODEL_CONFIG.n_estimators,
        random_state: int = DEFAULT_MODEL_CONFIG.random_state,
        max_features: str | float | None = DEFAULT_MODEL_CONFIG.max_features,
        *,
        config: ModelConfig | None = None,
    ) -> None:
        config = config or ModelConfig(
            n_estimators=n_estimators,
            random_state=random_state,
            max_features=max_features,
        )
        self.pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "estimator",
                    ExtraTreesRegressor(
                        n_estimators=config.n_estimators,
                        random_state=config.random_state,
                        max_features=config.max_features,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        self.descriptor_names: list[str] = []
        self.feature_names: list[str] = []
        self.kept_indices: list[int] = []
        self.metadata: dict[str, Any] = {}

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        feature_names: list[str] | None = None,
    ) -> PkaModel:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] == 0:
            raise ValueError("Training features must be a non-empty 2D matrix")

        names = feature_names or self.descriptor_names or self.feature_names
        if names and len(names) != x.shape[1]:
            raise ValueError("Feature-name count does not match the feature matrix")
        if not names:
            names = [f"feature_{index}" for index in range(x.shape[1])]
        self.descriptor_names = list(names)

        finite = np.isfinite(x)
        safe_x = np.where(finite, x, np.nan)
        kept_indices = []
        for column in range(safe_x.shape[1]):
            finite_values = safe_x[finite[:, column], column]
            if finite_values.size and np.unique(finite_values).size > 1:
                kept_indices.append(column)
        if not kept_indices:
            raise ValueError("No non-constant, finite training features remain")

        self.kept_indices = kept_indices
        self.feature_names = [self.descriptor_names[i] for i in kept_indices]
        self.pipeline.fit(safe_x[:, kept_indices], np.asarray(y, dtype=np.float64))
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError("Prediction features must be a 2D matrix")
        if x.shape[1] != len(self.descriptor_names):
            raise ValueError(
                f"Expected {len(self.descriptor_names)} input features, "
                f"got {x.shape[1]}"
            )
        safe_x = np.where(np.isfinite(x), x, np.nan)
        return np.asarray(
            self.pipeline.predict(safe_x[:, self.kept_indices]), dtype=np.float64
        )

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
        metadata = {
            **self.metadata,
            "rdkit_version": rdkit.__version__,
            "scikit_learn_version": sklearn.__version__,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        joblib.dump(
            {
                "model": self.pipeline,
                "descriptor_names": self.descriptor_names,
                "feature_names": self.feature_names,
                "kept_indices": self.kept_indices,
                "metadata": metadata,
                "model_type": "pka-extra-trees",
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> PkaModel:
        payload: dict[str, Any] = joblib.load(Path(path))
        if not isinstance(payload, dict) or "model" not in payload:
            raise ValueError("Unrecognized pKa model file")

        model = cls()
        model.pipeline = payload["model"]
        model.descriptor_names = payload.get(
            "descriptor_names", payload.get("feature_names", [])
        )
        model.feature_names = payload.get("feature_names", [])
        model.kept_indices = payload.get(
            "kept_indices", list(range(len(model.descriptor_names)))
        )
        model.metadata = payload.get("metadata", {})

        current_names = descriptor_names()
        if model.descriptor_names != current_names:
            warnings.warn(
                "Model descriptor names do not match the current RDKit descriptor "
                "list; predictions may be incompatible.",
                RuntimeWarning,
                stacklevel=2,
            )
        expected_features = [
            model.descriptor_names[i]
            for i in model.kept_indices
            if 0 <= i < len(model.descriptor_names)
        ]
        if model.feature_names != expected_features:
            raise ValueError(
                "Model feature names and retained feature indices do not match"
            )

        saved_versions = {
            "rdkit_version": rdkit.__version__,
            "scikit_learn_version": sklearn.__version__,
        }
        for package, current_version in saved_versions.items():
            saved_version = model.metadata.get(package)
            if saved_version is None:
                warnings.warn(
                    f"Model does not record {package}; "
                    "compatibility cannot be verified.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            elif saved_version != current_version:
                warnings.warn(
                    f"Model was trained with {package} {saved_version}, but the "
                    f"current version is {current_version}.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        if not model.kept_indices or len(model.kept_indices) != len(
            model.feature_names
        ):
            raise ValueError("Model has invalid retained feature metadata")
        logger.debug("Loaded pKa model from %s", path)
        return model
