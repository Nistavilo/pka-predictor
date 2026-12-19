"""Default model and training configuration."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    n_estimators: int = 400
    random_state: int = 42
    max_features: str | float | None = "sqrt"


@dataclass(frozen=True)
class TrainingConfig:
    test_size: float = 0.2
    random_state: int = 42


DEFAULT_MODEL_CONFIG = ModelConfig()
DEFAULT_TRAINING_CONFIG = TrainingConfig()
