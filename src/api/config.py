"""Пути сервиса. Тесты подставляют свои файлы через переменные окружения."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _path(name: str, default: Path) -> Path:
    return Path(os.getenv(name, str(default)))


def features_path() -> Path:
    return _path("FEATURES_PATH", ROOT / "data" / "processed" / "features.parquet")


def model_path() -> Path:
    return _path("MODEL_PATH", ROOT / "models" / "classifier_light.joblib")


def importance_path() -> Path:
    return _path("IMPORTANCE_PATH", ROOT / "models" / "importance_classifier.json")