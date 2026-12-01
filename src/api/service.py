"""Загрузка модели и витрины, расчёты. Без FastAPI, вызывается как обычные функции."""
import datetime as dt
import json
import logging

import joblib
import pandas as pd

from src.api import config

LOG = logging.getLogger("service")
STATE = {"features": None, "model": None, "importance": None, "version": None}


def load() -> None:
    """Читает витрину, модель и важность. Не падает, если файла нет."""
    STATE.update(features=None, model=None, importance=None, version=None)

    path = config.features_path()
    if path.exists():
        STATE["features"] = pd.read_parquet(path)
        LOG.info("витрина загружена: %s строк", len(STATE["features"]))
    else:
        LOG.warning("витрина не найдена: %s", path)

    path = config.model_path()
    if path.exists():
        STATE["model"] = joblib.load(path)
        day = dt.date.fromtimestamp(path.stat().st_mtime).isoformat()
        STATE["version"] = f"{path.stem}-{day}"
        LOG.info("модель загружена: %s", STATE["version"])
    else:
        LOG.warning("модель не найдена: %s", path)

    path = config.importance_path()
    if path.exists():
        STATE["importance"] = json.loads(path.read_text(encoding="utf-8"))
    else:
        LOG.warning("файл важности не найден: %s", path)


def model_ready() -> bool:
    return STATE["model"] is not None


def health() -> dict:
    frame = STATE["features"]
    return {
        "status": "ok",
        "model_loaded": model_ready(),
        "features_rows": 0 if frame is None else len(frame),
        "model_version": STATE["version"],
    }