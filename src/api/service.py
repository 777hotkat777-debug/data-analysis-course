"""Загрузка модели и витрины, расчёты. Без FastAPI, вызывается как обычные функции."""
import datetime as dt
import json
import logging

import joblib
import pandas as pd

from src import light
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


def features_ready() -> bool:
    return STATE["features"] is not None


def importance_ready() -> bool:
    return STATE["importance"] is not None


def health() -> dict:
    frame = STATE["features"]
    return {
        "status": "ok",
        "model_loaded": model_ready(),
        "features_rows": 0 if frame is None else len(frame),
        "model_version": STATE["version"],
    }


def _canonical_country(name: str) -> str | None:
    """Название страны из витрины без учёта регистра или None."""
    frame = STATE["features"]
    if frame is None:
        return None
    wanted = name.strip().lower()
    for country in frame["country"].astype(str).unique():
        if country.lower() == wanted:
            return country
    return None


def group_stats(name: str) -> dict | None:
    """Статистика цели по стране; None, если такой страны нет."""
    country = _canonical_country(name)
    if country is None:
        return None
    target = STATE["features"].loc[STATE["features"]["country"].astype(str) == country, "pop_tot"]
    return {
        "name": country,
        "count": int(len(target)),
        "median": float(target.median()),
        "mean": float(target.mean()),
        "missing_share": float(target.isna().mean()),
    }


def top_features(limit: int) -> list:
    return STATE["importance"][:limit]


def predict(item) -> dict:
    """Класс и вероятности. Признаки строит light.light_features, как при обучении."""
    country = _canonical_country(item.country)
    if country is None:
        raise ValueError(f"неизвестная страна: {item.country}")
    row = item.model_dump()
    row["country"] = country
    X = light.light_features(pd.DataFrame([row]))
    model = STATE["model"]
    proba = model.predict_proba(X)[0]
    classes = list(model.classes_)
    above = float(proba[classes.index(1)])
    return {
        "above_median": above >= 0.5,
        "probability_above": round(above, 4),
        "probability_below": round(1 - above, 4),
        "model_version": STATE["version"],
    }