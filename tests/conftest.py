"""Фикстуры: маленькая витрина и модель, чтобы тесты не читали большой набор."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src import light
from src import models as md

COUNTRIES = ["Brazil", "Chile", "Peru"]


@pytest.fixture
def api_env(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    n = 80
    frame = pd.DataFrame({
        "country": rng.choice(COUNTRIES, n),
        "gc_uca_km2_2025": rng.lognormal(3, 1, n),
        "ex_010_bus_2025": rng.lognormal(8, 1, n),
        "ex_010_nre_2025": rng.lognormal(6, 1, n),
        "ge_elv_avg_2025": rng.uniform(0, 3000, n),
        "tpa_n": rng.integers(0, 4, n),
    })
    frame["pop_tot"] = frame["gc_uca_km2_2025"] * 2000 + rng.normal(0, 5000, n)
    frame["pop_above_median"] = (frame["pop_tot"] > frame["pop_tot"].median()).astype(int)

    X = frame[light.COLUMNS].copy()
    X["country"] = X["country"].astype("object")
    numeric, category = md.column_groups(X)
    model, _ = md.make_classifier("linear", numeric, category)
    model.fit(X, frame["pop_above_median"])

    features = tmp_path / "features.parquet"
    model_file = tmp_path / "classifier_light.joblib"
    importance = tmp_path / "importance.json"
    frame.to_parquet(features)
    joblib.dump(model, model_file)
    importance.write_text(json.dumps([
        {"feature": "gc_uca_km2_2025", "importance": 0.3, "std": 0.02},
        {"feature": "ge_elv_avg_2025", "importance": 0.01, "std": 0.01},
        {"feature": "tpa_n", "importance": 0.005, "std": 0.002},
    ]), encoding="utf-8")

    monkeypatch.setenv("FEATURES_PATH", str(features))
    monkeypatch.setenv("MODEL_PATH", str(model_file))
    monkeypatch.setenv("IMPORTANCE_PATH", str(importance))
    return {"features": features, "model": model_file, "importance": importance}