"""Облегчённый классификатор для сервиса: поля, которые человек вводит в окне."""
import json
import logging

import joblib
import pandas as pd

from src import features as ft
from src import models as md

LOG = logging.getLogger("light")
NUMERIC = ["gc_uca_km2_2025", "ex_010_bus_2025", "ex_010_nre_2025", "ge_elv_avg_2025"]
COLUMNS = ["country", *NUMERIC, "tpa_n"]
MODEL = md.MODELS / "classifier_light.joblib"
METRICS = md.MODELS / "light_metrics.json"


def light_features(df: pd.DataFrame) -> pd.DataFrame:
    """Признаки из исходных полей: country, tpa_names и четыре числовых.

    Число охраняемых территорий считает та же count_items, что собирала витрину.
    """
    out = pd.DataFrame(index=df.index)
    out["country"] = df["country"].astype("object").fillna("unknown")
    for column in NUMERIC:
        out[column] = df[column].astype("float32")
    out["tpa_n"] = ft.count_items(df["tpa_names"])
    return out[COLUMNS]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    df = pd.read_parquet(ft.OUT)
    test = ft.split_mask(df[ft.KEY].to_numpy())
    X = df[COLUMNS].copy()
    X["country"] = X["country"].astype("object")
    y = df[ft.TARGET_CLASS]
    numeric, category = md.column_groups(X)
    model, grid = md.make_classifier("linear", numeric, category)
    fit = md.tune(model, grid, X[~test], y[~test], "f1_macro", stratified=True)
    fit["test"] = md.classification_metrics(fit["model"], X[test], y[test])
    md.MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(fit["model"], MODEL)
    report = {"columns": COLUMNS, "params": fit["params"], "cv_mean": fit["cv_mean"],
              "cv_std": fit["cv_std"], "test": fit["test"],
              "countries": sorted(X["country"].dropna().unique().tolist())}
    METRICS.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    LOG.info("облегчённая модель: параметры %s, CV %.3f ± %.3f, тест %s", fit["params"],
             fit["cv_mean"], fit["cv_std"], {k: round(v, 3) for k, v in fit["test"].items() if k != "confusion"})


if __name__ == "__main__":
    main()