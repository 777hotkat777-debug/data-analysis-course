"""Модели лабораторной работы 3: регрессия pop_tot, классификация pop_above_median.

Запуск из корня проекта: python -m src.models
Читает data/processed/features.parquet, обучает модели и пишет каталог models/:
regressor.joblib, classifier.joblib, importance.json (топ-10 регрессора),
importance_classifier.json (топ-10 классификатора).
"""
from __future__ import annotations

import json
import logging
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, mean_absolute_error, mean_squared_error, r2_score,
)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PowerTransformer, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src import features as ft

SEED = 42
FOLDS = 5
MODELS = ft.ROOT / "models"
DEPTHS = [1, 2, 4, 8, 16, None]
LEAK_PATTERN = re.compile(r"^(gh_pop|gc_pop|ex_\w+_pop|em_co2_pec|pop_)")
LOG = logging.getLogger("models")


def _inverse_log(z):
    """Обратное к log1p с ограничением: предсказание не выше e^20 (около 485 млн человек)."""
    return np.expm1(np.clip(z, 0, 20))


def check_leakage(columns) -> None:
    """Колонки с населением и производные от него в модель не входят."""
    bad = [c for c in columns if LEAK_PATTERN.match(c)]
    if bad:
        raise ValueError(f"в признаках колонки, связанные с целью: {bad}")


def split_frame(df: pd.DataFrame) -> dict:
    """Обучающая и тестовая части: тест задаёт ft.split_mask по ключу, а не порядок строк."""
    test = ft.split_mask(df[ft.KEY].to_numpy())
    features = df.drop(columns=[ft.KEY, ft.TARGET, ft.TARGET_CLASS]).copy()
    check_leakage(features.columns)
    for column in features.columns:
        if pd.api.types.is_bool_dtype(features[column]):
            features[column] = features[column].astype("int8")
    return {
        "X_train": features[~test], "X_test": features[test],
        "y_reg_train": df.loc[~test, ft.TARGET], "y_reg_test": df.loc[test, ft.TARGET],
        "y_cls_train": df.loc[~test, ft.TARGET_CLASS], "y_cls_test": df.loc[test, ft.TARGET_CLASS],
    }


def column_groups(X: pd.DataFrame) -> tuple:
    category = [c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype) or X[c].dtype == object]
    numeric = [c for c in X.columns if c not in category]
    return numeric, category


def preprocessor(numeric: list, category: list, skewed: bool = False) -> ColumnTransformer:
    """Заполнение пропусков, масштаб и кодирование обучаются только внутри Pipeline.

    skewed=True: вместо StandardScaler степенное преобразование Йео-Джонсона, чтобы линейная
    модель не взрывалась на длинных хвостах (площадь, застройка под наводнениями).
    """
    scaler = PowerTransformer(method="yeo-johnson") if skewed else StandardScaler()
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", scaler)]), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), category),
    ])


def make_regressor(kind: str, numeric: list, category: list) -> tuple:
    """Модель и сетка параметров. Цель внутри модели логарифмируется, ответ возвращается в людях."""
    if kind == "baseline":
        return DummyRegressor(strategy="median"), {}
    if kind == "linear":
        core, grid = Ridge(), {"model__alpha": [0.1, 1, 10, 100]}
    elif kind == "trees":
        core = RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1)
        grid = {"model__min_samples_leaf": [1, 3, 5], "model__max_features": [0.5, 1.0]}
    else:
        raise ValueError(kind)
    pipe = Pipeline([("prep", preprocessor(numeric, category, skewed=kind == "linear")), ("model", core)])
    model = TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=_inverse_log)
    return model, {f"regressor__{key}": value for key, value in grid.items()}


def make_classifier(kind: str, numeric: list, category: list) -> tuple:
    if kind == "baseline":
        return DummyClassifier(strategy="most_frequent"), {}
    if kind == "linear":
        core, grid = LogisticRegression(max_iter=3000), {"model__C": [0.01, 0.1, 1, 10]}
    elif kind == "trees":
        core = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)
        grid = {"model__min_samples_leaf": [1, 3, 5], "model__max_features": ["sqrt", 0.5]}
    else:
        raise ValueError(kind)
    return Pipeline([("prep", preprocessor(numeric, category, skewed=kind == "linear")), ("model", core)]), grid


def tune(model, grid: dict, X, y, scoring: str, stratified: bool = False) -> dict:
    """Подбор параметров кросс-валидацией на обучающей части: среднее и разброс пяти оценок."""
    cv = (StratifiedKFold if stratified else KFold)(n_splits=FOLDS, shuffle=True, random_state=SEED)
    if not grid:
        scores = cross_val_score(model, X, y, cv=cv, scoring=scoring)
        model.fit(X, y)
        return {"model": model, "cv_mean": float(scores.mean()), "cv_std": float(scores.std()), "params": {}}
    search = GridSearchCV(model, grid, cv=cv, scoring=scoring, n_jobs=-1, refit=True).fit(X, y)
    i = search.best_index_
    return {
        "model": search.best_estimator_,
        "cv_mean": float(search.cv_results_["mean_test_score"][i]),
        "cv_std": float(search.cv_results_["std_test_score"][i]),
        "params": search.best_params_,
    }


def regression_metrics(model, X, y) -> dict:
    pred = model.predict(X)
    return {
        "MAE": float(mean_absolute_error(y, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
        "R2": float(r2_score(y, pred)),
    }


def classification_metrics(model, X, y) -> dict:
    pred = model.predict(X)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "F1 macro": float(f1_score(y, pred, average="macro")),
        "confusion": confusion_matrix(y, pred).tolist(),
    }


def run_task(task: str, data: dict) -> dict:
    """Три модели одной задачи: baseline, линейная, деревья. Возвращает результаты по ключам."""
    numeric, category = column_groups(data["X_train"])
    if task == "regression":
        make, scoring, stratified = make_regressor, "neg_mean_absolute_error", False
        y_train, y_test, metrics = data["y_reg_train"], data["y_reg_test"], regression_metrics
    else:
        make, scoring, stratified = make_classifier, "f1_macro", True
        y_train, y_test, metrics = data["y_cls_train"], data["y_cls_test"], classification_metrics
    results = {}
    for kind in ("baseline", "linear", "trees"):
        model, grid = make(kind, numeric, category)
        fitted = tune(model, grid, data["X_train"], y_train, scoring, stratified)
        sign = -1 if task == "regression" else 1
        fitted["cv_mean"] *= sign
        fitted["test"] = metrics(fitted["model"], data["X_test"], y_test)
        results[kind] = fitted
    return results


def best_kind(results: dict, task: str) -> str:
    """Лучшая из двух настоящих моделей по кросс-валидации: MAE меньше, F1 больше."""
    pair = {k: v for k, v in results.items() if k != "baseline"}
    key = (lambda k: pair[k]["cv_mean"]) if task == "regression" else (lambda k: -pair[k]["cv_mean"])
    return min(pair, key=key)


def depth_curve(data: dict, depths=DEPTHS) -> pd.DataFrame:
    """Таблица 11: MAE дерева решений на обучающей и тестовой частях при разной глубине."""
    numeric, category = column_groups(data["X_train"])
    rows = []
    for depth in depths:
        tree = DecisionTreeRegressor(max_depth=depth, random_state=SEED)
        pipe = Pipeline([("prep", preprocessor(numeric, category)), ("model", tree)])
        model = TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=_inverse_log)
        model.fit(data["X_train"], data["y_reg_train"])
        rows.append({
            "глубина": "без ограничения" if depth is None else depth,
            "обучение, MAE": float(mean_absolute_error(data["y_reg_train"], model.predict(data["X_train"]))),
            "тест, MAE": float(mean_absolute_error(data["y_reg_test"], model.predict(data["X_test"]))),
        })
    return pd.DataFrame(rows)


def top_importance(model, X_test, y_test, scoring: str, top: int = 10, repeats: int = 5) -> list:
    """Перестановочная важность на тестовой части: рост ошибки (падение метрики) при перемешивании."""
    result = permutation_importance(
        model, X_test, y_test, scoring=scoring, n_repeats=repeats, random_state=SEED, n_jobs=-1
    )
    order = np.argsort(result.importances_mean)[::-1][:top]
    return [
        {"feature": str(X_test.columns[i]), "importance": float(result.importances_mean[i]),
         "std": float(result.importances_std[i])}
        for i in order
    ]


def save_json(path, rows) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=2)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    data = split_frame(pd.read_parquet(ft.OUT))
    LOG.info("обучение: %d, тест: %d, признаков: %d", len(data["X_train"]), len(data["X_test"]), data["X_train"].shape[1])
    MODELS.mkdir(parents=True, exist_ok=True)
    plan = (
        ("regression", "regressor", "neg_mean_absolute_error", "y_reg_test", "importance.json"),
        ("classification", "classifier", "f1_macro", "y_cls_test", "importance_classifier.json"),
    )
    for task, name, scoring, y_key, json_name in plan:
        results = run_task(task, data)
        for kind, item in results.items():
            LOG.info("%s %s: CV %.3f ± %.3f, тест %s", task, kind, item["cv_mean"], item["cv_std"],
                     {k: round(v, 3) for k, v in item["test"].items() if k != "confusion"})
        kind = best_kind(results, task)
        model = results[kind]["model"]
        joblib.dump(model, MODELS / f"{name}.joblib")
        save_json(MODELS / json_name, top_importance(model, data["X_test"], data[y_key], scoring))
        LOG.info("%s: сохранена модель %s, параметры %s", task, kind, results[kind]["params"])
        test = results[kind]["test"]
        if test.get("R2", 0) > 0.95 or test.get("accuracy", 0) > 0.97:
            LOG.warning("подозрительно высокая метрика: проверить признаки на утечку")
    LOG.info("записано: %s", MODELS)


if __name__ == "__main__":
    main()
