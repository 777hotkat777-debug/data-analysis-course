"""Сегменты: кластеризация витрины признаков (KMeans, DBSCAN, PCA) и паспорта кластеров.

Цель (pop_tot) и её класс в кластеризацию не входят: по ним потом проверяют сегменты.
Использование: from src import clusters as cl (функции вызываются из notebooks/07_clusters.ipynb).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src import features as ft

SEED = 42
SAMPLE = 10_000
SKEW_LIMIT = 2.0
NOISE_LIMIT = 0.2
EXCLUDE = {ft.KEY, ft.TARGET, ft.TARGET_CLASS}


def load_features() -> pd.DataFrame:
    return pd.read_parquet(ft.OUT)


def numeric_columns(frame: pd.DataFrame) -> list:
    """Числовые и логические признаки без ключа и целей; категории в расстояние не входят."""
    return [
        c for c in frame.columns
        if c not in EXCLUDE
        and (pd.api.types.is_numeric_dtype(frame[c]) or pd.api.types.is_bool_dtype(frame[c]))
    ]


def prepare_matrix(frame: pd.DataFrame, columns: list) -> tuple:
    """Пропуски заменяются медианой, длинные правые хвосты логарифмируются, затем StandardScaler."""
    data = frame[columns].astype("float64")
    data = data.fillna(data.median())
    logged = []
    for column in columns:
        values = data[column]
        if values.min() >= 0 and values.nunique() > 2 and values.skew() > SKEW_LIMIT:
            data[column] = np.log1p(values)
            logged.append(column)
    scaled = StandardScaler().fit_transform(data)
    return pd.DataFrame(scaled, columns=columns, index=frame.index), logged


def _silhouette(X, labels) -> float:
    return float(silhouette_score(X, labels, sample_size=min(SAMPLE, len(X)), random_state=SEED))


def kmeans_scan(X, ks=range(2, 11)) -> pd.DataFrame:
    rows = []
    for k in ks:
        model = KMeans(n_clusters=k, n_init=10, random_state=SEED)
        labels = model.fit_predict(X)
        rows.append({
            "метод": f"KMeans, k = {k}",
            "кластеров": k,
            "инерция": float(model.inertia_),
            "силуэт": _silhouette(X, labels),
            "доля шума": np.nan,
        })
    return pd.DataFrame(rows)


def dbscan_scan(X, eps_grid, min_samples: int = 10) -> pd.DataFrame:
    """DBSCAN на разных eps: число кластеров, доля шума, силуэт без шума."""
    rows = []
    for eps in eps_grid:
        labels = DBSCAN(eps=float(eps), min_samples=min_samples).fit_predict(X)
        inside = labels != -1
        n_clusters = len(set(labels[inside]))
        score = np.nan
        if n_clusters >= 2:
            score = float(silhouette_score(np.asarray(X)[inside], labels[inside]))
        rows.append({
            "метод": f"DBSCAN, eps = {eps:g}",
            "eps": float(eps),
            "кластеров": n_clusters,
            "доля шума": float(1 - inside.mean()),
            "силуэт без шума": score,
        })
    return pd.DataFrame(rows)


def pick_dbscan(table: pd.DataFrame, limit: float = NOISE_LIMIT):
    """Среди запусков с долей шума не выше limit и хотя бы двумя кластерами берётся лучший силуэт."""
    ok = table[(table["доля шума"] <= limit) & (table["кластеров"] >= 2)]
    if ok.empty:
        return None
    return ok.sort_values("силуэт без шума", ascending=False).iloc[0]


def fit_kmeans(X, k: int):
    model = KMeans(n_clusters=k, n_init=10, random_state=SEED)
    labels = model.fit_predict(X)
    return labels, model.cluster_centers_


def pca_2d(X) -> tuple:
    pca = PCA(n_components=2, random_state=SEED)
    coords = pca.fit_transform(X)
    return pd.DataFrame(coords, columns=["PC1", "PC2"], index=getattr(X, "index", None)), pca.explained_variance_ratio_


def passport(X: pd.DataFrame, frame: pd.DataFrame, labels, names: pd.Series,
             titles: dict | None = None, top: int = 4, near: int = 3) -> pd.DataFrame:
    """Таблица 9: размер, признаки с наибольшим отклонением от общего среднего, медиана цели, ближайшие записи."""
    labels = np.asarray(labels)
    rows = []
    for cluster in sorted(set(labels)):
        mask = labels == cluster
        inside = X[mask]
        deviation = inside.mean() - X.mean()
        best = deviation.abs().sort_values(ascending=False).index[:top]
        features = "; ".join(
            f"{c} ({'выше' if deviation[c] > 0 else 'ниже'} среднего, {deviation[c]:+.2f})" for c in best
        )
        distance = np.linalg.norm(inside.to_numpy() - inside.mean().to_numpy(), axis=1)
        closest = names[mask].iloc[np.argsort(distance)[:near]].tolist()
        rows.append({
            "Кластер": int(cluster),
            "Название": (titles or {}).get(int(cluster), ""),
            "Размер, %": round(100 * mask.mean(), 1),
            "Размер, шт.": int(mask.sum()),
            "Отличительные признаки": features,
            "Медиана цели": float(frame.loc[mask, ft.TARGET].median()),
            "Ближайшие к центру": "; ".join(closest),
        })
    return pd.DataFrame(rows)


def crosstab_group(labels, groups: pd.Series, top: int = 8) -> pd.DataFrame:
    """Таблица сопряжённости «кластер на группу»; редкие группы объединены в «другие»."""
    groups = groups.astype("object").fillna("unknown")
    keep = groups.value_counts().head(top).index
    groups = groups.where(groups.isin(keep), "другие")
    return pd.crosstab(pd.Series(np.asarray(labels), name="кластер"), groups.rename("группа").reset_index(drop=True))
