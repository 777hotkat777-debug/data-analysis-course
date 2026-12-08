"""Модели Pydantic запросов и ответов."""
from pydantic import BaseModel, ConfigDict, Field


class Health(BaseModel):
    status: str
    model_loaded: bool
    features_rows: int
    model_version: str | None = None


class GroupStats(BaseModel):
    name: str
    count: int
    median: float
    mean: float
    missing_share: float


class FeatureImportance(BaseModel):
    feature: str
    importance: float
    std: float


class PredictIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    country: str = Field(min_length=2, max_length=60)
    gc_uca_km2_2025: float = Field(gt=0, le=100000)
    ex_010_bus_2025: float = Field(ge=0)
    ex_010_nre_2025: float = Field(ge=0)
    ge_elv_avg_2025: float | None = Field(default=None, ge=-500, le=6000)
    tpa_names: str = Field(default="", max_length=2000)


class PredictOut(BaseModel):
    above_median: bool
    probability_above: float
    probability_below: float
    model_version: str