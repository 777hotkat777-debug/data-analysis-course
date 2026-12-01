"""Модели Pydantic запросов и ответов."""
from pydantic import BaseModel


class Health(BaseModel):
    status: str
    model_loaded: bool
    features_rows: int
    model_version: str | None = None