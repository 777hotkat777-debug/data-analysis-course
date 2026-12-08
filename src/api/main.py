"""Приложение FastAPI: маршруты только принимают запрос и возвращают ответ."""
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Request

from src.api import service
from src.api.schemas import FeatureImportance, GroupStats, Health, PredictIn, PredictOut

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
LOG = logging.getLogger("api")


@asynccontextmanager
async def lifespan(app):
    service.load()
    yield


app = FastAPI(title="Сервис набора GHS-UCDB", lifespan=lifespan)


@app.middleware("http")
async def log_request(request: Request, call_next):
    """В журнал идут только метод, путь, код и время, тело запроса не пишем."""
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    LOG.info("%s %s -> %s, %.0f мс", request.method, request.url.path,
             response.status_code, ms)
    return response


@app.get("/health", response_model=Health)
def health():
    return service.health()


@app.get("/groups/{name}/stats", response_model=GroupStats)
def group_stats(name: str):
    if not service.features_ready():
        raise HTTPException(503, "Витрина не загружена, см. README, раздел «Данные»")
    result = service.group_stats(name)
    if result is None:
        raise HTTPException(404, f"Группа не найдена: {name}")
    return result


@app.get("/features/top", response_model=list[FeatureImportance])
def top_features(limit: int = Query(10, ge=1, le=10)):
    if not service.importance_ready():
        raise HTTPException(503, "Файл важности не загружен, см. README, раздел «Данные»")
    return service.top_features(limit)


@app.post("/predict", response_model=PredictOut)
def predict(item: PredictIn):
    if not service.model_ready():
        raise HTTPException(503, "Модель не загружена, см. README, раздел «Данные»")
    try:
        return service.predict(item)
    except ValueError as error:
        raise HTTPException(422, str(error)) from None