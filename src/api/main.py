"""Приложение FastAPI: маршруты только принимают запрос и возвращают ответ."""
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from src.api import service
from src.api.schemas import Health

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