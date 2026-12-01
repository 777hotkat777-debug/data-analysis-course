"""HTTP-клиент сервиса: все обращения к сети и перевод сбоев в ApiError."""
from urllib.parse import quote

import httpx


class ApiError(Exception):
    """Сбой с текстом для человека."""


class ApiClient:
    def __init__(self, base_url: str, timeout: float = 5.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs):
        url = self.base_url + path
        try:
            response = httpx.request(method, url, timeout=self.timeout, **kwargs)
        except httpx.ConnectError:
            raise ApiError(f"Сервер {self.base_url} недоступен. "
                           "Запустите сервис, см. README, раздел «Запуск сервиса».") from None
        except httpx.TimeoutException:
            raise ApiError(f"Сервер не ответил за {self.timeout:.0f} с") from None
        except (httpx.InvalidURL, httpx.UnsupportedProtocol):
            raise ApiError(f"Неверный адрес сервиса «{self.base_url}». "
                           "Проверьте переменную API_URL, см. README.") from None
        except httpx.HTTPError as error:
            raise ApiError(f"Не удалось связаться с {self.base_url}: {error}") from None

        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", "")
            except ValueError:
                detail = response.text[:200]
            if isinstance(detail, list):
                detail = "неверные поля: " + ", ".join(
                    str(item["loc"][-1]) for item in detail)
            raise ApiError(f"Ошибка {response.status_code}: {detail}")
        try:
            return response.json()
        except ValueError:
            raise ApiError("Сервер вернул ответ не в формате JSON") from None

    def health(self):
        return self._request("GET", "/health")

    def group_stats(self, name: str):
        return self._request("GET", f"/groups/{quote(name.strip(), safe='')}/stats")

    def top_features(self, limit: int = 10):
        return self._request("GET", "/features/top", params={"limit": limit})

    def predict(self, payload: dict):
        return self._request("POST", "/predict", json=payload)
    """HTTP-клиент сервиса: все обращения к сети и перевод сбоев в ApiError."""
from urllib.parse import quote

import httpx


class ApiError(Exception):
    """Сбой с текстом для человека."""


class ApiClient:
    def __init__(self, base_url: str, timeout: float = 5.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs):
        url = self.base_url + path
        try:
            response = httpx.request(method, url, timeout=self.timeout, **kwargs)
        except httpx.ConnectError:
            raise ApiError(f"Сервер {self.base_url} недоступен. "
                           "Запустите сервис, см. README, раздел «Запуск сервиса».") from None
        except httpx.TimeoutException:
            raise ApiError(f"Сервер не ответил за {self.timeout:.0f} с") from None
        except (httpx.InvalidURL, httpx.UnsupportedProtocol):
            raise ApiError(f"Неверный адрес сервиса «{self.base_url}». "
                           "Проверьте переменную API_URL, см. README.") from None
        except httpx.HTTPError as error:
            raise ApiError(f"Не удалось связаться с {self.base_url}: {error}") from None

        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", "")
            except ValueError:
                detail = response.text[:200]
            if isinstance(detail, list):
                detail = "неверные поля: " + ", ".join(
                    str(item["loc"][-1]) for item in detail)
            raise ApiError(f"Ошибка {response.status_code}: {detail}")
        try:
            return response.json()
        except ValueError:
            raise ApiError("Сервер вернул ответ не в формате JSON") from None

    def health(self):
        return self._request("GET", "/health")

    def group_stats(self, name: str):
        return self._request("GET", f"/groups/{quote(name.strip(), safe='')}/stats")

    def top_features(self, limit: int = 10):
        return self._request("GET", "/features/top", params={"limit": limit})

    def predict(self, payload: dict):
        return self._request("POST", "/predict", json=payload)