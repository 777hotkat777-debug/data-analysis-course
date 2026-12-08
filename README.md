# Сервис и окно для набора GHS-UCDB (Латинская Америка и Карибы)

Система берёт результат лабораторной работы 3 и даёт человеку работать с ним без блокнота. Сервис на FastAPI отдаёт состояние, статистику по стране (медиана и среднее численности населения города), топ признаков и предсказание модели: выше или ниже медианы численность населения города. Окно на Tkinter показывает ответы сервиса и ничего не считает само.

![Окно с ответом на предсказание](docs/window.png)

## Какая модель в сервисе

В сервис идёт классификатор (логистическая регрессия), потому что у него выигрыш над baseline больше: F1 macro на тесте 0,885 против 0,339, а у регрессии MAE лучше baseline на 50 %. Полная модель из работы 3 использует 36 колонок, человек в окне вводит шесть, поэтому в сервисе работает облегчённая модель на шести исходных полях (страна, площадь городского центра, ex_010_bus_2025, ex_010_nre_2025, средняя высота, названия охраняемых территорий). Её метрики: F1 macro на тесте 0,904, кросс-валидация 0,884 ± 0,026. Список важности признаков в методе /features/top посчитан для полной модели.

## Требования

- Python 3.12 (проверено на 3.12.10), на Windows Tkinter входит в установку Python
- Git
- На Linux: `sudo apt install python3-tk`

## Установка

```powershell
git clone https://github.com/777hotkat777-debug/data-analysis-course.git
cd data-analysis-course
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Если PowerShell не даёт активировать окружение, выполните один раз в этом окне: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`, и повторите активацию.

## Данные

Данные и модели в репозиторий не входят. Скачайте исходный файл набора GHS-UCDB R2024A для региона Latin America and the Caribbean (проект GHSL, Joint Research Centre) и положите его в `data/raw/` под именем `GHS_UCDB_REGION_LATIN_AMERICA_AND_THE_CARIBBEAN_R2024A.xlsx`. Если папки нет, создайте: `New-Item -ItemType Directory -Force data\raw`.

Затем из корня проекта выполните четыре команды по порядку (первая занимает несколько минут):

```powershell
python -m src.pipeline
python -m src.features
python -m src.models
python -m src.light
```

Они создают `data/processed/clean.parquet`, витрину `data/processed/features.parquet`, модели в `models/` и облегчённую модель `models/classifier_light.joblib`.

## Запуск сервиса

```powershell
python -m uvicorn src.api.main:app --reload
```

Флаг `--reload` нужен только при разработке. Когда в терминале появится `Application startup complete`, откройте страницу документации: http://127.0.0.1:8000/docs. Терминал с сервисом не закрывайте.

## Запуск окна

В другом терминале (с активным окружением), из корня проекта:

```powershell
python -m src.desktop.app
```

Адрес сервиса берётся из переменной `API_URL`, по умолчанию `http://127.0.0.1:8000`. Чтобы изменить: `$env:API_URL = "http://127.0.0.1:8001"`.

## Запуск тестов

Тесты не требуют запущенного сервиса и больших данных:

```powershell
python -m pytest -q
```

## Частые ошибки

| Что видите | Причина | Что делать |
|---|---|---|
| `No module named 'src'` | команда запущена не из корня проекта или кнопкой ▶ в редакторе | перейдите в корень проекта и запускайте через `python -m ...` |
| Окно: «Сервер http://127.0.0.1:8000 недоступен» | сервис не запущен | запустите сервис, см. «Запуск сервиса» |
| Порт 8000 занят | другая программа слушает порт | добавьте `--port 8001` и задайте `API_URL` с тем же портом |
| `/health`: `model_loaded: false`; окно: «Ошибка 503: Модель не загружена» | нет файла `models/classifier_light.joblib` | выполните команды раздела «Данные» |
| `features_rows: 0` | нет `data/processed/features.parquet` | выполните `python -m src.features` |
| Окно не открывается (Linux) | не установлен Tkinter | `sudo apt install python3-tk` |