# Агент диагностики инцидентов

По метрикам, логам и трассам Online Boutique агент определяет проблемный сервис, предполагает тип сбоя и ссылается на наблюдения. Для сравнения есть два бейзлайна. B1 ранжирует сервисы по сдвигам метрик. B2 собирает данные в фиксированном порядке и один раз вызывает GPT-4.1-mini. Агент использует ту же модель и сам выбирает запросы к локальным MCP-инструментам.

[Результаты и предсказания](docs/incident-diagnosis/results.md) · [План пилота](docs/ml_system_design_doc.md#3-подготовка-пилота) · [Внедрение и нагрузочный тест](docs/ml_system_design_doc.md#4-внедрение) · [EDA](notebooks/01_rcaeval_eda.ipynb)

## Запустить HTTP-сервис

Для локальной проверки достаточно Python 3.13, uv и одного окна из архива. Выполните команды из корня репозитория.

```bash
uv sync --locked
mkdir -p runs/example
tar -xzf docs/incident-diagnosis/experiment.tar.gz -C runs/example cases/ob-001.json
DIAGNOSIS_CASES=runs/example/cases uv run --frozen uvicorn mlsd_2026.inference:app --workers 1
```

В другом терминале проверьте готовность и запросите локальный разбор B1 без ключа API.

```bash
curl -sS http://127.0.0.1:8000/health
curl -sS http://127.0.0.1:8000/v1/diagnose -H 'Content-Type: application/json' \
  -d '{"incident_id":"ob-001","method":"B1"}'
```

В ответе `prediction` содержит диагноз и его статус, `observations` - измерения по ссылкам, `markdown` - текст для карточки инцидента. Для вызова GPT-4.1-mini задайте `OPENROUTER_API_KEY` при запуске сервера и выберите `"method":"B2"` или `"method":"agent"`.

Откройте [Swagger UI](http://127.0.0.1:8000/docs), чтобы посмотреть схему ответа FastAPI и отправить запрос для `ob-001` с методом `B1`.

### Измерить нагрузку

Эта команда отправит работающему сервису 500 запросов B1 от четырёх клиентов. Скрипт запишет результаты в новый CSV, по строке на запрос.

```bash
uv run --frozen python scripts/load_test.py --cases runs/example/cases \
  --method B1 --concurrency 4 --requests 500 --out runs/load/example.csv
```

Для повторения [замеров из дизайн-дока](docs/ml_system_design_doc.md#46-нагрузочный-тест) подготовьте выборку development. Если данные уже скачаны, пропустите первую команду.

```bash
uv run --frozen --group eda python scripts/download_rcaeval.py
uv run --frozen --group eda python -m mlsd_2026.diagnosis_data --splits development --out runs/inference-data
```

Перезапустите сервер с `DIAGNOSIS_CASES=runs/inference-data/cases`. Для каждой строки таблицы передайте скрипту тот же каталог в `--cases`, метод, число клиентов, число запросов и новый путь `--out`. B2 и агент расходуют бюджет OpenRouter.

## Проверить результаты

Из корня репозитория запустите пересчёт по сохранённым ответам. Достаточно Python 3.13, ключ API не нужен.

```bash
python3 scripts/verify_results.py
```

## Разобрать один инцидент через CLI

Одно и то же окно можно разобрать без запуска сервера.

```bash
uv run --frozen mlsd-2026 runs/example/cases/ob-001.json --method B1
```

Для B2 или агента задайте `OPENROUTER_API_KEY` и укажите `--method B2` или `--method agent`. Оба используют клиент OpenAI для запросов к OpenRouter. В режиме агента OpenAI Agents SDK вызывает инструменты локального MCP-сервера. Каждый запуск сохраняет диагноз, наблюдения, токены и стоимость в `runs/incident_diagnosis/`. Перед запросом резервируется сумма в пределах $0,10 на разбор и $10 на все эксперименты.

Чтобы собрать окна из исходных Parquet, выполните команды ниже. Сводки появятся в `runs/prepared/cases/`, эталонные диагнозы для вычисления метрик - отдельно в `runs/prepared/manifest.json`.

```bash
uv run --frozen --group eda python scripts/download_rcaeval.py
uv run --frozen --group eda python -m mlsd_2026.diagnosis_data --splits validation test
```

## Как устроен инференс

[HTTP-сервис](src/mlsd_2026/inference.py) и [CLI](src/mlsd_2026/cli.py) вызывают одну [функцию диагностики](src/mlsd_2026/diagnosis/service.py). [Модели Pydantic](src/mlsd_2026/diagnosis/models.py) проверяют окно инцидента и отчёт. В пакете [diagnosis](src/mlsd_2026/diagnosis/) собраны B1, B2, агент и инструменты MCP. Пакет [llm](src/mlsd_2026/llm/) содержит клиент OpenAI и журнал расходов в SQLite.
