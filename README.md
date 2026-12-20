# Агент диагностики инцидентов

По метрикам, логам и трассам Online Boutique агент определяет проблемный сервис, предполагает тип сбоя и ссылается на наблюдения. Для сравнения есть два бейзлайна. B1 ранжирует сервисы по сдвигам метрик. B2 собирает данные в фиксированном порядке и один раз вызывает GPT-4.1-mini. Агент использует ту же модель и сам выбирает запросы к локальным MCP-инструментам.

[Результаты и предсказания](docs/incident-diagnosis/results.md) · [План пилота](docs/ml_system_design_doc.md#3-подготовка-пилота) · [Внедрение и нагрузочный тест](docs/ml_system_design_doc.md#4-внедрение) · [EDA](notebooks/01_rcaeval_eda.ipynb)

## Запустить сервис

Понадобятся Python 3.13, uv и Docker Compose. Из корня репозитория запустите Kafka, создайте оба топика и подготовьте одно окно из архива.

```bash
uv sync --locked
docker compose up -d --wait kafka
docker compose run --rm topics
mkdir -p runs/example
tar -xzf docs/incident-diagnosis/experiment.tar.gz -C runs/example cases/ob-001.json
DIAGNOSIS_CASES=runs/example/cases MAX_WORKERS=4 uv run --frozen uvicorn mlsd_2026.inference:app --workers 1
```

В другом терминале дождитесь `{"ready":true}` и отправьте запрос B1. Этот метод работает без ключа API.

```bash
curl -sS http://127.0.0.1:8000/health
uv run --frozen mlsd-2026 ob-001 --method B1
```

Когда Kafka подтвердит запись в `diagnosis.requests`, CLI выведет `request_id`. Найдите ответ с этим ключом в `diagnosis.responses`. Команда читает топик с начала и ждёт новые сообщения, остановить её можно через Ctrl+C.

```bash
docker compose exec -T kafka /opt/kafka/bin/kafka-console-consumer.sh \
  --bootstrap-server 127.0.0.1:9092 --topic diagnosis.responses \
  --from-beginning --property print.key=true
```

В поле `result.prediction` лежит диагноз, в `result.observations` - измерения, в `result.markdown` - текст для карточки. При ошибке смотрите поле `error`. Для повторной отправки того же запроса передайте `--request-id <UUID>`. Для нового разбора запустите команду без этого параметра.

Для B2 или агента задайте `OPENROUTER_API_KEY` при запуске сервиса и укажите в CLI `--method B2` или `--method agent`. Оба используют клиент OpenAI для запросов к OpenRouter. В режиме агента OpenAI Agents SDK вызывает инструменты локального MCP-сервера. Каждый запуск сохраняет диагноз, наблюдения, токены и стоимость в `runs/incident_diagnosis/`. Перед запросом резервируется сумма в пределах $0,10 на разбор и $10 на все эксперименты.

`MAX_WORKERS` ограничивает число параллельных разборов, по умолчанию их четыре. Используйте один процесс Uvicorn с постоянным диском для SQLite и отчётов. Для другого брокера задайте `KAFKA_BOOTSTRAP_SERVERS` сервису и клиентам. По умолчанию они подключаются к `127.0.0.1:9092`. После остановки сервиса выполните `docker compose down`, чтобы остановить локальную Kafka.

### Измерить нагрузку

Следующая команда отправит 500 запросов B1. Одновременно в работе будет до четырёх запросов. Скрипт запишет в новый CSV время до подтверждения Kafka (`ack_ms`) и до получения отчёта (`latency_ms`).

```bash
uv run --frozen python scripts/load_test.py --cases runs/example/cases \
  --method B1 --concurrency 4 --requests 500 --out runs/load/example.csv
```

Для повторения [замеров из дизайн-дока](docs/ml_system_design_doc.md#46-нагрузочный-тест) подготовьте выборку development. Если данные уже скачаны, пропустите первую команду.

```bash
uv run --frozen --group eda python scripts/download_rcaeval.py
uv run --frozen --group eda python -m mlsd_2026.diagnosis_data --splits development --out runs/inference-data
```

Перезапустите сервис с `DIAGNOSIS_CASES=runs/inference-data/cases`. Укажите этот же каталог в `--cases`, повторите замер с `--concurrency` 1, 4 и 16. Для каждой серии используйте новый путь `--out`. B2 и агент расходуют бюджет OpenRouter.

## Проверить результаты

Из корня репозитория запустите пересчёт по сохранённым ответам. Достаточно Python 3.13, ключ API не нужен.

```bash
python3 scripts/verify_results.py
```

## Подготовить окна инцидентов

Чтобы собрать окна из исходных Parquet, выполните команды ниже. Сводки появятся в `runs/prepared/cases/`, эталонные диагнозы для вычисления метрик - отдельно в `runs/prepared/manifest.json`.

```bash
uv run --frozen --group eda python scripts/download_rcaeval.py
uv run --frozen --group eda python -m mlsd_2026.diagnosis_data --splits validation test
```

## Как устроен инференс

[CLI](src/mlsd_2026/cli.py) публикует запросы в Kafka. [Потребитель](src/mlsd_2026/messaging/consumer.py) передаёт их [фасаду](src/mlsd_2026/diagnosis/facade.py) и отправляет ответы в отдельный топик. Фасад проверяет запрос, восстанавливает сохранённый результат или запускает [диагностику](src/mlsd_2026/diagnosis/service.py). [Модели Pydantic](src/mlsd_2026/diagnosis/models.py) проверяют сообщения, окно и отчёт. В пакете [diagnosis](src/mlsd_2026/diagnosis/) собраны B1, B2, агент и инструменты MCP. Пакет [llm](src/mlsd_2026/llm/) содержит клиент OpenAI и журнал расходов в SQLite.

Тесты фасада используют временную SQLite. Брокер и ключ API для них не нужны.

```bash
uv run --frozen python -m unittest discover -s tests -p test_inference.py
```
