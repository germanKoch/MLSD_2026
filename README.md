# Агент диагностики инцидентов

Сервис получает через Kafka ID инцидента и по метрикам, логам и трассам Online Boutique определяет, где произошёл сбой. B1 ранжирует сервисы по сдвигам метрик и работает локально. B2 собирает наблюдения в фиксированном порядке и один раз вызывает GPT-4.1-mini. Агент сам решает, какие данные запросить через MCP. Оба метода с моделью объясняют гипотезу и предлагают дежурному следующие проверки.

[Результаты](docs/incident-diagnosis/results.md) · [План пилота](docs/ml_system_design_doc.md#3-подготовка-пилота) · [Архитектура](docs/ml_system_design_doc.md#4-внедрение) · [Нагрузочный тест](docs/ml_system_design_doc.md#46-нагрузочный-тест) · [EDA](notebooks/01_rcaeval_eda.ipynb)

## Посмотреть пример без ключа и Kafka

Почему замедлилась отправка подтверждений заказа? В инциденте `ob-033` B1 заметил рост задержки (`M31`) и назвал `emailservice / delay`. Сервис он нашёл правильно. В эксперименте на этом сервисе создали нагрузку на CPU.

B2 и агент во всех трёх повторах назвали `emailservice / cpu`. Медиана метрики CPU выросла с 0,32 до 19,99 (`M28`), а p95 времени вызова `SendOrderConfirmation` — с 0,77 до 77,48 мс (`T16`). B2 предложил проверить, сохраняется ли рост нагрузки на более длинном интервале.

Команда покажет сохранённые ответы и ссылки на наблюдения из [архива эксперимента](docs/incident-diagnosis/experiment.tar.gz). Достаточно Python 3.13.

```bash
python3 scripts/verify_results.py --incident ob-033
```

По итогам теста на 18 инцидентах B1 чаще верно определял сервис (83,3%), чем B2 (77,8%) и агент (66,7%). Сервис и тип сбоя одновременно B1 и B2 определили верно в 38,9% разборов. В пилоте проверим, помогают ли объяснения B2 дежурному выбрать следующую проверку.

## Запустить сервис

Понадобятся Python 3.13, uv и Docker Compose. Из корня репозитория запустите Kafka, создайте оба топика и извлеките окно `ob-033` без разметки.

```bash
uv sync --locked
docker compose up -d --wait kafka
docker compose run --rm topics
mkdir -p runs/example
tar -xzf docs/incident-diagnosis/experiment.tar.gz -C runs/example cases/ob-033.json
DIAGNOSIS_CASES=runs/example/cases MAX_WORKERS=4 uv run --frozen uvicorn mlsd_2026.inference:app --workers 1
```

Во втором терминале дождитесь `{"ready":true}` и отправьте бесплатный запрос B1.

```bash
curl -fsS --retry 20 --retry-connrefused --retry-delay 1 http://127.0.0.1:8000/health
uv run --frozen mlsd-2026 ob-033 --method B1 --wait
```

Первая строка ответа — UUID запроса. За ним появится отчёт с гипотезой `emailservice / delay` и наблюдением `M31`. Без `--wait` клиент завершится после подтверждения записи в `diagnosis.requests` и выведет только UUID.

- По умолчанию `--wait` ждёт ответ из `diagnosis.responses` до 150 с. Время можно задать в секундах через `--timeout`. Тайм-аут клиента не отменяет разбор.
- Чтобы получить результат повторно, добавьте `--request-id <UUID>` к той же команде. Сохранённый отчёт вернётся без повторного вызова модели. Другой метод или другое окно требуют нового UUID.
- Для B2 и агента задайте `OPENROUTER_API_KEY` в окружении сервиса или в `.env`. В команде замените `--method B1` на `--method B2` или `--method agent`. Эти вызовы платные. [Журнал расходов](src/mlsd_2026/llm/ledger.py) ограничивает траты суммами $0,10 на разбор и $10 на проект с учётом прежних экспериментов.

Сервис сохраняет отчёты, статусы запросов и журнал расходов в `runs/incident_diagnosis/`. Запускайте один процесс Uvicorn с постоянным диском. `MAX_WORKERS` ограничивает число одновременных разборов, по умолчанию их четыре. Если брокер слушает другой адрес, задайте `KAFKA_BOOTSTRAP_SERVERS` сервису и клиентам. По умолчанию они подключаются к `127.0.0.1:9092`. Для остановки нажмите Ctrl+C в терминале сервиса и выполните `docker compose down`.

## Измерить нагрузку

Для проверки запущенного сервиса достаточно одного окна. Клиент отправит 500 запросов B1, одновременно в работе будет до четырёх запросов. В новый CSV он запишет время до подтверждения Kafka (`ack_ms`) и до получения отчёта (`latency_ms`).

```bash
uv run --frozen python scripts/load_test.py --cases runs/example/cases \
  --method B1 --concurrency 4 --requests 500 --out runs/load/example.csv
```

Пересчитать [опубликованные замеры](docs/ml_system_design_doc.md#46-нагрузочный-тест) можно без сервиса и ключа. Первая команда читает [CSV из архива](docs/incident-diagnosis/inference-load.zip), вторая также строит график.

```bash
python3 scripts/summarize_load.py
uv run --frozen --group eda python scripts/summarize_load.py --plot runs/inference-load.png
```

### Повторить все серии на своём стенде

Подготовьте 54 окна из выборки разработки. Если данные уже скачаны, пропустите первую команду.

```bash
uv run --frozen --group eda python scripts/download_rcaeval.py
uv run --frozen --group eda python -m mlsd_2026.diagnosis_data --splits development --out runs/inference-data
```

Перезапустите сервис с `DIAGNOSIS_CASES=runs/inference-data/cases` и `MAX_WORKERS=4`. Скрипт берёт окна по имени файла, с начала списка в каждой серии. Для нового запуска укажите пустой каталог в `out`.

**Полный прогон включает 115 платных разборов — 85 через B2 и 30 через агента.** Для бесплатной проверки выполните только первый цикл. В смешанной серии каждая из 25 групп содержит три запроса B1 и один B2. Следующая группа стартует после всех четырёх ответов.

```bash
out="runs/load/$(date +%Y%m%d-%H%M%S)"
measure_series() {
  uv run --frozen python scripts/load_test.py --cases runs/inference-data/cases \
    --method "$1" --requests "$2" --concurrency "$3" --out "$out/$1-c$3.csv"
}
for c in 1 4 16; do measure_series B1 500 "$c"; done
for c in 1 2 4; do measure_series B2 20 "$c"; done
for c in 1 2 4; do measure_series agent 10 "$c"; done
measure_series mixed 100 4
python3 scripts/summarize_load.py "$out"
```

## Проверить результаты и код

Первая команда пересчитывает метрики качества по двум сохранённым экспериментам. Дальше идут проверки из [CI](.github/workflows/ci.yml). Локальные тесты используют временную SQLite и имитируют ответы провайдера. В CI дополнительно запускается Kafka для проверки запроса и повтора B1.

```bash
python3 scripts/verify_results.py
uv run --frozen --group eda ruff check .
uv run --frozen --group eda ruff format --check .
uv run --frozen --group eda python -m unittest discover -s tests -v
```

## Подготовить окна инцидентов

Чтобы собрать окна из исходных Parquet, выполните команды ниже. Сводки появятся в `runs/prepared/cases/`. Эталонные диагнозы для расчёта метрик хранятся отдельно в `runs/prepared/manifest.json`.

```bash
uv run --frozen --group eda python scripts/download_rcaeval.py
uv run --frozen --group eda python -m mlsd_2026.diagnosis_data --splits validation test
```

## Как устроен инференс

[CLI](src/mlsd_2026/cli.py) публикует запрос в Kafka. [Потребитель](src/mlsd_2026/messaging/consumer.py) передаёт его [фасаду](src/mlsd_2026/diagnosis/facade.py) и отправляет готовый ответ в отдельный топик. Фасад проверяет запрос, восстанавливает сохранённый результат или запускает [диагностику](src/mlsd_2026/diagnosis/service.py). [Модели Pydantic](src/mlsd_2026/diagnosis/models.py) проверяют сообщения, окно и отчёт. В поле `result.prediction` лежит диагноз, в `result.observations` — измерения, в `result.markdown` — текст для карточки. При ошибке смотрите поле `error`.

В пакете [diagnosis](src/mlsd_2026/diagnosis/) собраны B1, B2, агент и инструменты MCP. Пакет [llm](src/mlsd_2026/llm/) содержит клиент OpenAI для запросов к OpenRouter и журнал расходов в SQLite.
