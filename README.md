# Агент диагностики инцидентов

По метрикам, логам и трассам Online Boutique агент определяет проблемный сервис, предполагает тип сбоя и ссылается на наблюдения. Для сравнения есть два бейзлайна. B1 ранжирует сервисы по сдвигам метрик. B2 собирает данные в фиксированном порядке и один раз вызывает GPT-4.1-mini. Агент использует ту же модель и сам выбирает запросы к локальным MCP-инструментам.

[Результаты и предсказания](docs/incident-diagnosis/results.md) · [План пилота](docs/ml_system_design_doc.md#3-подготовка-пилота) · [EDA](notebooks/01_rcaeval_eda.ipynb)

## Проверить результаты

Из корня репозитория запустите пересчёт по сохранённым ответам. Достаточно Python 3.13, ключ API не нужен.

```bash
python3 scripts/verify_results.py
```

## Разобрать один инцидент

В архиве есть подготовленные окна. Эти команды достают одно окно и запускают B1 локально.

```bash
uv sync --locked --group eda
mkdir -p runs/example
tar -xzf docs/incident-diagnosis/experiment.tar.gz -C runs/example cases/ob-001.json
uv run --frozen --group eda mlsd-2026 runs/example/cases/ob-001.json --method B1
```

Для B2 или агента задайте `OPENROUTER_API_KEY` и укажите `--method B2` или `--method agent`. Оба используют клиент OpenAI для запросов к OpenRouter. В режиме агента OpenAI Agents SDK вызывает инструменты локального MCP-сервера. Каждый запуск сохраняет диагноз, наблюдения, токены и стоимость в `runs/incident_diagnosis/`. Перед запросом резервируется сумма в пределах $0,10 на разбор и $10 на все эксперименты.

Чтобы собрать окна из исходных Parquet, выполните команды ниже. Сводки появятся в `runs/prepared/cases/`, эталонные диагнозы для вычисления метрик - отдельно в `runs/prepared/manifest.json`.

```bash
uv run --frozen --group eda python scripts/download_rcaeval.py
uv run --frozen --group eda python -m mlsd_2026.diagnosis_data --splits validation test
```
