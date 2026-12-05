# Как воспроизвести первую серию на Online Boutique

[Результаты экспериментов](results.md) · [Предсказания по случаям и повторам](trials.csv) · [Проверка объяснений](explanations.md) · [Дизайн пилота](../ml_system_design_doc.md#3-подготовка-пилота)

[Обзор обеих серий](README.md) · [Проверка переноса на другие приложения](agent_v2/transfer.md)

## Пересчитать метрики без ключа

Нужны Python 3.13 и uv. Выполните команды из корня репозитория. [Архив эксперимента](experiment.tar.gz) содержит разбиение, обезличенные наблюдения, конфигурацию и ответы каждого прогона. SHA-256 архива - `3e116fa61e19a6de1a57c99ffb4b94816a447f318c80b7f749deb3790e4dfbfd`. Распакуйте его во временный каталог, чтобы проверить результаты независимо от локальных запусков.

```bash
uv sync --locked --group eda
review_dir=$(mktemp -d)
tar -xzf docs/incident-diagnosis/experiment.tar.gz -C "$review_dir"
uv run --frozen --group eda python scripts/diagnosis_report.py --work "$review_dir" --out "$review_dir/report"
cmp docs/incident-diagnosis/trials.csv "$review_dir/report/trials.csv"
cmp docs/incident-diagnosis/results.md "$review_dir/report/results.md"
```

В `manifest.json` лежат ответы оценщика. В `cases/` лежат доступные моделям сводки. В `trials/` для каждого запуска сохранены диагноз, запросы к инструментам, полученные наблюдения, ссылки, токены, время и расход. В `selected_model.json` и `frozen.json` записаны решения, принятые до валидации и до теста соответственно.

## Повторить эксперимент через OpenRouter

Запускайте из свежей копии репозитория на macOS или Linux. В корневом `.env` задайте `OPENROUTER_KEY`. Скрипт загрузки проверит ревизию и контрольные суммы открытых данных RCAEval RE2-OB. Команды ниже требуют доступа к сети. Платные запросы начинаются на шаге `--stage development`.

```bash
uv sync --locked --group eda
uv run --frozen --group eda python scripts/download_rcaeval.py
uv run --frozen --group eda python -m mlsd_2026.diagnosis_data
uv run --frozen --group eda python -m mlsd_2026.diagnosis_experiment --stage development
uv run --frozen --group eda python -m mlsd_2026.diagnosis_experiment --stage validation
uv run --frozen --group eda python -m mlsd_2026.diagnosis_data --splits test
uv run --frozen --group eda python -m mlsd_2026.diagnosis_experiment --stage test
uv run --frozen --group eda python scripts/diagnosis_report.py --out runs/initial_diagnosis/report
```

Бейзлайн B0 оценивает частоты на 54 инцидентах разработки. B1 сравнивает медианы метрик до и после сигнала. B2 и агент используют готовые веса LLM. Параметрами выбора служат модель, способ сбора наблюдений, число раундов и условие отказа. Код подготовки данных, prompt и инструментов зафиксирован контрольной суммой в каждом запуске.

Окно по UTC охватывает 300 секунд до сигнала и 300 секунд после него. Граница справа исключена. Для трассы учитывается время завершения span. Логи превращаются в счётчики разрешённых шаблонов, операции и сервисы сверяются со словарями. В запросы к OpenRouter попадают только сводки. Имена исходных каталогов раскрывают ответ, поэтому доступны только локальной подготовке данных и оценщику.

Перед каждым запросом клиент резервирует сумму по тарифу модели, после ответа записывает расход из биллинга OpenRouter. Если провайдер не прислал стоимость, резерв сохраняется. Один разбор ограничен 12 вызовами инструментов, 120 секундами и $0,10. Повторный запуск этапа использует готовые ответы той же версии. Для трёх запланированных повторов выполняются отдельные запросы при temperature 0. Новые ответы провайдера могут отличаться.

В опубликованной серии выполнены 450 прогонов и 1 350 запросов к API на $0,93361. Два технических разбора до начала сравнения добавили восемь запросов на $0,00356. Сумма расходов по ответам OpenRouter - $0,93717. На разработке одновременно выполнялось до 14 разборов, на валидации и тесте - до 16. Число потоков задаётся через `--workers`.

Локальные тесты проверяют границы времени, маскирование, ссылки на наблюдения, вызовы MCP, обработку тайм-аута и контроль бюджета.

```bash
uv run --frozen --group eda python -m unittest discover -s tests
```
