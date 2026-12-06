# Как воспроизвести первую серию на Online Boutique

[Результаты экспериментов](results.md) · [Предсказания по случаям и повторам](trials.csv) · [Проверка объяснений](explanations.md) · [Дизайн пилота](../ml_system_design_doc.md#3-подготовка-пилота)

[Обзор обеих серий](README.md) · [Проверка переноса на другие приложения](agent_v2/transfer.md)

## Пересчитать метрики без ключа

Нужны Python 3.13, uv и файлы проекта. Команды работают и со скачанной копией без `.git`. Параметр `--published` проверяет SHA-256 имён и содержимого всех файлов распаковки, а также версию исходного кода, записанную при заморозке. Контрольные суммы получены из опубликованной ревизии `12c40c4`. Пересчёт использует сохранённые сводки и ответы, поэтому запуск модели и ключ API не нужны. [Архив](experiment.tar.gz) · [SHA-256](experiment.tar.gz.sha256)

```bash
uv sync --locked --group eda
archive_dir=docs/incident-diagnosis
(cd "$archive_dir" && shasum -a 256 -c experiment.tar.gz.sha256)
review_dir=$(mktemp -d)
tar -xzf "$archive_dir/experiment.tar.gz" -C "$review_dir"
uv run --frozen --group eda python scripts/diagnosis_report.py --published \
  --work "$review_dir" --out "$review_dir/report"
cmp "$archive_dir/human-review/packets.json" "$review_dir/blind_packets.json"
uv run --frozen --group eda python scripts/diagnosis_blind.py \
  --work "$review_dir" --scores "$review_dir/blind_scores.json" \
  --out "$review_dir/report/explanations.md"
cmp "$archive_dir/trials.csv" "$review_dir/report/trials.csv"
cmp "$archive_dir/results.md" "$review_dir/report/results.md"
cmp "$archive_dir/explanations.md" "$review_dir/report/explanations.md"
```

В `manifest.json` лежат ответы оценщика. В `cases/` лежат доступные моделям сводки. В `trials/` для каждого запуска сохранены диагноз, запросы к инструментам, полученные наблюдения, ссылки, токены, время и расход. В `selected_model.json` и `frozen.json` записаны решения, принятые до валидации и до теста соответственно.

## Повторить эксперимент через OpenRouter

Для нового прогона используется текущая реализация подготовки данных. Теперь длительность span целиком должна попадать в одну половину окна. Для такого эксперимента нужны собственные сводки, заморозка и оценка. Запускайте из свежей копии репозитория на macOS или Linux. В корневом `.env` задайте `OPENROUTER_KEY`. Скрипт загрузки проверит ревизию и контрольные суммы открытых данных RCAEval RE2-OB. Команды ниже требуют доступа к сети. Платные запросы начинаются на шаге `--stage development`.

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

Бейзлайн B0 оценивает частоты на 54 инцидентах разработки. B1 сравнивает медианы метрик до и после сигнала. B2 и агент используют готовые веса LLM. При выборе сравнивали модель, способ сбора наблюдений и число раундов. Требование хотя бы одной ссылки на полученное измерение задано заранее. Код подготовки данных, prompt и инструментов зафиксирован контрольной суммой в каждом запуске.

Окно по UTC охватывает 300 секунд до сигнала и 300 секунд после него. Граница справа исключена. Для трассы учитывается время завершения span. Логи превращаются в счётчики разрешённых шаблонов, операции и сервисы сверяются со словарями. В запросы к OpenRouter попадают только сводки. Имена исходных каталогов раскрывают ответ, поэтому доступны только локальной подготовке данных и оценщику.

Перед каждым запросом клиент резервирует сумму по тарифу модели, после ответа записывает расход из биллинга OpenRouter. Если провайдер не прислал стоимость, резерв сохраняется. Один разбор ограничен 12 вызовами инструментов, 120 секундами и $0,10. Повторный запуск этапа использует готовые ответы той же версии. Для трёх запланированных повторов выполняются отдельные запросы при temperature 0. Новые ответы провайдера могут отличаться.

В опубликованной серии выполнены 450 прогонов и 1 350 запросов к API на $0,93361. Два технических разбора до начала сравнения добавили восемь запросов на $0,00356. Сумма расходов по ответам OpenRouter - $0,93717. На разработке одновременно выполнялось до 14 разборов, на валидации и тесте - до 16. Число потоков задаётся через `--workers`.

Локальные тесты проверяют границы времени, маскирование, ссылки на наблюдения, вызовы MCP, обработку тайм-аута и контроль бюджета.

```bash
uv run --frozen --group eda python -m unittest discover -s tests
```

## Независимая оценка объяснений

Инженер получает только [слепой пакет и бланк](human-review/README.md). До раскрытия методов он возвращает заполненный файл с 12 оценками и обоснованиями. Организатор сохраняет его отдельно от исходного файла с оценками ИИ и строит отчёт по той же распаковке архива.

```bash
uv run --frozen --group eda python scripts/diagnosis_blind.py \
  --work "$review_dir" --human-scores human_scores.json
```

Результат записывается в `docs/incident-diagnosis/human-explanations.md`. Оценки ИИ воспроизводятся отдельно в `explanations.md`.
