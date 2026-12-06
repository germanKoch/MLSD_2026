# Как проверить сравнение агентов

[Итоговые метрики](results.md) · [Расходы](costs.md) · [Перенос на Sock Shop](transfer.md) · [Локальная модель](local.md) · [Протокол](protocol.md) · [Предсказания по каждому разбору](trials.csv)

## Пересчитать отчёты без API

Для расчёта нужны Python 3.13, uv, исходный код этой версии и [архив эксперимента](evidence.tar.gz). Архив содержит снимки данных, результаты решений агента, запросы к инструментам, доступные ответы провайдера и журнал расходов. Команды запускаются из корня репозитория. Все отчёты используют одну распаковку.

Обе серии можно проверить одной командой. Она независимо пересчитывает результаты из двух архивов и сверяет их с опубликованными файлами.

```bash
uv run --frozen --group eda python scripts/verify_results.py
```

Для отдельной проверки второй серии распакуйте архив в пустой каталог. Параметр `--published` сверяет SHA-256 имён и содержимого всех файлов и записанные при заморозке хеши 17 файлов реализации и общих зависимостей со справочником опубликованной ревизии `12c40c4`. Команды работают в копии проекта без `.git`.

```bash
uv sync --locked --group eda
archive_dir=docs/incident-diagnosis/agent_v2
(cd "$archive_dir" && shasum -a 256 -c evidence.tar.gz.sha256)
review_dir=$(mktemp -d)
tar -xzf "$archive_dir/evidence.tar.gz" -C "$review_dir"
uv run --frozen --group eda python -m experiments.diagnosis.report --published \
  --work "$review_dir" --out "$review_dir/report"
uv run --frozen --group eda python -m experiments.diagnosis.cost_report --published \
  --work "$review_dir" --out "$review_dir/report/costs.md"
uv run --frozen --group eda python -m experiments.diagnosis.transfer --report-only --published \
  --work "$review_dir" --out "$review_dir/report"
uv run --frozen --group eda python -m experiments.diagnosis.local_report --published \
  --work "$review_dir" --out "$review_dir/report/local.md"
cmp "$archive_dir/local.md" "$review_dir/report/local.md"
cmp "$archive_dir/transfer.csv" "$review_dir/report/transfer.csv"
cmp "$archive_dir/transfer.md" "$review_dir/report/transfer.md"
cmp "$archive_dir/results.md" "$review_dir/report/results.md"
cmp "$archive_dir/trials.csv" "$review_dir/report/trials.csv"
cmp "$archive_dir/costs.md" "$review_dir/report/costs.md"
```

## Что хранится в архиве

| Путь | Что проверить |
| --- | --- |
| `dev/`, `validation/`, `holdout/`, `exclusive/` | Сводки по одному инциденту, временные профили, измерения длительности span без наблюдаемых дочерних интервалов. Сервисы и операции обозначены псевдонимами внутри инцидента. |
| `labels/`, `panel.json`, `provenance/` | Эталоны оценщика, состав выборок, ревизия данных и хеши исходных файлов. Исходные имена записей видны оценщику. |
| `panels/`, `frozen.json`, `protocol.md` | Запланированные конфигурации, повторы, номера завершённых разборов, выбор модели до теста и правила сравнения. |
| `trials/{split}/{run}.json` | Конфигурация, фактически вызванная модель, финальный отчёт, статус и наблюдения инструментов. Поле `usage.call_ids` связывает прогон с журналом API. |
| `routing_scores.csv`, `checkpoints/` | Метрики правил выбора модели до теста, идентификаторы оплаченных прогонов, использованных для пересчёта, и результаты промежуточного выбора. |
| `transfer/` | Панель Sock Shop. В `cases/` лежат обезличенные сводки, в `labels.json` - эталоны оценщика. Ответы находятся в `trials/transfer/`. |
| `single/` | Если агент запускался отдельно через CLI, здесь сохранены отчёты с их собственными ID и расходами. |
| `api.sqlite` | Таблица `calls` содержит тело каждого запроса, доступный ответ или ошибку, время, расходы и токены. В `setups` записаны тарифы. В `budget` учтён ранее потраченный бюджет. |
| `*.log`, `control_checks/` | Вывод запусков и сохранённые проверки локальных методов. |
| `local/` | Протокол пилота с Ollama, хеш весов, конфигурация компьютера, запросы и ответы по каждому инциденту, результаты и время. |
| `archive_manifest.json` | SHA-256 каждого вложенного файла, подтверждённый расход и верхняя оценка с резервами. |

Хеш отдельного измерения или журнала можно найти в `archive_manifest.json`. Контрольные суммы всего комплекта и исходного кода опубликованной версии находятся в `src/mlsd_2026/published_sources.toml`. История переименования модулей записана в `provenance/layout-migration.json`. Обновлённая подготовка данных, заморозка и выбор конфигурации применяются при новых запусках. Их качество и расходы можно оценить по результатам отдельного эксперимента.

Чтобы проверить конкретное решение, возьмите `run` из `trials.csv`. Аргументы вызовов и измерения лежат в `prediction.tool_trace`. Последовательность запросов к LLM доступна в SQLite по тому же `run` в порядке `step`. При локальном ответе число запросов равно нулю.

Суммы в таблицах SQLite заданы в миллиардных долях доллара. В `actual` провайдер сообщил списание. Если после ошибки ответ со стоимостью отсутствует, у записи статус `unknown`, в `actual` остаётся NULL, а `reserved` входит в верхнюю оценку. Сведения о неподтверждённом списании видны и при нулевом тарифе. В журнале сохранены возвращённый текст модели и число токенов рассуждения, если провайдер его сообщил.

```bash
sqlite3 -readonly "$review_dir/api.sqlite" \
  "SELECT status, COUNT(*) AS attempts, SUM(actual)/1e9 AS billed_usd, SUM(CASE WHEN actual IS NULL THEN reserved ELSE 0 END)/1e9 AS unresolved_usd FROM calls GROUP BY status;"
```

## Повторить эксперимент с новыми ответами

Команды выполняются из свежей копии репозитория. Поместите `OPENROUTER_KEY` в корневой `.env`. Сначала скачайте зафиксированную версию RCAEval и соберите сводки.

```bash
uv sync --locked --group eda
uv run --frozen --group eda python scripts/download_rcaeval.py
uv run --frozen --group eda python -m experiments.diagnosis.data \
  --splits dev validation holdout --download-holdout
uv run --frozen --group eda python experiments/diagnosis/exclusive.py
uv run --frozen --group eda python experiments/diagnosis/audit_data.py
uv run --frozen --group eda python experiments/diagnosis/transfer_data.py --download
```

Следующие команды вызывают OpenRouter. Сначала сравниваются модели и способы диагностики. Серия cheap оценивает недорогие конфигурации. Затем серия bridge проверяет варианты с дополнительными начальными измерениями и выбором модели по наблюдениям инцидента. После итогового выбора один раз запускается основной тест. Доступность моделей, тарифы провайдера и его новые ответы могут измениться.

```bash
bash <<'BASH'
set -e
for stage in models ideas hybrid extras confirm; do
  uv run --frozen --group eda python -m experiments.diagnosis.run "$stage"
done
for stage in cheap_screen cheap_format cheap_arch cheap_confirm cheap_expand cheap_validation; do
  uv run --frozen --group eda python -m experiments.diagnosis.cheap "$stage"
done
mkdir -p runs/diagnosis/checkpoints
cp runs/diagnosis/cost-selection.json runs/diagnosis/checkpoints/first-cost-selection.json
for stage in bridge_dev bridge_validation; do
  uv run --frozen --group eda python -m experiments.diagnosis.frontier "$stage"
done
uv run --frozen --group eda python -m experiments.diagnosis.frontier freeze --test-repeats 2
uv run --frozen --group eda python -m experiments.diagnosis.frontier holdout
uv run --frozen --group eda python -m experiments.diagnosis.transfer
BASH
```

Проверка на Sock Shop использует конфигурацию, зафиксированную до теста на Train Ticket. На обоих стендах каждый метод запускается дважды для каждого из 30 инцидентов.

Для отдельного локального пилота запустите Ollama на macOS, скачайте модель и выполните команды ниже. До первого запроса в `runs/diagnosis/local/protocol.json` сохраняются версия, хеш модели, настройки и состав выборки. Для повторения исходного пилота сравните хеш модели с отчётом.

```bash
ollama pull qwen2.5:3b
uv run --frozen --group eda python -m experiments.diagnosis.local_ollama
uv run --frozen --group eda python -m experiments.diagnosis.local_report
```

Чтобы запустить агента на одном окне после новой заморозки, передайте конфигурацию этого запуска, сводку и файл измерений span. Команда использует ключ и общий журнал расходов. В stdout появится диагноз и путь к полному журналу разбора.

```bash
uv run --frozen --group eda python -m experiments.diagnosis.diagnose \
  runs/diagnosis/dev/ob-002.json --config runs/diagnosis/frozen.json \
  --sidecar runs/diagnosis/exclusive/dev/ob-002.json
```

Ограничитель учитывает стоимость прошлой серии, завершённые вызовы и резервы новых запросов в пределах общих $10. Перед упаковкой нужны завершённые панели, зафиксированная конфигурация и журнал без активных запросов. Для своей серии укажите отдельный путь результата.

```bash
uv run --frozen --group eda python -m experiments.diagnosis.archive \
  --work runs/diagnosis --out runs/diagnosis-export/evidence.tar.gz
```
