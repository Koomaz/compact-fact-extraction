# CompactFactExtraction

**Извлекает структурированные факты из зашумлённых русскоязычных звонков поддержки.** Одна модель Qwen2.5-0.5B-Instruct + LoRA, 494 млн параметров, локальный инференс, CLI и HTTP API.

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![Model](https://img.shields.io/badge/model-Qwen2.5--0.5B--Instruct-green.svg)](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE.md)

> Пет-проект по итогам **Innopolis Global Hack 2026** (кейс МТС MWS «CompactFactExtraction»). Командное решение, команда 3: Санталов Роман, Гришаев Иван, Файрушин Данияр, Галиев Дамир, Низамов Камиль. Это оформленная версия проекта для портфолио; оригинальный командный репозиторий и релиз с весами — в разделе [«Команда и контекст»](#команда-и-контекст).

**Стек:** Python 3.11 · PyTorch 2.8 · Transformers · PEFT (LoRA) · FastAPI · Docker · unittest.

English version: [README.en.md](README.en.md).

## Задача

В поддержку приходят звонки, но их расшифровки шумные: ASR путает слова, реплики обрываются, клиент называет заявку в одном месте, дату — в другом, а согласие на визит — в третьем. Нужно не пересказать разговор, а вытащить из него проверяемые факты: что за объект, что с ним произошло, когда началось и закончилось, кто это сказал и в какой реплике.

Поиск по ключевым словам здесь ломается: «можем предложить тариф» — ещё не факт, «у соседа не работает» — не услуга клиента, а «вчера перевели в работу» означает и новый статус, и конец старого. Поэтому модель учится понимать контекст, а не искать слова.

## Пример

Фрагмент реального звонка из dev-набора (текст с ошибками ASR):

```json
{
  "call_id": "u101_00246:call0001",
  "started_at": "2026-03-29T17:00:00",
  "turns": [
    {
      "idx": 5,
      "speaker": "operator",
      "text": "Счотмю. Заявка 5350 была со статусом «принята», а сегодня она дищамедена в статус «выполнена». То есть по ней работы уже завершены."
    }
  ]
}
```

Ответ CPU-прогона (сокращён до двух фактов из четырёх):

```json
{
  "call_id": "u101_00246:call0001",
  "facts": [
    {
      "object": {"name": "заявка 5350", "type": "ticket"},
      "attribute": "ticket_status",
      "value": "принята",
      "polarity": 1,
      "speaker": "operator",
      "valid_from": "2026-03-19",
      "valid_to": "2026-03-29",
      "source": {
        "turn_idx": 5,
        "span": null,
        "quote": "Счотмю. Заявка 5350 была со статусом «принята», а сегодня она дищамедена в статус «выполнена». То есть по ней работы уже завершены."
      }
    },
    {
      "object": {"name": "заявка 5350", "type": "ticket"},
      "attribute": "ticket_status",
      "value": "выполнена",
      "polarity": 1,
      "speaker": "operator",
      "valid_from": "2026-03-29",
      "valid_to": null,
      "source": {
        "turn_idx": 5,
        "span": null,
        "quote": "Счотмю. Заявка 5350 была со статусом «принята», а сегодня она дищамедена в статус «выполнена». То есть по ней работы уже завершены."
      }
    }
  ]
}
```

Модель закрывает старый статус датой перехода и открывает новый. `span=null` разрешён схемой: сервис возвращает номер реплики и её полный текст, а не символьные границы.

*В этом звонке дата начала «принята» предсказана 19 марта вместо 18-го — типичная ошибка на границе перехода. Она видна в [REPORT](reports/REPORT.md); мы не прячем такие случаи.*

## Как это работает

```mermaid
flowchart LR
    A[Звонок: call_id, started_at, turns] --> B[Валидация входа]
    B --> C[Окна контекста<br/>6 целевых + 3 соседних + до 2 дальних]
    C --> D[Qwen2.5-0.5B + LoRA<br/>greedy generation]
    D --> E[Компактные строки<br/>turn, attr, object, value, polarity, day offsets]
    E --> F[Детерминированная сборка<br/>ISO-даты, source по idx, дедуп]
    F --> G[Факты официальной схемы]
```

- **Одна модель.** LoRA-адаптер объединён с базой; на инференсе нет каскада и отдельного `date_extractor`.
- **Смещения вместо дат.** Модель предсказывает `-10`, `0`, `+1` дней от `started_at`; код переводит их в ISO. Это короче и устойчивее, чем генерация даты строкой.
- **Детерминированный постпроцессинг.** Цитата и спикер берутся из исходной реплики по `idx`; схема, интервалы и дубликаты проверяются кодом.

## Быстрый старт

Нужен Python 3.11. Команды ниже — для Linux/macOS; на Windows замени `python3.11` на `python`.

```bash
git clone https://github.com/Koomaz/compact_fact_extraction.git
cd compact_fact_extraction

python3.11 -m venv .venv
source .venv/bin/activate
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.lock

# Веса: релиз исходного командного репозитория
gh release download v1.0.0 \
  --repo romasntlv/compactfactextraction-team3 \
  --pattern qwen-merged.tar.gz --pattern SHA256SUMS
python3 tools/check_downloads.py qwen-merged.tar.gz
tar -xzf qwen-merged.tar.gz
```

Без готовых весов: `python tools/fetch_base.py && python tools/merge_model.py` (интернет нужен один раз, ревизия базы закреплена).

```bash
python -m src.cli \
  --input data/curve24_input.jsonl \
  --output /tmp/cfe_predictions.jsonl \
  --device cpu --dtype float32 --threads 4 --warmup

python tools/score.py \
  data/curve24_gold.jsonl \
  /tmp/cfe_predictions.jsonl \
  /tmp/cfe_metrics.json

# Контрактные тесты и перенос codec — без генерации модели
python -m unittest discover -s tests -v
python tools/verify_raw_codec.py
```

### Docker

```bash
# ARM64 CPU-образ из релиза (проверен на Apple Silicon)
gh release download v1.0.0 \
  --repo romasntlv/compactfactextraction-team3 \
  --pattern cfe-qwen-cpu-linux-arm64.tar.gz
docker load -i cfe-qwen-cpu-linux-arm64.tar.gz
docker run --rm -p 127.0.0.1:8000:8000 \
  -v "$PWD/models/merged:/models:ro" cfe-qwen:cpu
```

Для x86_64: `docker build --platform linux/amd64 --target cpu -t cfe-qwen:cpu .`
Для GPU: `docker build --target gpu -t cfe-qwen:gpu .` и запуск с `--gpus all`.

### HTTP API

```bash
DEVICE=cpu CPU_THREADS=4 MODEL_DIR=./models/merged \
  python -m uvicorn src.api:app --host 127.0.0.1 --port 8000 --workers 1

curl http://127.0.0.1:8000/health
curl -H 'Content-Type: application/json' \
  --data-binary @data/example_request.json \
  http://127.0.0.1:8000/extract
```

`POST /extract` принимает `call_id`, `started_at`, `turns` (`idx`, `speaker`, `text`). Поле `facts` во входе запрещено. OpenAPI: `/docs`. Частичный разбор помечается заголовком `X-CFE-Partial`. Интерактивная демонстрация: `python3 tools/demo.py` (нужен запущенный сервис).

## Результаты

Официальный публичный val (383 звонка, оценщик 2.1) и полный dev (385 звонков, T4):

| Метрика | База организаторов | Qwen, val | Qwen, dev |
|---|---:|---:|---:|
| temporal_recall | 47,06% | **51,25%** (328/640) | 52,13% (318/610) |
| state_accuracy | 53,45% | **56,82%** (354/623) | 56,09% (327/583) |
| fact_precision | 33,48% | **51,81%** | 50,73% |
| fact_recall | 38,05% | **58,05%** | 57,40% |
| grounding_turn | 78,35% | **81,89%** | 81,85% |

val — сохранённый исходный GPU-прогон выбранного checkpoint; dev — новый прогон упакованной сборки на T4. Это разные запуски, их нельзя смешивать.

Скорость: T4 FP16 — **6,40 с/звонок** (p95 10,38 с), 562 звонка/час, 1,27 GiB peak allocated. Apple M4 CPU FP32 — **9,88 с/звонок**, RSS 2,75 GiB. Подробнее: [RESOURCE_QUALITY](reports/RESOURCE_QUALITY.md).

По числу параметров: 494 млн против опубликованных 744 млрд у GLM-5.3 без MTP — около **1506×**. Это сравнение размера модели, а не измеренное ускорение.

## Ограничения

- **Корпус синтетический.** Это имитация звонков с ASR-шумом, а не реальные обращения. Перенос на реальные данные не проверен.
- **0,5B-модель ошибается** на датах перехода, объектах и договорённостях. На пяти коротких ручных ловушках она оставила пустым только 1/5 — ложные факты на неподтверждённых предложениях остаются. Разбор — в [REPORT](reports/REPORT.md).
- **`source.span=null`**, поэтому `grounding_span=N/A`. Схема это разрешает; `grounding_turn` считается.
- **Скрытый тест недоступен**, повторный val упакованной сборки не завершён. Новый dev — отдельный результат.
- **Docker проверен только для Linux ARM64 CPU.** x86_64 и CUDA-сборки не проверены. HTTP на CPU Docker медленный (27–39 с на звонок): это виртуализированный Linux, а не нативный CPU.
- **Это прототип, не production.** Нет нагрузочных испытаний, SLA и процесса обработки спорных фактов.

## Структура

```text
src/            экстрактор, codec, CLI, FastAPI
train/          подготовка данных, обучение, оценка
data/           примеры запросов и eval-наборы
evaluation/     официальный оценщик 2.1
reports/        отчёты, метрики, разбор ошибок
docs/           схема кейса, демо, чеклист сдачи
benchmarks/     сырые прогоны, тайминги, ресурсы
notebooks/      Colab для GPU-проверок
presentation/   слайды и текст выступления
```

## Документация

- [MODEL_CARD.md](MODEL_CARD.md) — модель, данные, метрики, ограничения.
- [RUNBOOK.md](RUNBOOK.md) — запуск, Docker, HTTP, обучение, resume.
- [reports/REPORT.md](reports/REPORT.md) — архитектура, ошибки, ресурсы.
- [reports/RESOURCE_QUALITY.md](reports/RESOURCE_QUALITY.md) — три режима на одинаковых звонках.
- [PROJECT_GUIDE.md](PROJECT_GUIDE.md) — подробный разбор и архив Q&A с жюри.
- [docs/case/schema.md](docs/case/schema.md) — схема фактов и онтология.
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) — происхождение и лицензии.
- [LICENSE.md](LICENSE.md) — MIT для кода и документации команды.
- [docs/SUBMISSION_CHECKLIST.md](docs/SUBMISSION_CHECKLIST.md) — архив сдачи хакатона: требования и ограничения.
- [presentation/Выступление_7_минут.md](presentation/Выступление_7_минут.md) — архив текста выступления.

## Команда и контекст

**Innopolis Global Hack 2026**, кейс МТС MWS. Команда 3:

- Санталов Роман
- Гришаев Иван
- Файрушин Данияр
- Галиев Дамир
- Низамов Камиль

Исходный командный репозиторий: [romasntlv/compactfactextraction-team3](https://github.com/romasntlv/compactfactextraction-team3). Релиз v1.0.0 с весами и Docker-образом — там же.

Этот репозиторий — пет-проект-версия решения: тот же код и документация команды, переоформленные для портфолио. Оценки и ограничения относятся к хакатонному прототипу, а не к промышленной системе.

## Лицензия

Код и документация команды — **MIT** ([LICENSE.md](LICENSE.md)). Материалы кейса, предоставленные организаторами (`docs/case/`, `train/case_data/`, gold-данные), не лицензируются по MIT и остаются на условиях организаторов. База Qwen2.5-0.5B-Instruct — Apache-2.0, текст в [models/LICENSE.Qwen](models/LICENSE.Qwen).
