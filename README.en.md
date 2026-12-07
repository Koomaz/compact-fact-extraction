# CompactFactExtraction

**Structured fact extraction from noisy Russian-language support calls.** A single Qwen2.5-0.5B-Instruct model fine-tuned with LoRA (494M parameters), running locally with a CLI and an HTTP API.

> Pet-project edition of the team solution from **Innopolis Global Hack 2026** (MTS MWS case). Team 3: Roman Santalov, Ivan Grishaev, Daniyar Fairushin, Damir Galiev, Kamil Nizamov. Original team repository and release: [romasntlv/compactfactextraction-team3](https://github.com/romasntlv/compactfactextraction-team3).

Russian version: [README.md](README.md).

## Problem

Support calls are transcribed automatically, and the transcripts are noisy: ASR corrupts words, cuts utterances, and spreads one story across many turns. The goal is not a summary but verifiable facts: which object was discussed, what happened to it, when the state started and ended, who said it, and in which turn.

Keyword search fails here: “we can offer you a tariff” is not a fact, “my neighbour's internet is down” is not the customer's service, and “moved it to in-progress yesterday” closes the old status and opens a new one. The model has to read context, not match words.

## Example

A fragment of a real dev call (ASR noise preserved):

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

CPU prediction (trimmed to two of four facts):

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
      "source": {"turn_idx": 5, "span": null, "quote": "Счотмю. Заявка 5350 была со статусом «принята», а сегодня она дищамедена в статус «выполнена». То есть по ней работы уже завершены."}
    },
    {
      "object": {"name": "заявка 5350", "type": "ticket"},
      "attribute": "ticket_status",
      "value": "выполнена",
      "polarity": 1,
      "speaker": "operator",
      "valid_from": "2026-03-29",
      "valid_to": null,
      "source": {"turn_idx": 5, "span": null, "quote": "Счотмю. Заявка 5350 была со статусом «принята», а сегодня она дищамедена в статус «выполнена». То есть по ней работы уже завершены."}
    }
  ]
}
```

The model closes the previous status at the transition date and opens the new one. `span=null` is allowed by the schema: the service returns the source turn and its full text, not character offsets.

*In this call the start of “принята” is predicted as 19 March instead of 18 March — a typical transition-boundary error, documented in [REPORT](reports/REPORT.md).*

## How it works

```mermaid
flowchart LR
    A[Call: call_id, started_at, turns] --> B[Input validation]
    B --> C[Context windows<br/>6 target + 3 neighbours + up to 2 far mentions]
    C --> D[Qwen2.5-0.5B + LoRA<br/>greedy generation]
    D --> E[Compact rows<br/>turn, attr, object, value, polarity, day offsets]
    E --> F[Deterministic assembly<br/>ISO dates, source by idx, dedup]
    F --> G[Schema-compliant facts]
```

- **One model.** The LoRA adapter is merged into the base; no cascade and no separate `date_extractor` at inference.
- **Day offsets instead of dates.** The model predicts `-10`, `0`, `+1` days from `started_at`; code converts them to ISO. Shorter and more robust than generating date strings.
- **Deterministic post-processing.** Quote and speaker come from the original turn by `idx`; schema, intervals and duplicates are checked in code.

## Quickstart

Python 3.11 is required. Full instructions, Docker and training: [RUNBOOK.md](RUNBOOK.md).

```bash
git clone https://github.com/Koomaz/compact_fact_extraction.git
cd compact_fact_extraction

python3.11 -m venv .venv
source .venv/bin/activate
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.lock

# Weights live in the original team release
gh release download v1.0.0 \
  --repo romasntlv/compactfactextraction-team3 \
  --pattern qwen-merged.tar.gz --pattern SHA256SUMS
python3 tools/check_downloads.py qwen-merged.tar.gz
tar -xzf qwen-merged.tar.gz

python -m src.cli \
  --input data/curve24_input.jsonl \
  --output /tmp/cfe_predictions.jsonl \
  --device cpu --dtype float32 --threads 4 --warmup
```

HTTP:

```bash
DEVICE=cpu CPU_THREADS=4 MODEL_DIR=./models/merged \
  python -m uvicorn src.api:app --host 127.0.0.1 --port 8000 --workers 1

curl http://127.0.0.1:8000/health
curl -H 'Content-Type: application/json' \
  --data-binary @data/example_request.json \
  http://127.0.0.1:8000/extract
```

`POST /extract` takes `call_id`, `started_at`, `turns` (`idx`, `speaker`, `text`). The input must not contain `facts`. OpenAPI: `/docs`.

## Results

Public val (383 calls, official evaluator 2.1) and full dev (385 calls, T4):

| Metric | Organizer baseline | Qwen, val | Qwen, dev |
|---|---:|---:|---:|
| temporal_recall | 47.06% | **51.25%** (328/640) | 52.13% (318/610) |
| state_accuracy | 53.45% | **56.82%** (354/623) | 56.09% (327/583) |
| fact_precision | 33.48% | **51.81%** | 50.73% |
| fact_recall | 38.05% | **58.05%** | 57.40% |
| grounding_turn | 78.35% | **81.89%** | 81.85% |

T4 FP16: **6.40 s/call** (p95 10.38 s), 562 calls/hour, 1.27 GiB peak allocated. Apple M4 CPU FP32: **9.88 s/call**, 2.75 GiB RSS. Details: [RESOURCE_QUALITY](reports/RESOURCE_QUALITY.md).

Parameter count: 494M vs the published 744B of GLM-5.3 without MTP — about **1506×**. This compares model size, not measured speedup.

## Limitations

- **Synthetic corpus.** The data imitates calls with ASR noise; it is not real customer traffic. Transfer to real calls is not validated.
- **A 0.5B model makes mistakes** on transition dates, object linking and agreements. On five short hand-written traps it returned an empty result only 1/5 times. See [REPORT](reports/REPORT.md).
- **`source.span=null`**, so `grounding_span=N/A`. The schema allows this; `grounding_turn` is evaluated.
- **The hidden test is unavailable**, and the packaged build has no repeated full-val run. The new dev result is separate.
- **Docker was verified only for Linux ARM64 CPU.** x86_64 and CUDA builds are untested. CPU Docker HTTP is slow (27–39 s/call) because it is virtualised Linux, not native CPU.
- **Prototype, not production.** No load testing, SLA or disputed-fact workflow.

## Docs

- [MODEL_CARD.md](MODEL_CARD.md) — model, data, metrics, limitations.
- [RUNBOOK.md](RUNBOOK.md) — setup, Docker, HTTP, training, resume.
- [reports/REPORT.md](reports/REPORT.md) — architecture, error analysis, resources.
- [reports/RESOURCE_QUALITY.md](reports/RESOURCE_QUALITY.md) — three measured modes.
- [docs/case/schema.md](docs/case/schema.md) — fact schema and ontology.
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) — provenance and licenses.
- [LICENSE.md](LICENSE.md) — MIT for team code and docs.

## License

Team code and documentation are **MIT** ([LICENSE.md](LICENSE.md)). Case materials provided by the organizers (`docs/case/`, `train/case_data/`, gold data) are not MIT-licensed and remain under the organizers' terms. The Qwen2.5-0.5B-Instruct base is Apache-2.0; see [models/LICENSE.Qwen](models/LICENSE.Qwen).
