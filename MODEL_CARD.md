# Model Card: CompactFactExtraction Qwen

## Model details

| Field | Value |
|---|---|
| Base model | `Qwen/Qwen2.5-0.5B-Instruct`, revision `7ae557604adf67be50417f59c2c2f167def9a775` |
| Fine-tuning | LoRA r=32, alpha=64, dropout=0.05; checkpoint-2142 |
| Inference form | LoRA merged into the base matrices; one decoder, greedy generation |
| Parameters | 494 032 768 after merge; 17 596 416 trainable LoRA parameters |
| Precision | FP16 merge; FP32 on CPU, FP16 on GPU |
| Config | [configs/inference.json](configs/inference.json) |
| License | Base: Apache-2.0 ([models/LICENSE.Qwen](models/LICENSE.Qwen)); team adapter/code: MIT ([LICENSE.md](LICENSE.md)) |
| Release | `qwen-merged.tar.gz`, `qwen-adapter.tar.gz` in the team release |

## Intended use

- **Input:** a Russian-language support call transcript as text — `call_id`, `started_at`, and `turns` with `idx`, `speaker` (`client` / `operator`), `text`. Audio is not accepted.
- **Output:** a list of facts with `object`, `attribute`, `value`, `polarity`, `valid_from`, `valid_to`, `speaker`, and `source` (`turn_idx`, `span`, `quote`).
- **Good fit:** prototyping fact extraction for CRM cards, call analytics, state-history checks, and downstream automation.
- **Not intended for:** ASR or speaker diarization, real-time streaming, languages other than Russian, or production decisions without validation on the target data.
- **Out of scope in this prototype:** a full CRM, automatic ticket closure, and integration with real operator systems.

## Training data

| Split | Size | Purpose |
|---|---:|---|
| Train | 3 541 calls | Original organizer corpus, split by account |
| Dev | 385 calls | Checkpoint and mode selection |
| Public val | 383 calls | Final evaluation of the selected checkpoint |
| Hidden test | — | Scored by the organizers; unavailable to the team |

- The original corpus is **synthetic**: a generator planned the facts before the text, and a QA judge confirmed they were spoken. “Real” in some historical file names means the original corpus, not real customer calls.
- Training windows: 15 533 original + 1 600 contrastive windows (eight trap families) = **17 133** windows.
- Training: 2 epochs, seed 42, one T4, about 4.1 hours, microbatch 1, gradient accumulation 16, FP16, gradient checkpointing, max length 2048.
- Train and dev are split by account; accounts do not overlap.
- There is **no control run without the 1 600 contrastive windows**, so their causal contribution is not measured.

## Evaluation

Official evaluator 2.1. Public val is a saved GPU run of the selected checkpoint; dev is a later run of the packaged build on a T4.

| Metric | Organizer baseline | Qwen, val | Qwen, dev |
|---|---:|---:|---:|
| temporal_recall | 47.06% (208/442) | **51.25%** (328/640) | 52.13% (318/610) |
| state_accuracy | 53.45% (333/623) | **56.82%** (354/623) | 56.09% (327/583) |
| fact_precision | 33.48% | **51.81%** | 50.73% |
| fact_recall | 38.05% | **58.05%** | 57.40% |
| grounding_turn | 78.35% | **81.89%** | 81.85% |
| grounding_span | N/A | N/A | N/A |

- `temporal_recall` is computed only over matched facts with a checkable date. Its denominator differs between systems; it is not the share of all events in the corpus.
- `grounding_span` is N/A because the service returns `span=null`. The schema allows this.
- The public thresholds (temporal ≥44.707%, state ≥51.45%) are passed on val. The hidden test is scored separately by the organizers.
- Error profile (dev): ticket statuses have high recall but confuse the start of the old status with the transition date; tariffs have low temporal accuracy; agreements are often missed and grounded to the wrong turn.

## Limitations

- **Synthetic data only.** The model has not been validated on real anonymized calls.
- **Capacity limits.** A 0.5B model makes date, object and agreement errors. On five short hand-written traps it correctly returned `facts: []` only once.
- **Noise robustness is limited.** A mild stress test on 96 calls moved temporal recall from 55.95% to 53.57% and kept state at 58.78%; this is a self-check, not a guarantee against hidden adversarial noise.
- **No production validation.** No load testing, SLA, monitoring, or a workflow for disputed facts.
- **Deployment coverage.** Docker was verified for Linux ARM64 CPU only; x86_64 and CUDA images are untested.
- **No repeated full-val run** of the packaged build; the original val and the new dev are separate results.

## Ethical and legal notes

- The corpus is synthetic and was provided by the hackathon organizers for the case. It is not MIT-licensed and is not relicensed here.
- Do not run the model on real customer calls without consent, anonymization, and a data-processing agreement.
- The base model is Apache-2.0; the merged weights are a derivative of Qwen plus the team's LoRA adapter. Keep the Qwen license and notice when redistributing.

## Reproduction

```bash
python -m unittest discover -s tests -v
python tools/verify_raw_codec.py
python evaluation/case_metrics.py data/val_gold.jsonl data/val_reference.jsonl
python train/build_training.py
python train/train.py --epochs 2 --train-data train/prepared/train_augmented.jsonl --output train/run
```

Full setup, Docker and GPU checks: [RUNBOOK.md](RUNBOOK.md). Architecture and error analysis: [reports/REPORT.md](reports/REPORT.md).
