# NLP Suite Active Context & Inter-Model Blackboard

This living document is the **shared memory** between different AI models, human developers, and workstations working on the **NLP Public Safety Suite** (ScanScribe NER finetuning).

> **MANDATORY FOR ALL AGENTS:**  
> 1. Read this file at the start of every session.
> 2. Append a new entry to the **Handoff Log** below when completing your task or switching models/machines.
> 3. Never dump raw datasets or inspect quarantined high-context areas (`data/`, `*.jsonl`).

---

## 1. System Health & Current State

- **Repository Role:** Multi-Task ModernBERT (`answerdotai/ModernBERT-base`) for joint public-safety NER (`UNIT`, `EVT_TYPE`, `LOC`, `ADDRESS`, `TIME`, `STATUS`) and transmission Sequence Classification (`INITIAL_DISPATCH`, `DISPATCH_TO_UNIT`, `UNIT_TO_DISPATCH`, `UNIT_ACKNOWLEDGE`, `NOISE_OR_GARBLED`, `UNIT_TO_UNIT`).
- **Environment:** Windows dev workstation with Python 3.10+ / 3.11+ in `.venv`. PyTorch with CUDA (`NVIDIA GeForce RTX 3060`) and `transformers 5.2.0`.
- **Active Codebase State:**
  - `multitask_model.py` and `ner_inference.py` implement the shared encoder + dual heads and BPE-safe whole-word inference.
  - `dataset_generator/` supports structured templates (`seq_label`, `ner_labeled`), dynamic custom NER & sequence label palettes, `NOISE_OR_GARBLED` bank, ASR noise augmentation, and headless CLI while preserving v1 `custom_config.json` compatibility.
  - `train_ner.py` tokenizes raw `text` directly (`return_offsets_mapping=True`) to eliminate the ModernBERT `Ġ` space-prefix train/inference mismatch, supports multi-file mixing with `-100` head masking, and exports `eval_metrics.json`.
  - `demo_app.py` and `api.py` both run on `ner_inference.py` (`POST /analyze` + backward-compatible `POST /predict`).
  - Datasets quarantined in `data/` and `*.jsonl` (gitignored).

---

## 2. In-Progress Features & Next Objectives

- [x] Fix ModernBERT BPE raw-text train/inference tokenization parity.
- [x] Implement Multi-Task ModernBERT (`ModernBertForMultiTask`) and shared `ner_inference.py`.
- [x] Upgrade `dataset_generator` GUI & CLI with dynamic label palette and 6 sequence classes.
- [x] Upgrade `train_ner.py`, `demo_app.py`, `api.py`, and `toolbox/ner_toolbox.py`.
- [ ] Tag existing templates in `dataset_generator/custom_config.json` with their `seq_label` and `ner_labeled` flags in the PyQt6 GUI, then run a full training job to `models/incident_modernbert_multitask`.

---

## 3. Model Handoff Log

### Baseline Entry — 2026-10-10 | Gemini 3.8 Flash (Pair Programming Session)
- **Author/Model:** Gemini 3.8 Flash (Antigravity IDE)
- **Work Performed:**
  - Conducted full architectural analysis of the workspace (trainers, converters, GUI toolbox, synthetic dataset generator, REST API, demo app) while strictly quarantining dataset directories.
  - Authored comprehensive [`AGENTS.md`](AGENTS.md) defining prime directives, dataset quarantine policies, BIO tokenization standards, Doccano REST contracts, and architectural guardrails.
  - Established [`ACTIVE_CONTEXT.md`](ACTIVE_CONTEXT.md) blackboard for cross-model collaboration.
  - Initialized `.agents/skills/handoff/SKILL.md` to automate handoff transitions between models.

### Migration Entry — 2026-10-20 | Gemini 3.8 Flash (ModernBERT Conversion)
- **Author/Model:** Gemini 3.8 Flash (Antigravity IDE)
- **Work Performed:**
  - Converted default base pretrained model from `dslim/bert-base-NER` to `answerdotai/ModernBERT-base`.
  - Added `--model-name` CLI argument in [`train_ner.py`](train_ner.py#L84-L89) (defaulting to `answerdotai/ModernBERT-base`).
  - Updated subword labeling in `train_ner.py` to correctly map subsequent subwords of `B-<LABEL>` tokens to `I-<LABEL>`.
  - Verified `ModernBertForTokenClassification` and `word_ids()` alignment under PyTorch 2.6.0+cu124 and Transformers 5.2.0 via scratch test harness.
  - Upgraded [`api.py`](api.py#L24-L70) and [`demo_app.py`](demo_app.py#L21-L45) to handle byte-level BPE tokenizers and clean leading/trailing whitespace around entity offsets while retaining backward compatibility with WordPiece models.
  - Added Base Model configuration input field to the Train tab in [`toolbox/ner_toolbox.py`](toolbox/ner_toolbox.py#L288-L315).
  - Updated documentation in [`README.md`](README.md) and architectural directives in [`AGENTS.md`](AGENTS.md).
- **Pending / Next Steps:**
  - Train a new incident NER model with `python train_ner.py --data all_train.jsonl --output models/incident_ner_modernbert`.
  - Test the exported model in `demo_app.py` and verify inference latency and extraction accuracy.

### Multi-Task ModernBERT Upgrade — 2026-12-04 | Gemini 4 Neon (High)
- **Author/Model:** Gemini 4 Neon (High) (Antigravity IDE)
- **Work Performed:**
  - Designed and implemented [`multitask_model.py`](multitask_model.py) (`ModernBertForMultiTask`, `ModernBertMultiTaskConfig`) with one shared `ModernBertModel` encoder, NER token head (6 canonical entity types: `UNIT`, `EVT_TYPE`, `LOC`, `ADDRESS`, `TIME`, `STATUS`), 6-class Sequence Classification head (`INITIAL_DISPATCH`, `DISPATCH_TO_UNIT`, `UNIT_TO_DISPATCH`, `UNIT_ACKNOWLEDGE`, `NOISE_OR_GARBLED`, `UNIT_TO_UNIT`), `-100` head loss masking, and explicit classifier head initialization.
  - Created shared inference module [`ner_inference.py`](ner_inference.py) (`UnifiedPredictor`, `inspect_model_dir`) fixing ModernBERT BPE whole-word grouping via raw character offsets, trimming whitespace/outer punctuation, adding `NOISE_OR_GARBLED` NER suppression, and retaining backward compatibility with legacy BERT checkpoints.
  - Upgraded [`dataset_generator/generator.py`](dataset_generator/generator.py), [`dataset_generator/main.py`](dataset_generator/main.py), and [`dataset_generator/default_config.json`](dataset_generator/default_config.json) with structured templates (`seq_label`, `ner_labeled`), clickable Available Labels palettes (built-in + custom NER banks + extensible sequence classes), `noise_templates`, class-balanced sampling, independent multi-`{units}` draws, ASR noise augmentation, and headless CLI while keeping `custom_config.json` v1 compatibility intact.
  - Upgraded [`train_ner.py`](train_ner.py) to tokenize raw `text` directly (`return_offsets_mapping=True`, eliminating the `Ġ` BPE train/inference mismatch), support multi-file `--data` mixing (unified + legacy BIO/Doccano), stratified splitting, `--bf16`/`--fp16`, and joint NER span + Sequence macro-F1 evaluation written to `eval_metrics.json`.
  - Updated [`demo_app.py`](demo_app.py), [`api.py`](api.py), and [`toolbox/ner_toolbox.py`](toolbox/ner_toolbox.py) to use `UnifiedPredictor` and expose `/analyze`, color-coded NER highlights, sequence probability bars, and optional local JSONL sample saving.
  - Verified end-to-end: `py_compile`, `custom_config.json` load compatibility, 100% token-ID parity, 4-way loss masking, 2-epoch `bf16` CUDA smoke training (`NER F1=0.8000`, `SEQ Macro-F1=0.8479` on 180 synthetic records), `UnifiedPredictor` on both multi-task and legacy BERT checkpoints, and Flask test client (`/health`, `/predict`, `/analyze`).
- **Pending / Next Steps:**
  - Tag existing templates in `dataset_generator/custom_config.json` with their `seq_label` and `ner_labeled` values in the PyQt6 GUI, generate a full training corpus, and train `models/incident_modernbert_multitask`.
