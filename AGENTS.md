# NLP Public Safety Suite — Agent Guidelines & Operational Protocol

Welcome to the **NLP Public Safety Suite** — the dedicated Multi-Task Named Entity Recognition (NER) and Radio Transmission Sequence Classification pipeline for the **ScanScribe** public safety intelligence ecosystem.

This repository provides tools, converters, synthetic data generators, and training harnesses to fine-tune `answerdotai/ModernBERT-base` jointly on token-level NER and transmission-level Sequence Classification across police, fire, and EMS dispatch transcripts. It also provides a unified inference engine (`ner_inference.py`), a Flask REST API (`api.py`), and a Streamlit evaluation UI (`demo_app.py`).

> **CRITICAL ENVIRONMENT CONTEXT**:  
> Development is conducted across different workstations and diverse AI models (Gemini, Claude, GPT, etc.). Real-world dispatch transcripts, proprietary radio logs, and massive generated datasets reside in this workspace. All AI models and agents operating in this repository must strictly adhere to these rules to protect private audio transcripts, preserve token budgets, and prevent pipeline degradation.

---

## 1. Prime Directives

### Directive 1: Strict Dataset Quarantine & Zero Context Exhaustion (High-Context Areas)
1. **Never read, cat, grep, or dump bulk dataset files into context:**
   * Files such as `all.jsonl`, `all_train.jsonl`, `*.jsonl`, `*.csv`, `*.tsv`, and anything inside the `data/` directory are **quarantined high-context zones**.
   * Ingesting full dataset files quickly exhausts context limits, degrades reasoning, and risks exposing private or sensitive dispatch logs.
2. **Inspection via Tools & Scripts Only:**
   * If you need to verify schema or validate data formatting, inspect the parser/generator code (`doccano_to_training.py`, `generator.py`, `toolbox/ner_toolbox.py`) or write a temporary scratch script that reads 1–2 sample records using `itertools.islice`.
   * Never open or display files exceeding a few kilobytes of text records.

### Directive 2: Git Hygiene & Data Privacy
1. **Never commit datasets, audio transcript dumps, or model weights:**
   * Model weight binaries (`*.safetensors`, `pytorch_model.bin`, `*.pt`, `*.ckpt`) and training/evaluation corpora (`data/`, `*.jsonl`, `personal/`, `private/`, `scratch/`) are strictly gitignored.
   * Check `git status` before finishing any task to guarantee no dataset artifacts or weights are staged.
2. **Respect `.gitignore` and `.cursorignore`:**
   * Verify that newly generated files or test dumps follow the project's ignore policies.

### Directive 3: Tokenization, BIO Tagging & Label Alignment Invariants
1. **BIO Tagging Standard:**
   * Token-level datasets must adhere to BIO tagging (`B-<LABEL>`, `I-<LABEL>`, `O`).
   * The `"O"` (outside) label must always occupy index 0 in `label2id` mappings (`sorted(labels, key=lambda x: (x != "O", x))`).
2. **Subword & Tokenizer Alignment (WordPiece & Byte-Level BPE):**
   * `train_ner.py` must tokenize raw `text` directly using `return_offsets_mapping=True` (never pre-split word lists without spaces on byte-level BPE models like ModernBERT, which alters token IDs due to missing `Ġ` space prefixes). Subsequent subwords within a single entity convert from `B-<LABEL>` to `I-<LABEL>`.
   * Shared inference (`ner_inference.py`) must group subword tokens into whole words using character offsets before BIO decoding and trim leading/trailing whitespace and outer punctuation so character offsets remain exact.
3. **Punctuation & Whitespace Boundary Integrity:**
   * Word tokenization must split punctuation into separate tokens so trailing punctuation (e.g. `3161,` or `Main St.`) does not bleed punctuation characters into entity spans or cause label misalignment.
4. **Deterministic Overlap Resolution:**
   * When converting character offsets to tokens, overlapping entity spans must be resolved deterministically, prioritizing longer spans over shorter ones (`_resolve_overlaps`).

### Directive 4: REST API Contract Stability
1. **Strict NER Endpoint Format (`POST /` and `POST /predict`):**
   * `api.py` maintains backward compatibility for Doccano/offset-only callers on `POST /` and `POST /predict`:
     ```json
     [
       { "label": "LOC", "start_offset": 0, "end_offset": 10 },
       { "label": "EVT_TYPE", "start_offset": 15, "end_offset": 27 }
     ]
     ```
   * Offsets are 0-based character indices into the original, un-tokenized document string (`start_offset` inclusive, `end_offset` exclusive).
   * Combined multi-task predictions (Sequence Classification + NER entities) are served on `POST /analyze`.

### Directive 5: Resource-Conscious Training & Determinism
1. **Disk Space Conservation:**
   * In `train_ner.py`, maintain `save_strategy="no"` in `TrainingArguments` to prevent checkpoint dumping on every epoch, which rapidly fills local storage with multi-gigabyte models.
2. **Hardware Acceleration & Fallback:**
   * Scripts must automatically leverage CUDA if available (`torch.cuda.is_available()`) while cleanly supporting `--no-cuda` for CPU environments and `--fp16` for modern GPUs.
3. **Seeding:**
   * Preserve deterministic training runs via explicit seeds (`--seed 42`, `torch.manual_seed`).

---

## 2. Repository Architecture & Component Map

| Path | Component | Responsibility & Description |
| :--- | :--- | :--- |
| `multitask_model.py` | **Multi-Task Model** | `ModernBertForMultiTask` (`ModernBertModel` shared encoder + NER token head + Sequence Classification head) and `ModernBertMultiTaskConfig` with `-100` head loss masking. |
| `ner_inference.py` | **Shared Inference Engine** | `UnifiedPredictor` supporting both Multi-Task ModernBERT and legacy NER-only checkpoints with whole-word BPE grouping, offset trimming, and noise suppression. |
| `train_ner.py` | **Multi-Task Trainer** | Fine-tunes `answerdotai/ModernBERT-base` jointly on unified JSONL (plus optional legacy BIO/Doccano JSONL), using raw-text offset alignment, stratified splits, and span-level/macro-F1 evaluation (`eval_metrics.json`). |
| `doccano_to_training.py` | **Legacy Converter** | Standalone CLI converting legacy Doccano export JSONL into token-level BIO format. |
| `api.py` | **Multi-Task REST API** | Flask REST service powered by `ner_inference.py`. Exposes `POST /` & `/predict` (offset array), `POST /analyze` (sequence class + entities), and `GET /health`. |
| `demo_app.py` | **Streamlit Verification UI** | Interactive evaluation UI displaying Sequence Classification probabilities, color-coded NER highlights, saved `eval_metrics.json`, and optional local JSONL sample saving. |
| `doccano_auto_label_config.md` | **Doccano Integration Spec** | Legacy setup guide for Doccano Custom REST Request configuration. |
| `toolbox/ner_toolbox.py` | **Unified Desktop GUI** | Tkinter desktop suite for conversions, multi-task training launcher, API server, and demo launcher. |
| `toolbox/to_doccano.py` | **Raw Ingest Converter** | CLI converting ScanScribe `[talkgroup] "transcript"` logs or raw JSONL into Doccano import format. |
| `toolbox/README.md` | **Toolbox Docs** | Usage instructions for `ner_toolbox.py` and `to_doccano.py`. |
| `dataset_generator/` | **Synthetic Generation Suite** | PyQt6 application (`main.py`), class-balanced multi-task synthesis engine (`generator.py`), and configuration banks (`default_config.json`, `custom_config.json`) with dynamic NER/sequence label registry. |
| `models/` | **Model Checkpoints** | Directory containing fine-tuned model artifacts. Checkpoint weights are gitignored. |
| `data/` | **Local Datasets (Quarantined)** | Storage for local raw transcripts and training corpora. Strictly gitignored and excluded from AI agent context. |
| `launch*.bat` | **Windows Launchers** | Batch script shortcuts for virtual environment activation and rapid launching of the toolbox, demo app, and shell. |

---

## 3. Canonical Annotation Taxonomy

### A. NER Entity Labels (6 Core Types; `"O"` at Index 0)

| Label | Description | Dispatch Examples |
| :--- | :--- | :--- |
| **`UNIT`** | Responding units, badges, dispatch callsigns, apparatus | *"3104"*, *"Engine 3104"*, *"920"*, *"5102"* |
| **`EVT_TYPE`** | Nature of the incident, call type, crime, or medical event | *"traffic stop"*, *"residential structure fire"*, *"chest pain"* |
| **`LOC`** | General landmarks, businesses, highways, intersections, mileposts | *"Walmart on 21"*, *"US 67 at Maple Street"*, *"Circle K at Highway K"* |
| **`ADDRESS`** | Explicit numbered street addresses | *"147 Redbud Street"*, *"10233 Male Lane"*, *"4014 Season Drive"* |
| **`TIME`** | Wall-clock or dispatch times | *"1432"*, *"08:15"* |
| **`STATUS`** | Operational status of responding resources | *"en route"*, *"on scene"*, *"in service"*, *"clear"*, *"staging"* |

### B. Sequence Classification Labels (6 Single-Label Classes)

| Class | Description |
| :--- | :--- |
| **`INITIAL_DISPATCH`** | Dispatch initiating a new call / paging units with incident details |
| **`DISPATCH_TO_UNIT`** | Dispatch acknowledging, attaching, or updating a unit |
| **`UNIT_TO_DISPATCH`** | Field unit reporting status, arrival, or scene updates to dispatch |
| **`UNIT_ACKNOWLEDGE`** | Short unit acknowledgment (`"10-4"`, `"copy"`, `"en route"`) |
| **`UNIT_TO_UNIT`** | Direct unit-to-unit tactical or coordination traffic |
| **`NOISE_OR_GARBLED`** | Static, unintelligible audio, or Whisper hallucinations (`"Thank you for watching."`) |

---

## 4. Operational Protocols & Workflows

### Workflow 1: Dataset Generation & Augmentation
* Use `dataset_generator/main.py` (PyQt6 UI) or headless CLI `python dataset_generator/generator.py --config dataset_generator/custom_config.json --length 2000 --seed 42 --output dataset_generator/output.jsonl` to create unified multi-task corpora (`text`, `labels`, `seq_label`, `ner_labeled`).
* Unit IDs are synthesized using modular agency prefix formulas (`make_unit_id(prefix, tail)`).
* User custom configurations are saved to `dataset_generator/custom_config.json` without destroying defaults; v1 string templates remain backward-compatible.

### Workflow 2: Ingestion & Legacy Conversion (Optional)
* ScanScribe live transcripts formatted as `[talkgroup] "transcript text"` or raw JSON dumps can be preprocessed via `toolbox/to_doccano.py` or `demo_app.py`'s local JSONL saver (`data/manual_samples.jsonl`).

### Workflow 3: Multi-Task Model Training (`train_ner.py`)
* Standard ModernBERT training command (supports mixing unified generator JSONL and legacy NER JSONL):
  ```powershell
  python train_ner.py --data dataset_generator/output.jsonl --output models/incident_modernbert_multitask --epochs 5 --batch-size 8 --lr 3e-5 --bf16
  ```
* Use `--fp16` or omit precision flags for FP32, and `--no-cuda` for CPU environments.
* Outputs model weights, tokenizer files, and `eval_metrics.json` (NER span P/R/F1 + Sequence accuracy & macro-F1).

### Workflow 4: REST API (`api.py`)
* Start the prediction service:
  ```powershell
  python api.py --model models/incident_modernbert_multitask --port 5000 --suppress-ner-on-noise
  ```
* Endpoints: `POST /analyze` (combined `seq_label` + `entities`), `POST /` & `POST /predict` (offset-only array), `GET /health`.

### Workflow 5: Model Verification (`demo_app.py`)
* Launch the Streamlit demo to inspect Sequence Classification probabilities and highlighted NER spans interactively:
  ```powershell
  python -m streamlit run demo_app.py
  ```
* Supports switching between Multi-Task ModernBERT and legacy checkpoints in `models/`.

---

## 5. Architectural Guardrails for AI Agents

1. **Top-Level Imports Only:**
   * All Python imports must be placed at the top of files. Never introduce inline imports inside functions.
2. **Cross-Platform Path Handling:**
   * Always use `pathlib.Path` for filesystem operations. Do not concatenate paths with hardcoded backslashes `\` or slashes `/`.
3. **Explicit UTF-8 Encoding:**
   * All file operations involving text, JSON, or JSONL must specify `encoding="utf-8"`:
     ```python
     with open(file_path, "r", encoding="utf-8") as f:
     ```
4. **No Destructive Overwrites of Configs:**
   * When enhancing `dataset_generator/default_config.json` or templates, ensure backward compatibility with existing prefix groups, templates, and vocabulary banks.
5. **GUI Decoupling:**
   * Keep GUI logic (`tkinter` in `ner_toolbox.py`, `PyQt6` in `dataset_generator/main.py`) clean and decoupled from core processing logic (`to_doccano.py`, `generator.py`, `doccano_to_training.py`). Core logic must remain callable via headless CLI scripts.

---

## 6. Inter-Model Blackboard & Handoff Protocol

Development in this repository is shared between multiple AI models and human developers. To maintain continuous context across sessions without regressions:

1. **Read `ACTIVE_CONTEXT.md` First:**
   * At the beginning of any session, check [`ACTIVE_CONTEXT.md`](ACTIVE_CONTEXT.md) for the latest architectural state, recent model actions, and active tasks.
2. **Update `ACTIVE_CONTEXT.md` on Completion:**
   * When finishing a task or transitioning between models, append a concise handoff entry documenting:
     * Model name & date.
     * Summary of changes made.
     * Files touched.
     * Pending tasks or open items for the next agent.
