# NLP — Multi-Task ModernBERT Dispatch NER & Sequence Classification

Fine-tune and serve a **Single Multi-Task ModernBERT** (`answerdotai/ModernBERT-base`) model performing both:

1. **Named Entity Recognition (NER):** `UNIT`, `EVT_TYPE`, `LOC`, `ADDRESS`, `TIME`, `STATUS`
2. **Sequence Classification:** `INITIAL_DISPATCH`, `DISPATCH_TO_UNIT`, `UNIT_TO_DISPATCH`, `UNIT_ACKNOWLEDGE`, `NOISE_OR_GARBLED`, `UNIT_TO_UNIT`

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

Install a **PyTorch** build that matches your OS/CUDA from [pytorch.org](https://pytorch.org/get-started/locally/) if the default wheel is not what you need.

## Project layout

| Path | Role |
|------|------|
| `multitask_model.py` | Shared `ModernBertModel` encoder with NER token head + Sequence Classification head |
| `ner_inference.py` | Unified inference engine with ModernBERT BPE whole-word grouping and noise suppression |
| `train_ner.py` | Multi-task trainer supporting unified JSONL and optional legacy BIO/Doccano JSONL |
| `dataset_generator/` | PyQt6 GUI (`main.py`) + CLI (`generator.py`) with dynamic label registry & class-balanced sampling |
| `api.py` | Flask REST API (`POST /analyze`, `POST /predict`, `GET /health`) |
| `demo_app.py` | Streamlit demo UI with sequence probabilities, color-coded NER highlights, and local JSONL saver |
| `toolbox/ner_toolbox.py` | Tkinter launcher GUI for conversions, training, API, and demo |
| `doccano_to_training.py` | Legacy CLI: Doccano JSONL → BIO training file |
| `data/` | Local datasets (**gitignored** — create this folder yourself) |
| `models/` | Exported checkpoints (weight files **gitignored** — see `.gitignore`) |

**Privacy:** Anything under `data/`, all `*.jsonl`, spreadsheets, and paths like `personal/` / `private/` / `scratch/` are listed in `.gitignore` so personal exports stay on your machine.

## Common commands

```powershell
# 1. Generate synthetic multi-task training data (or use PyQt6 GUI: python dataset_generator/main.py)
python dataset_generator/generator.py --config dataset_generator/default_config.json --length 2000 --seed 42 --output dataset_generator/output.jsonl

# 2. Train Multi-Task ModernBERT (can mix multiple JSONL files)
python train_ner.py --data dataset_generator/output.jsonl --output models/incident_modernbert_multitask --epochs 5 --batch-size 8 --lr 3e-5 --bf16

# 3. Serve REST API (/analyze + /predict + /health)
python api.py --model models/incident_modernbert_multitask --port 5000 --suppress-ner-on-noise

# 4. Launch Streamlit evaluation & sample-correction UI
python -m streamlit run demo_app.py
```

Use `launch_toolbox.bat` / `launch_demo.bat` from the repo root on Windows if you prefer shortcuts.
