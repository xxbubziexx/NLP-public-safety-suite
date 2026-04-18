# NLP — incident / dispatch NER

Fine-tune and run **named-entity recognition** on public-safety style text (BERT token classification). Includes Doccano-oriented converters, training, a small Flask API for auto-labeling, and a Streamlit demo.

## Quick start

```text
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

Install **PyTorch** build that matches your OS/CUDA from [pytorch.org](https://pytorch.org/get-started/locally/) if the default wheel is not what you need.

## Project layout

| Path | Role |
|------|------|
| `toolbox/ner_toolbox.py` | Main **GUI**: Doccano prep, training JSONL, launch `train_ner.py`, API, demo |
| `toolbox/to_doccano.py` | CLI for scanscribe / raw JSONL → Doccano import |
| `train_ner.py` | Fine-tune `dslim/bert-base-NER` head for custom labels |
| `doccano_to_training.py` | CLI: labeled JSONL → token/BIO training file |
| `api.py` | Flask NER endpoint for Doccano |
| `demo_app.py` | Streamlit smoke-test UI |
| `dataset_generator/` | Synthetic / templated dataset generation (PyQt GUI + `generator.py`) |
| `data/` | Local datasets (**gitignored** — create this folder yourself) |
| `models/` | Exported checkpoints (weight files **gitignored**; small configs/tokenizers may still be tracked — see `.gitignore`) |

**Privacy:** Anything under `data/`, all `*.jsonl`, spreadsheets, and paths like `personal/` / `private/` / `scratch/` are listed in `.gitignore` so personal exports stay on your machine. If something was committed before adding rules, run `git rm --cached -- <path>` once.

Details for the toolbox: [`toolbox/README.md`](toolbox/README.md).

## Common commands

```text
python toolbox/ner_toolbox.py
python train_ner.py --data all_train.jsonl --output models/incident_ner
python api.py --model models/incident_ner --port 5000
python -m streamlit run demo_app.py
```

Use `launch_toolbox.bat` / `launch_demo.bat` from the repo root on Windows if you prefer shortcuts.
