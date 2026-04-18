# NLP Toolbox

All toolbox scripts live here. Run from **project root** (parent of `toolbox/`).

| Script | Purpose |
|--------|---------|
| `ner_toolbox.py` | GUI: To Doccano, To Training, Train, API, Demo |
| `to_doccano.py` | CLI: Convert scanscribe .txt or raw JSONL → Doccano import JSONL |

**Launch GUI:** from project root run `python toolbox/ner_toolbox.py` or double-click `launch_toolbox.bat`.

**CLI:** `python toolbox/to_doccano.py` (uses defaults) or `python toolbox/to_doccano.py -i path/to/input.txt -o path/to/output.jsonl`.
