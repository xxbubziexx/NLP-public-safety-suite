"""Convert raw data to Doccano NER import format.

Supports:
  - Scanscribe .txt: one line per transcript, [talkgroup] "transcript text"
  - Raw JSONL: {"text": "...", "entities": [{start_offset, end_offset, label}], ...}

Output: {"text": "...", "labels": [[start, end, "LABEL"], ...], "meta": {...}}

Run from project root: python toolbox/to_doccano.py [--input path] [--output path]
"""
import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = PROJECT_ROOT / "data" / "3-10-26" / "transcriptions to convert from scanscribe.txt"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "3-10-26" / "scanscribe_doccano.jsonl"


def _parse_scanscribe_line(line: str) -> tuple[str, str] | None:
    """Parse [talkgroup] "transcript text". Returns (talkgroup, text) or None."""
    line = line.strip()
    if not line:
        return None
    idx = line.find("] ")
    if idx == -1:
        return None
    talkgroup = line[1:idx].strip()
    rest = line[idx + 2 :].strip()
    if rest.startswith('"') and rest.endswith('"'):
        text = rest[1:-1].replace('\\"', '"')
    else:
        text = rest
    return (talkgroup, text) if text else None


def run(input_path: Path, output_path: Path) -> int:
    """Convert input to Doccano JSONL. Returns line count."""
    count = 0
    with open(input_path, encoding="utf-8") as f_in, open(output_path, "w", encoding="utf-8") as f_out:
        if input_path.suffix.lower() == ".txt":
            for line in f_in:
                parsed = _parse_scanscribe_line(line)
                if not parsed:
                    continue
                talkgroup, text = parsed
                out = {"text": text, "labels": []}
                if talkgroup:
                    out["meta"] = {"talkgroup": talkgroup}
                f_out.write(json.dumps(out, ensure_ascii=False) + "\n")
                count += 1
        else:
            for line in f_in:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                text = rec.get("text", "")
                entities = rec.get("entities", [])
                labels = [[e["start_offset"], e["end_offset"], e["label"]] for e in entities]
                out = {"text": text, "labels": labels}
                meta = {}
                if "id" in rec:
                    meta["id"] = rec["id"]
                for key in ("talkgroup", "timestamp", "score"):
                    val = (rec.get("metadata") or {}).get(key)
                    if val is not None:
                        meta[key] = val
                if meta:
                    out["meta"] = meta
                f_out.write(json.dumps(out, ensure_ascii=False) + "\n")
                count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description="Convert raw/scanscribe data to Doccano import JSONL")
    parser.add_argument("--input", "-i", type=Path, default=DEFAULT_INPUT, help="Input .txt or .jsonl")
    parser.add_argument("--output", "-o", type=Path, default=DEFAULT_OUTPUT, help="Output .jsonl")
    args = parser.parse_args()
    count = run(args.input, args.output)
    print(f"Wrote {count} lines to {args.output}")


if __name__ == "__main__":
    main()
