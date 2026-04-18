"""
Convert Doccano sequence-labeling JSONL to token-level training format.
Output: BIO-tagged tokens suitable for Hugging Face token classification.
"""

import json
import argparse
import re
from pathlib import Path


def _tokenize_whitespace(text: str) -> list[tuple[int, int, str]]:
    """
    Return list of (start, end, token) using a simple word+punct tokenizer.

    This splits words and keeps punctuation as separate tokens, so that
    tokens like "3161," become ["3161", ","], which makes label alignment
    more robust to punctuation.
    """
    tokens: list[tuple[int, int, str]] = []
    for m in re.finditer(r"\w+|[^\w\s]", text):
        tokens.append((m.start(), m.end(), m.group()))
    return tokens


def _resolve_overlaps(entities: list[dict], text_len: int) -> list[tuple[int, int, str]]:
    """
    Resolve overlapping spans: each char gets one label.
    Prefer longer span when overlaps occur.
    """
    char_labels: list[tuple[str, int]] = [(None, 0)] * text_len  # (label, span_len)

    for e in entities:
        label = e.get("label") or e.get("entity")
        start = e.get("start_offset", e.get("start", 0))
        end = e.get("end_offset", e.get("end", 0))
        span_len = end - start

        for i in range(start, min(end, text_len)):
            if i < 0:
                continue
            curr_label, curr_len = char_labels[i]
            if curr_label is None or span_len > curr_len:
                char_labels[i] = (label, span_len)

    return char_labels


def _chars_to_bio(
    char_labels: list[tuple[str, int]],
    token_spans: list[tuple[int, int, str]],
    text: str,
) -> list[str]:
    """Map character-level labels to BIO token-level labels."""
    bio = []
    for start, end, _ in token_spans:
        labels_in_token = [
            char_labels[i][0]
            for i in range(start, end)
            if i < len(char_labels) and char_labels[i][0]
        ]
        if not labels_in_token:
            bio.append("O")
            continue
        # Take the first label that appears in this token
        label = labels_in_token[0]

        # Determine if this token continues a span of the same label.
        # Walk backwards to the last labeled, non-whitespace character.
        is_continuation = False
        for i in range(start - 1, -1, -1):
            if i >= len(char_labels):
                continue
            prev_label = char_labels[i][0]
            if prev_label:
                if prev_label == label:
                    is_continuation = True
                break
            # Hit an unlabeled non-whitespace character: treat as a break.
            if not text[i].isspace():
                break

        bio.append(f"{'I' if is_continuation else 'B'}-{label}")
    return bio


def convert_record(record: dict) -> dict | None:
    """
    Convert one Doccano record to training format.
    Supports: entities (id, label, start_offset, end_offset) or label [[start,end,label],...]
    """
    text = record.get("text", "")
    if not text:
        return None

    entities = record.get("entities", [])
    if not entities and record.get("label"):
        # Alternative format: label = [[start, end, label], ...]
        entities = [
            {"start_offset": s, "end_offset": e, "label": l}
            for s, e, l in record["label"]
        ]

    token_spans = _tokenize_whitespace(text)
    if not token_spans:
        return None

    char_labels = _resolve_overlaps(entities, len(text))
    bio_labels = _chars_to_bio(char_labels, token_spans, text)

    tokens = [t for _, _, t in token_spans]
    return {
        "id": record.get("id"),
        "tokens": tokens,
        "labels": bio_labels,
        "text": text,
    }


def convert_file(
    input_path: Path,
    output_path: Path,
    include_empty: bool = False,
) -> int:
    """Convert JSONL file. Returns count of converted records."""
    count = 0
    with open(input_path, encoding="utf-8") as fin, open(output_path, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            converted = convert_record(record)
            if converted is None and not include_empty:
                continue
            if converted is not None:
                fout.write(json.dumps(converted, ensure_ascii=False) + "\n")
                count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description="Convert Doccano JSONL to NER training format")
    parser.add_argument("input", type=Path, help="Input JSONL file (e.g. all.jsonl)")
    parser.add_argument("-o", "--output", type=Path, help="Output JSONL (default: <input>_train.jsonl)")
    parser.add_argument("--include-empty", action="store_true", help="Include records with no entities")
    args = parser.parse_args()

    output = args.output or args.input.with_stem(args.input.stem + "_train").with_suffix(".jsonl")
    count = convert_file(args.input, output, args.include_empty)
    print(f"Converted {count} records -> {output}")


if __name__ == "__main__":
    main()
