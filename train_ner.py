"""
Fine-tune answerdotai/ModernBERT-base jointly on NER (token classification)
and radio transmission Sequence Classification.
"""

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import Dataset
from transformers import AutoTokenizer, Trainer, TrainingArguments

from multitask_model import (
    CANONICAL_NER_ENTITY_TYPES,
    CANONICAL_SEQ_LABELS,
    ModernBertForMultiTask,
    ModernBertMultiTaskConfig,
    build_bio_label_list,
)


def _reconstruct_spans_from_bio(
    text: str,
    tokens: list[str],
    bio_labels: list[str],
) -> tuple[str, list[list[Any]]]:
    """Map legacy word-level BIO labels onto character offsets in `text`."""
    if not text:
        text = " ".join(tokens)

    token_spans: list[tuple[int, int]] = []
    cursor = 0
    for tok in tokens:
        pos = text.find(tok, cursor)
        if pos == -1:
            pos = cursor
        end = min(len(text), pos + len(tok))
        token_spans.append((pos, end))
        cursor = end

    spans: list[list[Any]] = []
    cur_start: int | None = None
    cur_end: int | None = None
    cur_lbl: str | None = None

    for (s, e), tag in zip(token_spans, bio_labels):
        if tag == "O" or not tag:
            if cur_lbl is not None and cur_start is not None and cur_end is not None:
                spans.append([cur_start, cur_end, cur_lbl])
            cur_start = cur_end = cur_lbl = None
            continue

        if tag.startswith("B-"):
            if cur_lbl is not None and cur_start is not None and cur_end is not None:
                spans.append([cur_start, cur_end, cur_lbl])
            cur_start, cur_end, cur_lbl = s, e, tag[2:]
        elif tag.startswith("I-"):
            lbl = tag[2:]
            if cur_lbl == lbl and cur_start is not None:
                cur_end = e
            else:
                if cur_lbl is not None and cur_start is not None and cur_end is not None:
                    spans.append([cur_start, cur_end, cur_lbl])
                cur_start, cur_end, cur_lbl = s, e, lbl
        else:
            if cur_lbl is not None and cur_start is not None and cur_end is not None:
                spans.append([cur_start, cur_end, cur_lbl])
            cur_start, cur_end, cur_lbl = s, e, tag

    if cur_lbl is not None and cur_start is not None and cur_end is not None:
        spans.append([cur_start, cur_end, cur_lbl])

    return text, spans


def _normalize_record(
    raw: dict[str, Any],
    allowed_ner_labels: set[str] | None,
) -> dict[str, Any] | None:
    """Normalize unified, Doccano, or legacy BIO-token JSONL record."""
    text = str(raw.get("text") or "")
    seq_label_raw = raw.get("seq_label")
    seq_label = str(seq_label_raw).strip() if seq_label_raw else None
    ner_labeled = bool(raw.get("ner_labeled", True))

    spans: list[tuple[int, int, str]] = []
    if "tokens" in raw and "labels" in raw and (
        not raw["labels"] or isinstance(raw["labels"][0], str)
    ):
        text, reconstructed = _reconstruct_spans_from_bio(
            text, list(raw["tokens"]), list(raw["labels"])
        )
        raw_spans = reconstructed
    elif "entities" in raw and raw["entities"]:
        raw_spans = [
            [
                int(e.get("start_offset", e.get("start", 0))),
                int(e.get("end_offset", e.get("end", 0))),
                str(e.get("label") or e.get("entity") or ""),
            ]
            for e in raw["entities"]
        ]
    else:
        raw_spans = raw.get("labels") or raw.get("label") or []

    if not text.strip():
        return None

    for item in raw_spans:
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            continue
        s, e, lbl = int(item[0]), int(item[1]), str(item[2]).strip()
        if not lbl or lbl == "O" or s >= e:
            continue
        if allowed_ner_labels is not None and lbl not in allowed_ner_labels:
            continue
        spans.append((max(0, s), min(len(text), e), lbl))

    return {
        "text": text,
        "spans": spans,
        "seq_label": seq_label,
        "ner_labeled": ner_labeled,
    }


def load_records(
    paths: list[Path],
    allowed_ner_labels: set[str] | None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in paths:
        if not path.exists():
            raise SystemExit(f"Data file not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                raw = json.loads(line)
                norm = _normalize_record(raw, allowed_ner_labels)
                if norm is not None:
                    records.append(norm)
    return records


def build_label_mappings(
    records: list[dict[str, Any]],
    allowed_ner_labels: set[str] | None,
) -> tuple[list[str], list[str]]:
    ner_types: set[str] = set()
    if allowed_ner_labels is not None:
        ner_types.update(allowed_ner_labels)
    for r in records:
        if r["ner_labeled"]:
            for _, _, lbl in r["spans"]:
                ner_types.add(lbl)
    if not ner_types:
        ner_types.update(CANONICAL_NER_ENTITY_TYPES)

    seq_types: set[str] = set(CANONICAL_SEQ_LABELS)
    for r in records:
        if r["seq_label"]:
            seq_types.add(r["seq_label"])

    return build_bio_label_list(sorted(ner_types)), sorted(seq_types)


def _build_char_span_map(
    spans: list[tuple[int, int, str]],
    text_len: int,
) -> list[tuple[int, str, int] | None]:
    """Assign each char (entity_idx, label, span_len); longer spans win overlaps."""
    char_map: list[tuple[int, str, int] | None] = [None] * text_len
    for ent_idx, (start, end, label) in enumerate(spans):
        span_len = end - start
        for pos in range(max(0, start), min(end, text_len)):
            cur = char_map[pos]
            if cur is None or span_len > cur[2]:
                char_map[pos] = (ent_idx, label, span_len)
    return char_map


def tokenize_and_align_multitask(
    records: list[dict[str, Any]],
    tokenizer,
    ner_label2id: dict[str, int],
    seq_label2id: dict[str, int],
    max_length: int = 512,
) -> list[dict[str, Any]]:
    """
    Tokenize raw text directly (matching inference BPE/WordPiece behavior) and align
    character spans to `offset_mapping`, propagating B- -> I- across subwords.
    """
    tokenized: list[dict[str, Any]] = []
    o_id = ner_label2id["O"]

    for rec in records:
        text: str = rec["text"]
        enc = tokenizer(
            text,
            return_offsets_mapping=True,
            truncation=True,
            max_length=max_length,
            padding=False,
            return_attention_mask=True,
        )
        offsets = enc["offset_mapping"]
        char_map = _build_char_span_map(rec["spans"], len(text)) if rec["ner_labeled"] else []

        ner_ids: list[int] = []
        prev_entity_idx: int | None = None

        for tok_s, tok_e in offsets:
            if tok_s == tok_e:
                ner_ids.append(-100)
                continue
            if not rec["ner_labeled"]:
                ner_ids.append(-100)
                continue

            s, e = int(tok_s), int(tok_e)
            while s < e and text[s].isspace():
                s += 1
            while e > s and text[e - 1].isspace():
                e -= 1

            if s >= e:
                ner_ids.append(o_id)
                prev_entity_idx = None
                continue

            matched = None
            for pos in range(s, e):
                if pos < len(char_map) and char_map[pos] is not None:
                    matched = char_map[pos]
                    break

            if matched is None:
                ner_ids.append(o_id)
                prev_entity_idx = None
                continue

            ent_idx, lbl, _ = matched
            if ent_idx == prev_entity_idx:
                tag = f"I-{lbl}"
                ner_ids.append(ner_label2id.get(tag, ner_label2id.get(f"B-{lbl}", o_id)))
            else:
                tag = f"B-{lbl}"
                ner_ids.append(ner_label2id.get(tag, o_id))
                prev_entity_idx = ent_idx

        seq_lbl = rec["seq_label"]
        seq_id = seq_label2id[seq_lbl] if (seq_lbl and seq_lbl in seq_label2id) else -100

        tokenized.append(
            {
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
                "ner_labels": ner_ids,
                "seq_labels": seq_id,
            }
        )
    return tokenized


def stratified_split(
    records: list[dict[str, Any]],
    val_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically shuffle and split records stratified by seq_label."""
    rng = random.Random(seed)
    buckets: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        key = rec["seq_label"] or "__NONE__"
        buckets.setdefault(key, []).append(rec)

    train_records: list[dict[str, Any]] = []
    val_records: list[dict[str, Any]] = []

    for bucket in buckets.values():
        rng.shuffle(bucket)
        if len(bucket) == 1:
            train_records.extend(bucket)
            continue
        n_val = max(1, int(round(len(bucket) * val_ratio)))
        n_val = min(n_val, len(bucket) - 1)
        val_records.extend(bucket[:n_val])
        train_records.extend(bucket[n_val:])

    if not val_records and len(train_records) > 1:
        val_records.append(train_records.pop())

    rng.shuffle(train_records)
    rng.shuffle(val_records)
    return train_records, val_records


@dataclass
class MultiTaskDataCollator:
    """Dynamic padding collator for joint NER and Sequence Classification batches."""

    tokenizer: Any
    pad_label_id: int = -100

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0

        input_ids: list[list[int]] = []
        attention_mask: list[list[int]] = []
        ner_labels: list[list[int]] = []
        seq_labels: list[int] = []

        for f in features:
            pad_len = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [pad_id] * pad_len)
            attention_mask.append(f["attention_mask"] + [0] * pad_len)
            ner_labels.append(f["ner_labels"] + [self.pad_label_id] * pad_len)
            seq_labels.append(int(f["seq_labels"]))

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "ner_labels": torch.tensor(ner_labels, dtype=torch.long),
            "seq_labels": torch.tensor(seq_labels, dtype=torch.long),
        }


def _extract_bio_spans(tags: list[str]) -> set[tuple[int, int, str]]:
    """Extract (start_idx, end_idx_exclusive, label) spans from a BIO tag sequence."""
    spans: set[tuple[int, int, str]] = set()
    cur_start: int | None = None
    cur_lbl: str | None = None

    for idx, tag in enumerate(tags):
        if tag == "O":
            if cur_lbl is not None and cur_start is not None:
                spans.add((cur_start, idx, cur_lbl))
            cur_start = cur_lbl = None
        elif tag.startswith("B-"):
            if cur_lbl is not None and cur_start is not None:
                spans.add((cur_start, idx, cur_lbl))
            cur_start = idx
            cur_lbl = tag[2:]
        elif tag.startswith("I-"):
            lbl = tag[2:]
            if cur_lbl != lbl:
                if cur_lbl is not None and cur_start is not None:
                    spans.add((cur_start, idx, cur_lbl))
                cur_start = idx
                cur_lbl = lbl
        else:
            if cur_lbl is not None and cur_start is not None:
                spans.add((cur_start, idx, cur_lbl))
            cur_start = idx
            cur_lbl = tag

    if cur_lbl is not None and cur_start is not None:
        spans.add((cur_start, len(tags), cur_lbl))
    return spans


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def make_compute_metrics(
    ner_id2label: dict[int, str],
    seq_id2label: dict[int, str],
):
    """Build Trainer compute_metrics reporting span-level NER and Sequence metrics."""

    def compute_metrics(eval_preds) -> dict[str, float]:
        ner_logits, seq_logits = eval_preds.predictions
        ner_labels, seq_labels = eval_preds.label_ids

        # ---- NER span-level evaluation ----
        ner_preds = np.argmax(ner_logits, axis=-1)
        tp_by_lbl: dict[str, int] = {}
        fp_by_lbl: dict[str, int] = {}
        fn_by_lbl: dict[str, int] = {}

        for pred_seq, gold_seq in zip(ner_preds, ner_labels):
            valid_mask = gold_seq != -100
            if not np.any(valid_mask):
                continue
            gold_tags = [ner_id2label.get(int(i), "O") for i in gold_seq[valid_mask]]
            pred_tags = [ner_id2label.get(int(i), "O") for i in pred_seq[valid_mask]]
            gold_spans = _extract_bio_spans(gold_tags)
            pred_spans = _extract_bio_spans(pred_tags)

            for sp in pred_spans & gold_spans:
                tp_by_lbl[sp[2]] = tp_by_lbl.get(sp[2], 0) + 1
            for sp in pred_spans - gold_spans:
                fp_by_lbl[sp[2]] = fp_by_lbl.get(sp[2], 0) + 1
            for sp in gold_spans - pred_spans:
                fn_by_lbl[sp[2]] = fn_by_lbl.get(sp[2], 0) + 1

        total_tp = sum(tp_by_lbl.values())
        total_fp = sum(fp_by_lbl.values())
        total_fn = sum(fn_by_lbl.values())
        ner_p, ner_r, ner_f1 = _prf(total_tp, total_fp, total_fn)

        metrics: dict[str, float] = {
            "ner_precision": ner_p,
            "ner_recall": ner_r,
            "ner_f1": ner_f1,
        }
        all_ner_lbls = sorted(set(tp_by_lbl) | set(fp_by_lbl) | set(fn_by_lbl))
        for lbl in all_ner_lbls:
            p, r, f1 = _prf(
                tp_by_lbl.get(lbl, 0),
                fp_by_lbl.get(lbl, 0),
                fn_by_lbl.get(lbl, 0),
            )
            metrics[f"ner_{lbl}_f1"] = f1

        # ---- Sequence Classification evaluation ----
        seq_preds = np.argmax(seq_logits, axis=-1)
        valid_seq = seq_labels != -100
        if np.any(valid_seq):
            gold_s = seq_labels[valid_seq]
            pred_s = seq_preds[valid_seq]
            seq_acc = float(np.mean(gold_s == pred_s))
            f1_list: list[float] = []
            for cls_id, cls_name in sorted(seq_id2label.items()):
                tp = int(np.sum((pred_s == cls_id) & (gold_s == cls_id)))
                fp = int(np.sum((pred_s == cls_id) & (gold_s != cls_id)))
                fn = int(np.sum((pred_s != cls_id) & (gold_s == cls_id)))
                _, _, f1 = _prf(tp, fp, fn)
                if np.any(gold_s == cls_id) or np.any(pred_s == cls_id):
                    f1_list.append(f1)
                metrics[f"seq_{cls_name}_f1"] = f1
            seq_macro_f1 = sum(f1_list) / len(f1_list) if f1_list else 0.0
            metrics["seq_accuracy"] = seq_acc
            metrics["seq_macro_f1"] = seq_macro_f1
        else:
            metrics["seq_accuracy"] = 0.0
            metrics["seq_macro_f1"] = 0.0

        return metrics

    return compute_metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Multi-Task ModernBERT (NER + Sequence Classification)"
    )
    parser.add_argument(
        "--data",
        type=Path,
        nargs="+",
        default=[Path("all_train.jsonl")],
        help="One or more input JSONL files (unified generator or legacy BIO)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/incident_modernbert_multitask"),
        help="Output model directory",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="answerdotai/ModernBERT-base",
        help="Pretrained transformer model name or path",
    )
    parser.add_argument(
        "--allowed-ner-labels",
        nargs="*",
        default=list(CANONICAL_NER_ENTITY_TYPES),
        help="Allowed NER entity types (default: 6 canonical types; pass ALL to keep all)",
    )
    parser.add_argument("--seq-loss-weight", type=float, default=1.0)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-cuda", action="store_true", help="Force CPU")
    parser.add_argument("--fp16", action="store_true", help="Use FP16 on CUDA")
    parser.add_argument("--bf16", action="store_true", help="Use BF16 on CUDA")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    use_cuda = not args.no_cuda and torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    print(
        f"Using device: {device}"
        + (f" ({torch.cuda.get_device_name(0)})" if use_cuda else "")
    )

    use_bf16 = False
    use_fp16 = False
    if use_cuda and args.bf16:
        if torch.cuda.is_bf16_supported():
            use_bf16 = True
        else:
            print("Warning: bf16 not supported on this GPU; falling back to fp32.")
    elif use_cuda and args.fp16:
        use_fp16 = True

    allowed_ner: set[str] | None
    if args.allowed_ner_labels and [x.upper() for x in args.allowed_ner_labels] == ["ALL"]:
        allowed_ner = None
    else:
        allowed_ner = set(args.allowed_ner_labels or CANONICAL_NER_ENTITY_TYPES)

    records = load_records(args.data, allowed_ner)
    if not records:
        raise SystemExit(f"No records loaded from {args.data}")

    ner_label_list, seq_label_list = build_label_mappings(records, allowed_ner)
    ner_label2id = {lbl: idx for idx, lbl in enumerate(ner_label_list)}
    ner_id2label = {idx: lbl for idx, lbl in enumerate(ner_label_list)}
    seq_label2id = {lbl: idx for idx, lbl in enumerate(seq_label_list)}
    seq_id2label = {idx: lbl for idx, lbl in enumerate(seq_label_list)}

    print(f"Loaded {len(records)} records from {len(args.data)} file(s)")
    print("NER BIO Labels:", ner_label_list)
    print("Sequence Classes:", seq_label_list)

    print(f"Loading pretrained base model: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    config = ModernBertMultiTaskConfig.from_pretrained(
        args.model_name,
        ner_id2label={str(k): v for k, v in ner_id2label.items()},
        ner_label2id=ner_label2id,
        seq_id2label={str(k): v for k, v in seq_id2label.items()},
        seq_label2id=seq_label2id,
        seq_loss_weight=args.seq_loss_weight,
    )
    model = ModernBertForMultiTask.from_pretrained(
        args.model_name,
        config=config,
        ignore_mismatched_sizes=True,
    )

    train_records, val_records = stratified_split(records, args.val_ratio, args.seed)
    print(f"Split: train={len(train_records)}, val={len(val_records)}")

    train_data = tokenize_and_align_multitask(
        train_records, tokenizer, ner_label2id, seq_label2id, args.max_length
    )
    val_data = tokenize_and_align_multitask(
        val_records, tokenizer, ner_label2id, seq_label2id, args.max_length
    )

    train_ds = Dataset.from_list(train_data)
    val_ds = Dataset.from_list(val_data)
    data_collator = MultiTaskDataCollator(tokenizer=tokenizer)

    training_args = TrainingArguments(
        output_dir=str(args.output),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="no",
        load_best_model_at_end=False,
        logging_steps=20,
        seed=args.seed,
        use_cpu=args.no_cuda,
        bf16=use_bf16,
        fp16=use_fp16,
        label_names=["ner_labels", "seq_labels"],
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
        compute_metrics=make_compute_metrics(ner_id2label, seq_id2label),
    )

    trainer.train()
    eval_metrics = trainer.evaluate()

    args.output.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.output))
    tokenizer.save_pretrained(str(args.output))

    clean_metrics = {
        k: round(float(v), 4) if isinstance(v, (int, float, np.floating)) else v
        for k, v in eval_metrics.items()
    }
    metrics_path = args.output / "eval_metrics.json"
    metrics_path.write_text(json.dumps(clean_metrics, indent=2), encoding="utf-8")

    print("\n=== Validation Metrics ===")
    print(
        f"NER P={clean_metrics.get('eval_ner_precision', 0):.4f}  "
        f"R={clean_metrics.get('eval_ner_recall', 0):.4f}  "
        f"F1={clean_metrics.get('eval_ner_f1', 0):.4f}"
    )
    print(
        f"SEQ Acc={clean_metrics.get('eval_seq_accuracy', 0):.4f}  "
        f"Macro-F1={clean_metrics.get('eval_seq_macro_f1', 0):.4f}"
    )
    print(f"Model + metrics saved to {args.output}")


if __name__ == "__main__":
    main()
