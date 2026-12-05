"""
Shared inference engine for Multi-Task ModernBERT (NER + Sequence Classification)
and legacy single-task NER checkpoints.
"""

import json
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from multitask_model import ModernBertForMultiTask, ModernBertMultiTaskConfig

OUTER_PUNCT = ",.;:?!"


def inspect_model_dir(model_path: Path) -> dict[str, Any]:
    """Read config.json and optional eval_metrics.json to describe a saved model."""
    model_path = Path(model_path)
    cfg_path = model_path / "config.json"
    cfg: dict[str, Any] = {}
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    architectures = list(cfg.get("architectures") or [])
    is_multitask = (
        cfg.get("multitask_type") == "modernbert_ner_seq"
        or "ModernBertForMultiTask" in architectures
    )

    if is_multitask:
        ner_map = cfg.get("ner_id2label") or {}
        seq_map = cfg.get("seq_id2label") or {}
    else:
        ner_map = cfg.get("id2label") or {}
        seq_map = {}

    ner_entities = sorted(
        {
            lbl[2:] if lbl.startswith(("B-", "I-")) else lbl
            for lbl in ner_map.values()
            if lbl and lbl != "O"
        }
    )
    seq_labels = [
        seq_map[k]
        for k in sorted(seq_map.keys(), key=lambda x: int(x))
        if seq_map[k]
    ]

    metrics_path = model_path / "eval_metrics.json"
    eval_metrics: dict[str, Any] | None = None
    if metrics_path.exists():
        try:
            eval_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            eval_metrics = None

    return {
        "path": str(model_path),
        "name": model_path.name,
        "is_multitask": is_multitask,
        "model_type": cfg.get("model_type", "unknown"),
        "architectures": architectures,
        "max_position_embeddings": int(cfg.get("max_position_embeddings", 512)),
        "ner_labels": ner_entities,
        "seq_labels": seq_labels,
        "eval_metrics": eval_metrics,
    }


def _trim_token_span(text: str, start: int, end: int) -> tuple[int, int]:
    """Strip leading/trailing whitespace from a character span."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _trim_outer_punctuation(text: str, start: int, end: int) -> tuple[int, int]:
    """Trim whitespace and stray outer punctuation unless the whole span is punctuation."""
    s, e = _trim_token_span(text, start, end)
    while s < e and text[s] in OUTER_PUNCT:
        s += 1
    while e > s and text[e - 1] in OUTER_PUNCT:
        e -= 1
    return _trim_token_span(text, s, e)


def _group_subwords_into_words(
    text: str,
    offsets: list[tuple[int, int]],
) -> list[dict[str, Any]]:
    """
    Group contiguous subword token indices into whole-word spans.

    Uses raw character offsets so ModernBERT byte-level BPE pieces (e.g. 'ĠRed' + 'bud')
    and BERT WordPiece pieces group identically without relying on '##' prefixes.
    """
    words: list[dict[str, Any]] = []
    for tok_idx, (raw_s, raw_e) in enumerate(offsets):
        if raw_s == raw_e:
            continue
        s, e = _trim_token_span(text, int(raw_s), int(raw_e))
        if s >= e:
            continue

        if words:
            prev = words[-1]
            prev_end = prev["end"]
            if prev_end == s and text[prev_end - 1].isalnum() and text[s].isalnum():
                prev["end"] = e
                prev["token_indices"].append(tok_idx)
                continue

        words.append({"start": s, "end": e, "token_indices": [tok_idx]})
    return words


def _aggregate_word_probs(
    ner_probs: torch.Tensor,
    token_indices: list[int],
    aggregation: str,
) -> torch.Tensor:
    sub = ner_probs[token_indices]
    if aggregation == "average":
        return sub.mean(dim=0)
    if aggregation == "max":
        return sub.max(dim=0).values
    return sub[0]


def _decode_bio_words(
    text: str,
    words: list[dict[str, Any]],
    ner_probs: torch.Tensor,
    ner_id2label: dict[int, str],
    aggregation: str,
    min_score: float,
) -> list[dict[str, Any]]:
    """Aggregate subword probabilities to words, decode BIO tags, and return clean spans."""
    raw_spans: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    for w in words:
        word_probs = _aggregate_word_probs(ner_probs, w["token_indices"], aggregation)
        pred_id = int(torch.argmax(word_probs).item())
        score = float(word_probs[pred_id].item())
        tag = ner_id2label.get(pred_id, "O")

        if tag == "O":
            if current is not None:
                raw_spans.append(current)
                current = None
            continue

        if tag.startswith("B-"):
            if current is not None:
                raw_spans.append(current)
            current = {
                "label": tag[2:],
                "start": w["start"],
                "end": w["end"],
                "scores": [score],
            }
        elif tag.startswith("I-"):
            lbl = tag[2:]
            if current is not None and current["label"] == lbl:
                current["end"] = w["end"]
                current["scores"].append(score)
            else:
                if current is not None:
                    raw_spans.append(current)
                current = {
                    "label": lbl,
                    "start": w["start"],
                    "end": w["end"],
                    "scores": [score],
                }
        else:
            if current is not None:
                raw_spans.append(current)
            current = {
                "label": tag,
                "start": w["start"],
                "end": w["end"],
                "scores": [score],
            }

    if current is not None:
        raw_spans.append(current)

    entities: list[dict[str, Any]] = []
    for sp in raw_spans:
        avg_score = sum(sp["scores"]) / len(sp["scores"])
        if avg_score < min_score:
            continue
        s, e = _trim_outer_punctuation(text, sp["start"], sp["end"])
        if s >= e:
            continue
        entities.append(
            {
                "label": sp["label"],
                "start_offset": s,
                "end_offset": e,
                "text": text[s:e],
                "score": avg_score,
            }
        )
    return entities


class UnifiedPredictor:
    """Unified predictor for both Multi-Task ModernBERT and legacy NER checkpoints."""

    def __init__(self, model_path: Path, use_cuda: bool = True) -> None:
        self.model_path = Path(model_path)
        self.meta = inspect_model_dir(self.model_path)
        self.is_multitask: bool = bool(self.meta["is_multitask"])
        self.device = torch.device(
            "cuda" if use_cuda and torch.cuda.is_available() else "cpu"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_path))

        if self.is_multitask:
            config = ModernBertMultiTaskConfig.from_pretrained(str(self.model_path))
            self.model = ModernBertForMultiTask.from_pretrained(
                str(self.model_path), config=config
            )
            self.ner_id2label = config.get_ner_id2label()
            self.seq_id2label = config.get_seq_id2label()
        else:
            self.model = AutoModelForTokenClassification.from_pretrained(str(self.model_path))
            raw_id2label = getattr(self.model.config, "id2label", {}) or {}
            self.ner_id2label = {int(k): str(v) for k, v in raw_id2label.items()}
            self.seq_id2label = {}

        self.model.to(self.device)
        self.model.eval()
        self.max_length = min(int(self.meta.get("max_position_embeddings", 512)), 8192)

    def predict(
        self,
        text: str,
        min_score: float = 0.0,
        aggregation: str = "first",
        suppress_ner_on_noise: bool = False,
        noise_threshold: float = 0.5,
    ) -> dict[str, Any]:
        """Run single-pass prediction returning sequence classification and NER spans."""
        if not text or not text.strip():
            return {
                "seq_label": None,
                "seq_score": None,
                "seq_scores": {},
                "entities": [],
                "suppressed_by_noise": False,
                "latency_ms": 0.0,
            }

        t0 = time.perf_counter()
        enc = self.tokenizer(
            text,
            return_offsets_mapping=True,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        )
        offsets = [(int(s), int(e)) for s, e in enc["offset_mapping"][0].tolist()]
        model_inputs = {
            "input_ids": enc["input_ids"].to(self.device),
            "attention_mask": enc["attention_mask"].to(self.device),
        }

        with torch.no_grad():
            outputs = self.model(**model_inputs)

        seq_label: str | None = None
        seq_score: float | None = None
        seq_scores: dict[str, float] = {}
        suppressed_by_noise = False

        if self.is_multitask and outputs.seq_logits is not None:
            seq_probs = torch.softmax(outputs.seq_logits[0].float(), dim=-1)
            raw_scores = {
                self.seq_id2label[idx]: float(seq_probs[idx].item())
                for idx in range(len(self.seq_id2label))
                if idx in self.seq_id2label
            }
            seq_scores = dict(sorted(raw_scores.items(), key=lambda kv: kv[1], reverse=True))
            if seq_scores:
                seq_label, seq_score = next(iter(seq_scores.items()))

        if (
            suppress_ner_on_noise
            and seq_label == "NOISE_OR_GARBLED"
            and (seq_score or 0.0) >= noise_threshold
        ):
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "seq_label": seq_label,
                "seq_score": seq_score,
                "seq_scores": seq_scores,
                "entities": [],
                "suppressed_by_noise": True,
                "latency_ms": dt_ms,
            }

        ner_logits = outputs.ner_logits if self.is_multitask else outputs.logits
        ner_probs = torch.softmax(ner_logits[0].float(), dim=-1).cpu()
        words = _group_subwords_into_words(text, offsets)
        entities = _decode_bio_words(
            text=text,
            words=words,
            ner_probs=ner_probs,
            ner_id2label=self.ner_id2label,
            aggregation=aggregation,
            min_score=min_score,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "seq_label": seq_label,
            "seq_score": seq_score,
            "seq_scores": seq_scores,
            "entities": entities,
            "suppressed_by_noise": suppressed_by_noise,
            "latency_ms": dt_ms,
        }
