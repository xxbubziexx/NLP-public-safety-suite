"""
Fine-tune dslim/bert-base-NER on public safety radio NER data.
Replaces classification head for custom labels (LOC, EVT_TYPE, UNIT, etc.).
"""

import json
import argparse
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    TrainingArguments,
    Trainer,
)


def load_data(path: Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def get_label_list(records: list[dict]) -> list[str]:
    labels = set()
    for r in records:
        labels.update(r["labels"])
    # Ensure "O" is index 0 and comes first
    return sorted(labels, key=lambda x: (x != "O", x))


def tokenize_and_align(
    records: list[dict], tokenizer, label2id: dict[str, int], max_length: int = 128
) -> list[dict]:
    tokenized: list[dict] = []
    for r in records:
        enc = tokenizer(
            r["tokens"],
            is_split_into_words=True,
            truncation=True,
            max_length=max_length,
            padding=False,
            return_tensors=None,
            return_attention_mask=True,
        )
        word_ids = enc.word_ids()
        label_ids: list[int] = []
        prev_word_id = None
        for wid in word_ids:
            if wid is None:
                label_ids.append(-100)
            elif wid >= len(r["labels"]):
                label_ids.append(-100)
            elif wid != prev_word_id:
                label_ids.append(label2id.get(r["labels"][wid], label2id["O"]))
            else:
                # BERT wordpiece: assign the same label to all subword pieces.
                # This prevents the model from learning only the first piece
                # (e.g., "4471" -> ["44","##7","##1"]) and predicting partial numbers.
                label_ids.append(label2id.get(r["labels"][wid], label2id["O"]))
            prev_word_id = wid
        tokenized.append(
            {
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
                "labels": label_ids,
            }
        )
    return tokenized


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("all_train.jsonl"))
    parser.add_argument(
        "--output", type=Path, default=Path("models/incident_ner")
    )
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-cuda", action="store_true", help="Force CPU (disable CUDA)"
    )
    parser.add_argument(
        "--fp16", action="store_true", help="Use mixed precision on GPU"
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    use_cuda = not args.no_cuda and torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    print(
        f"Using device: {device}"
        + (f" ({torch.cuda.get_device_name(0)})" if use_cuda else "")
    )

    records = load_data(args.data)
    if not records:
        raise SystemExit(f"No records loaded from {args.data}")

    label_list = get_label_list(records)
    print("Labels:", label_list)
    label2id = {l: i for i, l in enumerate(label_list)}
    id2label = {i: l for l, i in label2id.items()}
    num_labels = len(label_list)

    tokenizer = AutoTokenizer.from_pretrained("dslim/bert-base-NER")
    model = AutoModelForTokenClassification.from_pretrained(
        "dslim/bert-base-NER",
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    n_val = max(1, int(len(records) * args.val_ratio))
    train_records = records[:-n_val] if n_val < len(records) else records
    val_records = records[-n_val:] if n_val < len(records) else records[-1:]

    train_data = tokenize_and_align(
        train_records, tokenizer, label2id, args.max_length
    )
    val_data = tokenize_and_align(
        val_records, tokenizer, label2id, args.max_length
    )

    train_ds = Dataset.from_list(train_data)
    val_ds = Dataset.from_list(val_data)

    data_collator = DataCollatorForTokenClassification(
        tokenizer=tokenizer, padding=True
    )

    training_args = TrainingArguments(
        output_dir=str(args.output),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="no",  # don't write per-epoch checkpoints (saves disk)
        load_best_model_at_end=False,
        logging_steps=20,
        seed=args.seed,
        use_cpu=args.no_cuda,
        fp16=args.fp16 and use_cuda,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
    )

    trainer.train()
    trainer.save_model(str(args.output))
    tokenizer.save_pretrained(str(args.output))
    print(f"Model saved to {args.output}")


if __name__ == "__main__":
    main()

