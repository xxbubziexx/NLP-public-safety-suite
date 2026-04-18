"""
NER API for Doccano auto-labeling (Custom REST Request).
Returns sequence-labeling format: [{ "label": "LOC", "start_offset": 0, "end_offset": 5 }, ...]
"""

import argparse
from pathlib import Path

from flask import Flask, request, jsonify
from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

app = Flask(__name__)
NER_PIPELINE = None
MIN_SCORE = 0.0


def load_ner(model_path: Path):
    global NER_PIPELINE
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModelForTokenClassification.from_pretrained(str(model_path))
    NER_PIPELINE = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")


def merge_subwords(entities: list) -> list:
    merged = []
    for e in entities:
        word = e.get("word", "")
        start, end = e.get("start"), e.get("end")
        if word.startswith("##"):
            if merged and merged[-1].get("entity_group") == e.get("entity_group"):
                merged[-1]["word"] = merged[-1].get("word", "") + word[2:]
                merged[-1]["score"] = max(merged[-1].get("score", 0), e.get("score", 0))
                if end is not None:
                    merged[-1]["end"] = end
            else:
                merged.append({**e, "word": word[2:], "start": start, "end": end})
        else:
            merged.append(dict(e))
    return merged


def to_doccano_format(entities: list) -> list:
    """Convert to Doccano sequence labeling: [{ label, start_offset, end_offset }, ...]"""
    out = []
    for e in entities:
        if e.get("score", 0) < MIN_SCORE:
            continue
        start = e.get("start", e.get("start_offset", 0))
        end = e.get("end", e.get("end_offset", 0))
        if start is not None and end is not None:
            out.append({
                "label": e.get("entity_group", e.get("label", "O")),
                "start_offset": int(start),
                "end_offset": int(end),
            })
    return out


@app.route("/", methods=["POST"])
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    if data is None:
        data = request.form.to_dict() if request.form else {}
    text = data.get("text", "")
    if not text:
        return jsonify({"error": "Missing 'text' in request body"}), 400
    if NER_PIPELINE is None:
        return jsonify({"error": "Model not loaded"}), 503
    try:
        raw = NER_PIPELINE(text)
        merged = merge_subwords(raw)
        entities = to_doccano_format(merged)
        return jsonify(entities)
    except Exception as ex:
        return jsonify({"error": str(ex)}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": NER_PIPELINE is not None})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("models/incident_ner"))
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--min-score", type=float, default=0.0)
    args = parser.parse_args()

    global MIN_SCORE
    MIN_SCORE = args.min_score

    if not args.model.exists():
        raise SystemExit(f"Model not found: {args.model}")
    load_ner(args.model)
    print(f"Model loaded from {args.model}")
    print(f"API: http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
