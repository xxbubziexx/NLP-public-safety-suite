"""
Flask REST API for Multi-Task ModernBERT (NER + Sequence Classification).
- POST / and POST /predict: returns [{ "label", "start_offset", "end_offset" }, ...]
- POST /analyze: returns combined sequence classification + NER entities payload
- GET /health: returns loaded model metadata
"""

import argparse
from pathlib import Path

from flask import Flask, jsonify, request

from ner_inference import UnifiedPredictor

app = Flask(__name__)
PREDICTOR: UnifiedPredictor | None = None
MIN_SCORE = 0.0
AGGREGATION = "first"
SUPPRESS_NER_ON_NOISE = False
NOISE_THRESHOLD = 0.5


def load_ner(model_path: Path) -> UnifiedPredictor:
    global PREDICTOR
    PREDICTOR = UnifiedPredictor(model_path)
    return PREDICTOR


def _extract_text() -> str:
    data = request.get_json(silent=True)
    if data is None:
        data = request.form.to_dict() if request.form else {}
    return str(data.get("text") or "")


@app.route("/", methods=["POST"])
@app.route("/predict", methods=["POST"])
def predict():
    text = _extract_text()
    if not text:
        return jsonify({"error": "Missing 'text' in request body"}), 400
    if PREDICTOR is None:
        return jsonify({"error": "Model not loaded"}), 503
    try:
        res = PREDICTOR.predict(
            text,
            min_score=MIN_SCORE,
            aggregation=AGGREGATION,
            suppress_ner_on_noise=SUPPRESS_NER_ON_NOISE,
            noise_threshold=NOISE_THRESHOLD,
        )
        payload = [
            {
                "label": e["label"],
                "start_offset": int(e["start_offset"]),
                "end_offset": int(e["end_offset"]),
            }
            for e in res["entities"]
        ]
        return jsonify(payload)
    except Exception as ex:
        return jsonify({"error": str(ex)}), 500


@app.route("/analyze", methods=["POST"])
def analyze():
    text = _extract_text()
    if not text:
        return jsonify({"error": "Missing 'text' in request body"}), 400
    if PREDICTOR is None:
        return jsonify({"error": "Model not loaded"}), 503
    try:
        res = PREDICTOR.predict(
            text,
            min_score=MIN_SCORE,
            aggregation=AGGREGATION,
            suppress_ner_on_noise=SUPPRESS_NER_ON_NOISE,
            noise_threshold=NOISE_THRESHOLD,
        )
        return jsonify(res)
    except Exception as ex:
        return jsonify({"error": str(ex)}), 500


@app.route("/health", methods=["GET"])
def health():
    if PREDICTOR is None:
        return jsonify({"status": "ok", "model_loaded": False})
    return jsonify(
        {
            "status": "ok",
            "model_loaded": True,
            "is_multitask": PREDICTOR.is_multitask,
            "model_type": PREDICTOR.meta.get("model_type"),
            "ner_labels": PREDICTOR.meta.get("ner_labels", []),
            "seq_labels": PREDICTOR.meta.get("seq_labels", []),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/incident_modernbert_multitask"),
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--min-score", type=float, default=0.0)
    parser.add_argument(
        "--aggregation",
        choices=["first", "average", "max"],
        default="first",
    )
    parser.add_argument(
        "--suppress-ner-on-noise",
        action="store_true",
        help="Suppress NER entities when seq_label == NOISE_OR_GARBLED above threshold",
    )
    parser.add_argument("--noise-threshold", type=float, default=0.5)
    args = parser.parse_args()

    global MIN_SCORE, AGGREGATION, SUPPRESS_NER_ON_NOISE, NOISE_THRESHOLD
    MIN_SCORE = args.min_score
    AGGREGATION = args.aggregation
    SUPPRESS_NER_ON_NOISE = args.suppress_ner_on_noise
    NOISE_THRESHOLD = args.noise_threshold

    if not args.model.exists():
        raise SystemExit(f"Model not found: {args.model}")
    load_ner(args.model)
    print(f"Model loaded from {args.model} (multitask={PREDICTOR.is_multitask})")
    print(f"API: http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
