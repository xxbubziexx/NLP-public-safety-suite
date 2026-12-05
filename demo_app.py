"""
Streamlit evaluation app for Multi-Task ModernBERT (NER + Sequence Classification)
and legacy NER checkpoints on public safety radio transcripts.
"""

import html
import json
from pathlib import Path
from typing import Any

import streamlit as st

from multitask_model import CANONICAL_SEQ_LABELS
from ner_inference import UnifiedPredictor, inspect_model_dir

ENTITY_COLORS: dict[str, tuple[str, str]] = {
    "UNIT": ("#1f4e78", "#d6ecff"),
    "EVT_TYPE": ("#7a271a", "#fde4e1"),
    "LOC": ("#14532d", "#dcfce7"),
    "ADDRESS": ("#5b21b6", "#ede9fe"),
    "TIME": ("#854d0e", "#fef9c3"),
    "STATUS": ("#155e75", "#cffafe"),
}
DEFAULT_ENTITY_COLOR = ("#374151", "#f3f4f6")

SEQ_BADGE_COLORS: dict[str, str] = {
    "INITIAL_DISPATCH": "#b91c1c",
    "DISPATCH_TO_UNIT": "#1d4ed8",
    "UNIT_TO_DISPATCH": "#047857",
    "UNIT_ACKNOWLEDGE": "#0f766e",
    "UNIT_TO_UNIT": "#6d28d9",
    "NOISE_OR_GARBLED": "#4b5563",
}

PRESET_TRANSCRIPTS: dict[str, str] = {
    "INITIAL_DISPATCH": "At 1432, 3104, 3108 respond to a residential structure fire at 147 Redbud Street nearest cross US 67 at Maple Street.",
    "DISPATCH_TO_UNIT": "204 that's clear, you've been attached to the traffic stop at 1015 Highway K.",
    "UNIT_TO_DISPATCH": "Central 3104, show me on scene at 147 Redbud Street at 1438.",
    "UNIT_ACKNOWLEDGE": "204 10-4, en route.",
    "UNIT_TO_UNIT": "3104 to 3108, pull past 147 Redbud Street and stage at Walmart on 21.",
    "NOISE_OR_GARBLED": "uh... ... Thank you for watching.",
}


@st.cache_resource
def load_predictor(model_path: str) -> UnifiedPredictor | None:
    p = Path(model_path)
    if not p.exists():
        return None
    return UnifiedPredictor(p)


def _discover_models(models_dir: Path) -> list[dict[str, Any]]:
    if not models_dir.exists():
        return []
    metas = [inspect_model_dir(d) for d in models_dir.iterdir() if d.is_dir()]
    metas.sort(
        key=lambda m: (
            0 if m["is_multitask"] else (1 if m["model_type"] == "modernbert" else 2),
            m["name"],
        )
    )
    return metas


def _format_model_label(meta: dict[str, Any]) -> str:
    if meta["is_multitask"]:
        tag = "Multi-Task ModernBERT"
    elif meta["model_type"] == "modernbert":
        tag = "ModernBERT NER"
    else:
        tag = f"legacy {meta['model_type']}"
    return f"{meta['name']} [{tag}]"


def _render_highlighted_html(text: str, entities: list[dict[str, Any]]) -> str:
    """Render HTML-escaped text with inline color-coded NER entity badges."""
    sorted_ents = sorted(entities, key=lambda e: (e["start_offset"], e["end_offset"]))
    parts: list[str] = []
    cursor = 0
    for ent in sorted_ents:
        s = int(ent["start_offset"])
        e = int(ent["end_offset"])
        if s < cursor or s >= e:
            continue
        if s > cursor:
            parts.append(html.escape(text[cursor:s]))
        lbl = str(ent["label"])
        fg, bg = ENTITY_COLORS.get(lbl, DEFAULT_ENTITY_COLOR)
        span_txt = html.escape(text[s:e])
        lbl_txt = html.escape(lbl)
        score = float(ent.get("score", 0.0))
        parts.append(
            f'<span style="background:{bg};color:{fg};border:1px solid {fg};'
            f'border-radius:5px;padding:1px 6px;margin:0 2px;font-weight:600;'
            f'display:inline-block;" title="score={score:.3f}">'
            f'{span_txt} <sup style="font-size:0.7em;opacity:0.85;">{lbl_txt}</sup>'
            f"</span>"
        )
        cursor = e
    if cursor < len(text):
        parts.append(html.escape(text[cursor:]))

    return (
        '<div style="line-height:2.0;font-size:1.05rem;padding:14px;'
        'border-radius:8px;border:1px solid rgba(128,128,128,0.35);">'
        + "".join(parts)
        + "</div>"
    )


def main() -> None:
    st.set_page_config(
        page_title="ScanScribe ModernBERT NLP Demo",
        page_icon="📻",
        layout="wide",
    )
    st.title("📻 ScanScribe ModernBERT NLP Demo")
    st.caption(
        "Joint NER (UNIT, EVT_TYPE, LOC, ADDRESS, TIME, STATUS) & Radio Transmission Sequence Classification"
    )

    models_dir = Path("models")
    metas = _discover_models(models_dir)
    if not metas:
        st.error(
            "No models found in `models/`. Train a Multi-Task ModernBERT model first with:\n\n"
            "`python train_ner.py --data dataset_generator/output.jsonl --output models/incident_modernbert_multitask --bf16`"
        )
        return

    with st.sidebar:
        st.header("Model & Inference")
        labels = [_format_model_label(m) for m in metas]
        selected_idx = st.selectbox(
            "Checkpoint",
            range(len(metas)),
            format_func=lambda idx: labels[idx],
        )
        meta = metas[selected_idx]

        with st.spinner("Loading model..."):
            predictor = load_predictor(meta["path"])
        if predictor is None:
            st.error(f"Failed to load {meta['path']}")
            return

        st.markdown(
            f"**Type:** `{'Multi-Task' if meta['is_multitask'] else 'NER-only'}` (`{meta['model_type']}`)\n\n"
            f"**Device:** `{predictor.device}`  |  **Max length:** `{meta['max_position_embeddings']}`\n\n"
            f"**NER labels:** {', '.join(f'`{x}`' for x in meta['ner_labels']) or '—'}"
        )
        if meta["seq_labels"]:
            st.markdown(
                "**Seq classes:** " + ", ".join(f"`{x}`" for x in meta["seq_labels"])
            )

        if meta.get("eval_metrics"):
            with st.expander("Saved eval_metrics.json"):
                em = meta["eval_metrics"]
                c1, c2 = st.columns(2)
                c1.metric("NER F1", f"{em.get('eval_ner_f1', 0.0):.3f}")
                c2.metric("Seq Macro-F1", f"{em.get('eval_seq_macro_f1', 0.0):.3f}")
                st.json(em)

        st.divider()
        min_score = st.slider("Min NER confidence", 0.0, 0.95, 0.30, 0.05)
        aggregation = st.selectbox("Subword aggregation", ["first", "average", "max"])
        suppress_noise = st.checkbox(
            "Suppress NER on NOISE_OR_GARBLED",
            value=bool(meta["is_multitask"]),
            disabled=not meta["is_multitask"],
        )
        noise_threshold = st.slider(
            "Noise suppression threshold",
            0.1,
            0.95,
            0.50,
            0.05,
            disabled=not (meta["is_multitask"] and suppress_noise),
        )

    # ---- Presets & Transcript Input ----
    st.subheader("Radio Transcript")
    preset_cols = st.columns(len(PRESET_TRANSCRIPTS))
    if "demo_transcript" not in st.session_state:
        st.session_state["demo_transcript"] = PRESET_TRANSCRIPTS["INITIAL_DISPATCH"]

    for col, (cls_name, sample_txt) in zip(preset_cols, PRESET_TRANSCRIPTS.items()):
        if col.button(cls_name, use_container_width=True):
            st.session_state["demo_transcript"] = sample_txt

    text = st.text_area(
        "Transcript text",
        key="demo_transcript",
        height=120,
    )
    run_clicked = st.button("Run Analysis", type="primary")

    if run_clicked or text.strip():
        result = predictor.predict(
            text,
            min_score=min_score,
            aggregation=aggregation,
            suppress_ner_on_noise=suppress_noise,
            noise_threshold=noise_threshold,
        )

        col_seq, col_ner = st.columns([1, 2])

        with col_seq:
            st.subheader("Sequence Classification")
            if result["seq_label"]:
                seq_lbl = result["seq_label"]
                seq_sc = float(result["seq_score"] or 0.0)
                badge_bg = SEQ_BADGE_COLORS.get(seq_lbl, "#334155")
                st.markdown(
                    f'<div style="background:{badge_bg};color:white;padding:10px 14px;'
                    f'border-radius:8px;font-weight:700;font-size:1.05rem;">'
                    f'{html.escape(seq_lbl)} &nbsp; ({seq_sc:.1%})</div>',
                    unsafe_allow_html=True,
                )
                st.caption(f"Inference latency: {result['latency_ms']:.1f} ms")
                if result["suppressed_by_noise"]:
                    st.warning("NER entities suppressed because clip classified as NOISE_OR_GARBLED.")

                st.markdown("**Class probabilities**")
                for cls_name, prob in result["seq_scores"].items():
                    st.progress(min(max(float(prob), 0.0), 1.0), text=f"{cls_name}: {prob:.1%}")
            else:
                st.info("Legacy NER-only checkpoint (no sequence classification head).")
                st.caption(f"Inference latency: {result['latency_ms']:.1f} ms")

        with col_ner:
            st.subheader("Highlighted NER Entities")
            entities = result["entities"]
            st.markdown(_render_highlighted_html(text, entities), unsafe_allow_html=True)

            if entities:
                st.markdown("**Extracted spans**")
                st.dataframe(
                    [
                        {
                            "label": e["label"],
                            "text": e["text"],
                            "start_offset": e["start_offset"],
                            "end_offset": e["end_offset"],
                            "score": round(float(e["score"]), 3),
                        }
                        for e in entities
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No NER entities detected above threshold.")

        tab_analyze, tab_doccano = st.tabs(["/analyze JSON", "/predict (offset-only) JSON"])
        with tab_analyze:
            st.json(
                {
                    "seq_label": result["seq_label"],
                    "seq_score": round(float(result["seq_score"]), 4)
                    if result["seq_score"] is not None
                    else None,
                    "seq_scores": {k: round(float(v), 4) for k, v in result["seq_scores"].items()},
                    "suppressed_by_noise": result["suppressed_by_noise"],
                    "latency_ms": round(float(result["latency_ms"]), 2),
                    "entities": [
                        {
                            "label": e["label"],
                            "start_offset": e["start_offset"],
                            "end_offset": e["end_offset"],
                            "text": e["text"],
                            "score": round(float(e["score"]), 4),
                        }
                        for e in entities
                    ],
                }
            )
        with tab_doccano:
            st.json(
                [
                    {
                        "label": e["label"],
                        "start_offset": e["start_offset"],
                        "end_offset": e["end_offset"],
                    }
                    for e in entities
                ]
            )

        with st.expander("Save / Correct Sample to Local JSONL (replaces Doccano)"):
            seq_options = meta["seq_labels"] or list(CANONICAL_SEQ_LABELS)
            default_seq_idx = (
                seq_options.index(result["seq_label"])
                if result["seq_label"] in seq_options
                else 0
            )
            chosen_seq = st.selectbox("Confirmed Sequence Label", seq_options, index=default_seq_idx)
            ner_labeled_flag = st.checkbox("NER spans are accurately labeled", value=True)
            default_spans_json = json.dumps(
                [[e["start_offset"], e["end_offset"], e["label"]] for e in entities]
            )
            edited_spans_text = st.text_input(
                "Entity spans [[start, end, label], ...]",
                value=default_spans_json,
            )
            out_file = st.text_input("Append to JSONL path", value="data/manual_samples.jsonl")
            if st.button("Append Sample to JSONL"):
                try:
                    parsed_spans = json.loads(edited_spans_text) if ner_labeled_flag else []
                    record = {
                        "text": text,
                        "labels": parsed_spans,
                        "seq_label": chosen_seq,
                        "ner_labeled": ner_labeled_flag,
                    }
                    target = Path(out_file)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    st.success(f"Appended sample to {target}")
                except Exception as exc:
                    st.error(f"Could not save sample: {exc}")


if __name__ == "__main__":
    main()
