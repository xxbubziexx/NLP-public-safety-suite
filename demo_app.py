"""
Demo app for testing NER models on public safety radio transcripts.
"""

import streamlit as st
from pathlib import Path

from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline


@st.cache_resource
def load_model(model_path: str):
    p = Path(model_path)
    if not p.exists():
        return None
    tokenizer = AutoTokenizer.from_pretrained(str(p))
    model = AutoModelForTokenClassification.from_pretrained(str(p))
    return pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")


def merge_subwords(entities: list) -> list:
    """Merge ## subword tokens with preceding token of same entity."""
    if not entities:
        return []
    merged = []
    for e in entities:
        word = e["word"]
        if word.startswith("##"):
            if merged and merged[-1]["entity_group"] == e["entity_group"]:
                merged[-1]["word"] += word[2:]
                merged[-1]["score"] = max(merged[-1]["score"], e["score"])
            else:
                merged.append({"entity_group": e["entity_group"], "word": word[2:], "score": e["score"]})
        else:
            merged.append({"entity_group": e["entity_group"], "word": word, "score": e["score"]})
    return merged


def extract_entities(ner_pipe, text: str, min_score: float = 0.0):
    if not text.strip():
        return []
    raw = ner_pipe(text)
    merged = merge_subwords(raw)
    return [e for e in merged if e["score"] >= min_score]


def main():
    st.set_page_config(page_title="Incident NER Demo", page_icon="📻", layout="wide")
    st.title("📻 Incident NER Demo")
    st.caption("Test NER models on public safety radio transcripts")

    models_dir = Path("models")
    model_dirs = sorted([d for d in models_dir.iterdir() if d.is_dir()]) if models_dir.exists() else []
    model_paths = [str(d) for d in model_dirs] or ["models/incident_ner"]
    model_dir = Path(st.selectbox("Model", model_paths))
    if not model_dir.exists():
        st.error(f"Model not found at {model_dir}. Train with: python train_ner.py --data all_train.jsonl")
        return

    with st.spinner("Loading model..."):
        ner_pipe = load_model(str(model_dir))
    if ner_pipe is None:
        st.error("Failed to load model")
        return
    st.success("Model loaded")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Input")
        default_text = "920, go ahead. We're dispatching fire for a vehicle fire at 15713 East State Highway 8, across West Hollow Drive. Female standing outside, no injuries."
        text = st.text_area("Paste radio transcript", value=default_text, height=200)

    with col2:
        st.subheader("Extracted entities")
        min_score = st.slider("Min confidence", 0.0, 0.9, 0.3, 0.05)
        run = st.button("Run NER", type="primary")
        if run and text:
            entities = extract_entities(ner_pipe, text, min_score)
            if entities:
                for e in entities:
                    st.markdown(f"**{e['entity_group']}**: `{e['word']}` ({float(e['score']):.2f})")
            else:
                st.info("No entities found")
            st.divider()
            st.subheader("Raw output")
            st.json([{"entity": e["entity_group"], "word": e["word"], "score": round(float(e["score"]), 3)} for e in entities])


if __name__ == "__main__":
    main()
