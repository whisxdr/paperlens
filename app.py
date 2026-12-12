"""Streamlit interactive UI for PaperLens Hybrid RAG."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

import streamlit as st

API_URL = os.getenv("PAPERLENS_API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="PaperLens — Hybrid RAG", layout="wide")
st.title("PaperLens: Scientific Paper Hybrid RAG")

mode = st.selectbox("Retrieval Mode", ["bm25", "dense", "hybrid_rrf", "hybrid_rerank"])
top_k = st.slider("Top-K Passages", min_value=1, max_value=10, value=5)
extractive_only = st.checkbox(
    "Extractive only (cite the top passage, no LLM)",
    value=True,
    help="Uncheck to send the passages to the configured LLM endpoint.",
)
question = st.text_input("Ask a question about the indexed papers:")

if st.button("Search & Answer") and question.strip():
    payload = json.dumps(
        {"question": question, "mode": mode, "top_k": top_k, "extractive_only": extractive_only}
    ).encode("utf-8")
    req = urllib.request.Request(
        url=f"{API_URL}/query",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except json.JSONDecodeError as exc:
        st.error(f"The PaperLens API returned invalid JSON: {exc}")
        st.stop()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        try:
            detail = json.loads(detail).get("detail", detail)
        except (json.JSONDecodeError, AttributeError):
            pass
        st.error(f"API returned {exc.code}: {detail}")
        st.stop()
    except (urllib.error.URLError, TimeoutError) as exc:
        st.error(f"Could not reach the PaperLens API at {API_URL}: {exc}")
        st.stop()

    if not isinstance(data, dict) or "answer" not in data or "passages" not in data:
        st.error("The PaperLens API returned an unexpected response shape.")
        st.stop()

    st.subheader("Grounded Answer")
    st.write(data["answer"])
    st.caption(
        f"Latency: {data.get('latency_ms', '?')} ms | Citations Valid: {data.get('citations_valid', '?')} | Abstained: {data.get('abstained', '?')}"
    )

    st.subheader("Retrieved Evidence Passages")
    for p in data["passages"]:
        with st.expander(f"[{p['paragraph_id']}] {p['section_name']} (score={p['score']})"):
            st.write(p["text"])
