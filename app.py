"""Streamlit interactive UI for PaperLens Hybrid RAG."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

import streamlit as st
from dotenv import load_dotenv

# Read .env before any PAPERLENS_* setting: the quickstart copies .env.example
# to .env, and without this the UI would ignore the key/timeout configured there.
load_dotenv()

API_URL = os.getenv("PAPERLENS_API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="PaperLens — Hybrid RAG", layout="wide")
st.title("PaperLens: Scientific Paper Hybrid RAG")


@st.cache_data(ttl=30, show_spinner=False)
def _api_health() -> dict | None:
    """Fetch the API health document; None when the API is unreachable."""
    try:
        with urllib.request.urlopen(f"{API_URL}/health", timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _api_headers() -> dict[str, str]:
    """JSON content type plus the API key when the deployment requires one."""
    headers = {"Content-Type": "application/json"}
    api_key = os.getenv("PAPERLENS_API_KEY", "").strip()
    if api_key:
        headers["X-API-Key"] = api_key
    return headers


def _api_timeout(mode: str) -> int:
    """Per-request timeout; reranking on CPU needs a much longer budget."""
    default = "120" if mode == "hybrid_rerank" else "30"
    raw = os.getenv("PAPERLENS_API_TIMEOUT", default)
    try:
        return max(1, int(raw))
    except ValueError:
        return int(default)


health = _api_health()
available_modes = health.get("available_modes") if health else None
if not isinstance(available_modes, list) or not available_modes:
    # Fail closed: the API defaults to BM25-only, so never offer neural modes
    # whose availability could not be confirmed.
    st.warning(
        "Could not confirm API capabilities; offering BM25 only. "
        "Is the PaperLens API running?"
        if health is None
        else "The API reported no retrieval modes; offering BM25 only."
    )
    available_modes = ["bm25"]
default_mode = str(health.get("default_query_mode", "bm25")) if health else "bm25"
if default_mode not in available_modes:
    default_mode = "bm25" if "bm25" in available_modes else available_modes[0]
mode = st.selectbox(
    "Retrieval Mode", available_modes, index=available_modes.index(default_mode)
)
top_k = st.slider("Top-K Passages", min_value=1, max_value=10, value=5)

llm_configured = health.get("llm_configured") if health else None
extractive_only = st.checkbox(
    "Extractive only (cite the top passage, no LLM)",
    value=llm_configured is not True,
    disabled=llm_configured is False,
    help=(
        "No LLM endpoint is configured, so answers are extractive."
        if llm_configured is False
        else "Uncheck to send the passages to the configured LLM endpoint."
    ),
)
question = st.text_input("Ask a question about the indexed papers:")

if st.button("Search & Answer") and question.strip():
    cleaned = question.strip()
    if not 3 <= len(cleaned) <= 1000:
        st.warning("Question must be between 3 and 1000 characters.")
        st.stop()
    payload = json.dumps(
        {
            "question": cleaned,
            "mode": mode,
            "top_k": top_k,
            "extractive_only": extractive_only,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url=f"{API_URL}/query",
        data=payload,
        headers=_api_headers(),
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=_api_timeout(mode)) as resp:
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
