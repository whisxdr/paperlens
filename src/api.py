"""FastAPI service exposing PaperLens retrieval and grounded QA.

By default the service indexes the built-in demo fixture. Set
PAPERLENS_PAPERS_PATH to a JSON Lines file of QASPER-like paper records to
index your own corpus.

The retriever defaults to BM25-only so the service starts instantly without
model downloads. Set PAPERLENS_ENABLE_DENSE=true (and optionally
PAPERLENS_ENABLE_RERANKER=true) to also load the embedding / cross-encoder
models; EMBEDDING_MODEL and RERANKER_MODEL override the model names.
"""

from __future__ import annotations

import hmac
import logging
import os
import threading
import time
from typing import Literal

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field, field_validator

from src.generator import GroundedGenerator
from src.ingest import (
    Passage,
    build_demo_papers,
    extract_passages_from_paper,
    load_chunking_tokenizer,
    load_papers_jsonl,
)
from src.retriever import HybridRAGRetriever, RetrievalMode

load_dotenv()

logger = logging.getLogger(__name__)

app = FastAPI(title="PaperLens Hybrid RAG API", version="1.0.0")


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    mode: RetrievalMode = "bm25"
    top_k: int = Field(default=5, ge=1, le=20)
    extractive_only: bool = True

    @field_validator("question")
    @classmethod
    def _require_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 3:
            raise ValueError("question must be at least 3 characters after trimming whitespace")
        return cleaned


class PassageDTO(BaseModel):
    paragraph_id: str
    section_name: str
    score: float
    text: str


class QueryResponse(BaseModel):
    answer: str
    abstained: bool
    citations_valid: bool = Field(
        description=(
            "Whether every cited [paragraph_id] belongs to a retrieved passage. "
            "This checks citation references, not factual entailment."
        )
    )
    invalid_citations: list[str]
    latency_ms: float
    passages: list[PassageDTO]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    default_query_mode: str
    available_modes: list[str]
    dense_enabled: bool
    reranker_enabled: bool
    llm_configured: bool


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Enforce PAPERLENS_API_KEY on /query when the variable is configured.

    The service stays unauthenticated when no key is set (demo default), but a
    key makes an internet-facing deployment safe(r) against casual abuse.
    /health remains public so health checks and the UI can discover modes.
    """
    expected = os.getenv("PAPERLENS_API_KEY", "").strip()
    if expected and not hmac.compare_digest(x_api_key or "", expected):
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid API key.",
            headers={"WWW-Authenticate": "ApiKey"},
        )


def _init_default_retriever() -> HybridRAGRetriever:
    # Load the corpus before the model try/except below: a bad corpus path is a
    # configuration error and must fail loudly, not degrade to an empty index.
    papers_path = os.getenv("PAPERLENS_PAPERS_PATH", "").strip()
    raw_papers = load_papers_jsonl(papers_path) if papers_path else build_demo_papers()

    passages: list[Passage] = []
    # Best-effort: chunk by the embedding tokenizer when it is cached locally.
    tokenizer = load_chunking_tokenizer()
    for paper in raw_papers:
        passages.extend(extract_passages_from_paper(paper, tokenizer=tokenizer))
    if not passages:
        raise RuntimeError(
            "No passages found in the corpus; check PAPERLENS_PAPERS_PATH."
        )

    enable_dense = _env_flag("PAPERLENS_ENABLE_DENSE")
    # The reranker only makes sense on top of dense+hybrid retrieval.
    enable_reranker = enable_dense and _env_flag("PAPERLENS_ENABLE_RERANKER")
    try:
        return HybridRAGRetriever(
            passages,
            embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
            reranker_model=os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base"),
            enable_dense=enable_dense,
            enable_reranker=enable_reranker,
        )
    except (RuntimeError, OSError) as exc:
        # Missing deps or failed model download: degrade to BM25-only instead
        # of crashing the API. Dense modes then fail with a clear 400.
        logger.warning("Falling back to BM25-only retrieval: %s", exc)
        return HybridRAGRetriever(passages, enable_dense=False, enable_reranker=False)


_RETRIEVER: HybridRAGRetriever | None = None
_RETRIEVER_LOCK = threading.Lock()
_GENERATOR = GroundedGenerator()


def _get_retriever() -> HybridRAGRetriever:
    """Initialize the retriever on first use instead of at import time.

    This keeps module import cheap (tests, ``uvicorn --reload`` workers) while
    still building the index at most once per process.
    """
    global _RETRIEVER
    if _RETRIEVER is None:
        with _RETRIEVER_LOCK:
            if _RETRIEVER is None:
                _RETRIEVER = _init_default_retriever()
    return _RETRIEVER


def _available_modes(retriever: HybridRAGRetriever) -> list[str]:
    modes = ["bm25"]
    if retriever.dense is not None:
        modes.append("dense")
        modes.append("hybrid_rrf")
    if retriever.reranker is not None:
        modes.append("hybrid_rerank")
    return modes


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    retriever = _get_retriever()
    return HealthResponse(
        status="ok",
        default_query_mode="bm25",
        available_modes=_available_modes(retriever),
        dense_enabled=retriever.dense is not None,
        reranker_enabled=retriever.reranker is not None,
        llm_configured=bool(_GENERATOR.base_url),
    )


@app.post(
    "/query",
    response_model=QueryResponse,
    dependencies=[Depends(require_api_key)],
)
def query_papers(req: QueryRequest) -> QueryResponse:
    start = time.perf_counter()
    try:
        results = _get_retriever().retrieve(req.question, mode=req.mode, top_k=req.top_k)
    except RuntimeError as exc:
        # e.g. a dense/rerank mode requested while that stage is disabled.
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        gen = _GENERATOR.generate(
            req.question, results, use_extractive_fallback=req.extractive_only
        )
    except RuntimeError as exc:
        # The upstream LLM failed; that is not the client's error.
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return QueryResponse(
        answer=gen.answer,
        abstained=gen.validation.abstained,
        citations_valid=gen.validation.is_valid,
        invalid_citations=list(gen.validation.invalid_ids),
        latency_ms=round(elapsed_ms, 2),
        passages=[
            PassageDTO(
                paragraph_id=r.passage.paragraph_id,
                section_name=r.passage.section_name,
                score=round(r.score, 4),
                text=r.passage.text,
            )
            for r in results
        ],
    )
