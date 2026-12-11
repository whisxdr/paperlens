"""FastAPI service exposing PaperLens retrieval and grounded QA."""

from __future__ import annotations

import time
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.generator import GroundedGenerator
from src.ingest import Passage, build_demo_papers, extract_passages_from_paper
from src.retriever import HybridRAGRetriever, RetrievalMode

app = FastAPI(title="PaperLens Hybrid RAG API", version="1.0.0")


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3)
    mode: RetrievalMode = "bm25"
    top_k: int = Field(default=5, ge=1, le=20)
    extractive_only: bool = True


class PassageDTO(BaseModel):
    paragraph_id: str
    section_name: str
    score: float
    text: str


class QueryResponse(BaseModel):
    answer: str
    abstained: bool
    citations_valid: bool
    invalid_citations: list[str]
    latency_ms: float
    passages: list[PassageDTO]


def _init_default_retriever() -> HybridRAGRetriever:
    passages: list[Passage] = []
    for paper in build_demo_papers():
        passages.extend(extract_passages_from_paper(paper))
    return HybridRAGRetriever(passages, enable_dense=False, enable_reranker=False)


_RETRIEVER = _init_default_retriever()
_GENERATOR = GroundedGenerator()


@app.get("/health")
def health() -> dict[str, Literal["ok"]]:
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query_papers(req: QueryRequest) -> QueryResponse:
    start = time.perf_counter()
    try:
        results = _RETRIEVER.retrieve(req.question, mode=req.mode, top_k=req.top_k)
        gen = _GENERATOR.generate(
            req.question, results, use_extractive_fallback=req.extractive_only
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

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
