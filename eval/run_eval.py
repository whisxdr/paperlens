"""Automated benchmark harness computing Recall@K, MRR, and mean query latency."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from typing import Sequence

from src.ingest import (
    Passage,
    QASample,
    build_demo_papers,
    extract_passages_from_paper,
    extract_qa_samples_from_paper,
    load_qasper_subset,
)
from src.retriever import HybridRAGRetriever, RetrievalMode


@dataclass(frozen=True)
class EvalMetrics:
    mode: str
    num_queries: int
    recall_at_k: float
    mrr: float
    mean_latency_ms: float


def compute_query_metrics(
    retrieved_texts: Sequence[str], evidences: Sequence[str]
) -> tuple[int, float]:
    """Return (hit_at_k, reciprocal_rank) for a single query."""
    for rank, chunk in enumerate(retrieved_texts, start=1):
        if any(ev in chunk or chunk in ev for ev in evidences):
            return 1, 1.0 / rank
    return 0, 0.0


def evaluate_mode(
    papers_data: Sequence[tuple[list[Passage], list[QASample]]],
    mode: RetrievalMode,
    top_k: int = 5,
    enable_dense: bool = True,
    enable_reranker: bool = True,
) -> EvalMetrics:
    """Run per-paper retrieval evaluation for a given retrieval mode."""
    total_queries = 0
    total_hits = 0
    total_rr = 0.0
    total_ms = 0.0

    for passages, samples in papers_data:
        if not passages or not samples:
            continue
        retriever = HybridRAGRetriever(
            passages,
            enable_dense=enable_dense,
            enable_reranker=enable_reranker,
        )
        for sample in samples:
            start = time.perf_counter()
            results = retriever.retrieve(sample.question, mode=mode, top_k=top_k)
            total_ms += (time.perf_counter() - start) * 1000.0

            hit, rr = compute_query_metrics([r.passage.text for r in results], sample.evidences)
            total_hits += hit
            total_rr += rr
            total_queries += 1

    return EvalMetrics(
        mode=mode,
        num_queries=total_queries,
        recall_at_k=(total_hits / total_queries) if total_queries else 0.0,
        mrr=(total_rr / total_queries) if total_queries else 0.0,
        mean_latency_ms=(total_ms / total_queries) if total_queries else 0.0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="PaperLens Retrieval Evaluation Harness")
    parser.add_argument("--num-papers", type=int, default=50)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["bm25"],
        choices=["bm25", "dense", "hybrid_rrf", "hybrid_rerank"],
    )
    parser.add_argument(
        "--demo-local",
        action="store_true",
        help="Run offline smoke evaluation using the built-in deterministic fixture.",
    )
    args = parser.parse_args()

    if args.demo_local:
        raw_papers = build_demo_papers()
    else:
        raw_papers, _, _ = load_qasper_subset(split="validation", max_papers=args.num_papers)

    papers_data = [
        (extract_passages_from_paper(p), extract_qa_samples_from_paper(p)) for p in raw_papers
    ]

    needs_dense = any(m != "bm25" for m in args.modes)
    needs_rerank = "hybrid_rerank" in args.modes

    print("| Mode | Queries | Recall@{} | MRR | Mean Latency (ms) |".format(args.top_k))
    print("| :--- | :---: | :---: | :---: | :---: |")
    for mode in args.modes:
        m = evaluate_mode(
            papers_data,
            mode=mode,
            top_k=args.top_k,
            enable_dense=needs_dense,
            enable_reranker=needs_rerank,
        )
        print(
            f"| `{m.mode}` | {m.num_queries} | {m.recall_at_k:.4f} | {m.mrr:.4f} | {m.mean_latency_ms:.2f} |"
        )


if __name__ == "__main__":
    main()
