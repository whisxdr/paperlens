"""Automated benchmark harness computing Recall@K, MRR, and mean query latency."""

from __future__ import annotations

import argparse
import json
import re
import string
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Sequence

from src.generator import GroundedGenerator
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
    """Aggregate retrieval metrics for one mode.

    ``recall_at_k`` is kept for compatibility but is Hit@k: the fraction of
    queries with at least one gold evidence paragraph in the top-k results.
    ``evidence_recall_at_k`` is the mean fraction of gold paragraphs retrieved.
    """

    mode: str
    num_queries: int
    recall_at_k: float
    mrr: float
    mean_latency_ms: float
    evidence_recall_at_k: float = 0.0


@dataclass(frozen=True)
class AnswerMetrics:
    """Aggregate answer-quality metrics for one mode.

    ``token_f1`` is the mean SQuAD-style token F1 over questions with
    free-form references; ``yes_no_accuracy`` is computed only over questions
    with a yes/no reference. ``abstention_rate`` is the share of answers where
    the generator abstained.
    """

    mode: str
    num_questions: int
    token_f1: float
    yes_no_accuracy: float
    yes_no_questions: int
    abstention_rate: float


_MIN_PARTIAL_MATCH_CHARS = 40
# QASPER prefixes figure/table evidence with this metadata marker; the caption
# itself is what gets indexed, so matching strips the prefix.
_FLOAT_EVIDENCE_PREFIX = "float selected: "


def _normalized_evidence(evidences: Sequence[str]) -> list[str]:
    """Drop empty/whitespace-only gold evidence strings."""
    return [ev.strip() for ev in evidences if ev and ev.strip()]


def _normalize_text(text: str) -> str:
    """Casefold and collapse whitespace so matching ignores formatting noise."""
    return " ".join(text.casefold().split())


def _evidence_matches(chunk: str, evidence: str) -> bool:
    """Whether a retrieved chunk matches one gold evidence string.

    A gold paragraph contained in the chunk is a match. The reverse direction
    (a truncated chunk inside the gold paragraph) only counts for chunks long
    enough to be real content: heading-only chunks such as "Introduction" are
    a prefix of nearly every paragraph and would otherwise score as hits.
    """
    chunk_n = _normalize_text(chunk)
    ev_n = _normalize_text(evidence)
    if ev_n.startswith(_FLOAT_EVIDENCE_PREFIX):
        ev_n = ev_n[len(_FLOAT_EVIDENCE_PREFIX) :]
    if not chunk_n or not ev_n:
        return False
    if ev_n in chunk_n:
        return True
    return len(chunk_n) >= _MIN_PARTIAL_MATCH_CHARS and chunk_n in ev_n


def compute_query_metrics(
    retrieved_texts: Sequence[str], evidences: Sequence[str]
) -> tuple[int, float]:
    """Return (hit_at_k, reciprocal_rank) for a single query.

    Empty or whitespace-only evidence never matches.
    """
    gold = _normalized_evidence(evidences)
    if not gold:
        return 0, 0.0
    for rank, chunk in enumerate(retrieved_texts, start=1):
        if any(_evidence_matches(chunk, ev) for ev in gold):
            return 1, 1.0 / rank
    return 0, 0.0


def compute_evidence_recall(
    retrieved_texts: Sequence[str], evidences: Sequence[str]
) -> float:
    """Return the fraction of gold evidence strings found in the retrieved texts."""
    gold = _normalized_evidence(evidences)
    if not gold:
        return 0.0
    found = sum(
        1 for ev in gold if any(_evidence_matches(chunk, ev) for chunk in retrieved_texts)
    )
    return found / len(gold)


def compute_sample_evidence_recall(
    retrieved_texts: Sequence[str], sample: QASample
) -> float:
    """Evidence recall against the best-matching answer annotation.

    QASPER carries several answer annotations per question, each with its own
    evidence set. Scoring against their union penalizes a system that fully
    retrieved one valid annotation's evidence but not another's, so each group
    is scored separately and the best group wins.
    """
    groups = [group for group in sample.evidence_groups if group] or [sample.evidences]
    return max(
        (compute_evidence_recall(retrieved_texts, group) for group in groups),
        default=0.0,
    )


_ARTICLES = re.compile(r"\b(a|an|the)\b")
# [paragraph_id] citations always contain the "::" separator.
_CITATION_PATTERN = re.compile(r"\s*\[[^\[\]]*::[^\[\]]*\]")


def _normalize_answer(text: str) -> str:
    """SQuAD-style answer normalization: casefold, drop punctuation/articles."""
    lowered = text.casefold()
    without_punct = "".join(ch for ch in lowered if ch not in string.punctuation)
    return " ".join(_ARTICLES.sub(" ", without_punct).split())


def token_f1(prediction: str, reference: str) -> float:
    """Token-level F1 between one prediction and one reference (SQuAD definition)."""
    pred_tokens = _normalize_answer(prediction).split()
    ref_tokens = _normalize_answer(reference).split()
    if not pred_tokens or not ref_tokens:
        return float(pred_tokens == ref_tokens)
    num_same = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def best_token_f1(prediction: str, references: Sequence[str]) -> float:
    """Best F1 across a question's reference answers (0.0 when there are none)."""
    return max((token_f1(prediction, ref) for ref in references), default=0.0)


def normalize_yes_no(text: str) -> str | None:
    """Return 'yes'/'no' when the text leads with one, else None."""
    tokens = re.findall(r"[a-z]+", text.casefold())
    return tokens[0] if tokens and tokens[0] in {"yes", "no"} else None


def strip_citations(answer: str) -> str:
    """Remove [paragraph_id] citations so answer metrics score content only."""
    return _CITATION_PATTERN.sub("", answer).strip()


def evaluate_modes(
    papers_data: Sequence[tuple[list[Passage], list[QASample]]],
    modes: Sequence[RetrievalMode],
    top_k: int = 5,
    failure_sink: Callable[[dict[str, Any]], None] | None = None,
) -> list[EvalMetrics]:
    """Run per-paper retrieval evaluation for several modes on shared retrievers.

    Each paper's index is built once (dense/reranker stages only when a
    requested mode needs them) and reused for every mode, avoiding the
    repeated passage encoding that per-mode evaluation would incur.
    Latency is query-only; index build time and the first (lazy model
    loading) call per mode are excluded.

    When ``failure_sink`` is provided it is called once per missed query
    (no hit in top_k) with a dict describing the miss, for error analysis.
    """
    # Duplicate entries would run the same mode twice and double its query count.
    modes = list(dict.fromkeys(modes))
    needs_dense = any(m != "bm25" for m in modes)
    needs_rerank = "hybrid_rerank" in modes

    totals: dict[str, dict[str, float]] = {
        mode: {"queries": 0.0, "hits": 0.0, "rr": 0.0, "ms": 0.0, "ev_recall": 0.0}
        for mode in modes
    }

    warmed: set[str] = set()
    for passages, samples in papers_data:
        if not passages or not samples:
            continue
        retriever = HybridRAGRetriever(
            passages,
            enable_dense=needs_dense,
            enable_reranker=needs_rerank,
        )
        for sample in samples:
            for mode in modes:
                if mode not in warmed:
                    # The first call per mode pays lazy model loading; keep it
                    # out of the latency means so mode order cannot bias them.
                    retriever.retrieve(sample.question, mode=mode, top_k=top_k)
                    warmed.add(mode)
                start = time.perf_counter()
                results = retriever.retrieve(sample.question, mode=mode, top_k=top_k)
                total_ms = (time.perf_counter() - start) * 1000.0

                hit, rr = compute_query_metrics(
                    [r.passage.text for r in results], sample.evidences
                )
                ev_recall = compute_sample_evidence_recall(
                    [r.passage.text for r in results], sample
                )
                if hit == 0 and failure_sink is not None:
                    failure_sink(
                        {
                            "mode": mode,
                            "paper_id": sample.paper_id,
                            "question": sample.question,
                            "retrieved_paragraph_ids": [
                                r.passage.paragraph_id for r in results
                            ],
                            "retrieved_texts": [r.passage.text for r in results],
                            "evidences": list(sample.evidences),
                            "evidence_groups": [
                                list(group) for group in sample.evidence_groups
                            ],
                        }
                    )
                bucket = totals[mode]
                bucket["hits"] += hit
                bucket["rr"] += rr
                bucket["ms"] += total_ms
                bucket["ev_recall"] += ev_recall
                bucket["queries"] += 1

    metrics: list[EvalMetrics] = []
    for mode in modes:
        bucket = totals[mode]
        n_queries = int(bucket["queries"])
        metrics.append(
            EvalMetrics(
                mode=mode,
                num_queries=n_queries,
                recall_at_k=(bucket["hits"] / n_queries) if n_queries else 0.0,
                mrr=(bucket["rr"] / n_queries) if n_queries else 0.0,
                mean_latency_ms=(bucket["ms"] / n_queries) if n_queries else 0.0,
                evidence_recall_at_k=(bucket["ev_recall"] / n_queries) if n_queries else 0.0,
            )
        )
    return metrics


def evaluate_mode(
    papers_data: Sequence[tuple[list[Passage], list[QASample]]],
    mode: RetrievalMode,
    top_k: int = 5,
) -> EvalMetrics:
    """Run per-paper retrieval evaluation for a single mode.

    Kept for backward compatibility; delegates to :func:`evaluate_modes`.
    """
    return evaluate_modes(papers_data, [mode], top_k=top_k)[0]


def evaluate_answers(
    papers_data: Sequence[tuple[list[Passage], list[QASample]]],
    mode: RetrievalMode = "bm25",
    top_k: int = 5,
    generator: GroundedGenerator | None = None,
) -> AnswerMetrics:
    """Score generated answers against QASPER references.

    Offline by default: with no LLM endpoint configured the generator's
    extractive fallback is measured, so no network or models are required.
    A generator with ``base_url`` set is called normally instead.
    """
    generator = generator or GroundedGenerator()
    use_extractive = not generator.base_url
    f1_scores: list[float] = []
    yes_no_correct = 0
    yes_no_total = 0
    abstentions = 0
    num_questions = 0

    for passages, samples in papers_data:
        if not passages or not samples:
            continue
        retriever = HybridRAGRetriever(
            passages,
            enable_dense=mode != "bm25",
            enable_reranker=mode == "hybrid_rerank",
        )
        for sample in samples:
            results = retriever.retrieve(sample.question, mode=mode, top_k=top_k)
            response = generator.generate(
                sample.question, results, use_extractive_fallback=use_extractive
            )
            prediction = strip_citations(response.answer)
            num_questions += 1
            if response.validation.abstained:
                abstentions += 1
            if sample.free_form_answers:
                f1_scores.append(best_token_f1(prediction, sample.free_form_answers))
            gold_yes_no = {normalize_yes_no(v) for v in sample.yes_no_answers} - {None}
            if gold_yes_no:
                yes_no_total += 1
                if normalize_yes_no(prediction) in gold_yes_no:
                    yes_no_correct += 1

    return AnswerMetrics(
        mode=mode,
        num_questions=num_questions,
        token_f1=(sum(f1_scores) / len(f1_scores)) if f1_scores else 0.0,
        yes_no_accuracy=(yes_no_correct / yes_no_total) if yes_no_total else 0.0,
        yes_no_questions=yes_no_total,
        abstention_rate=(abstentions / num_questions) if num_questions else 0.0,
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
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Torch CPU thread count (heavily affects dense/rerank latency).",
    )
    parser.add_argument(
        "--dump-failures",
        default=None,
        metavar="PATH",
        help="Write one JSON line per missed query to PATH for error analysis.",
    )
    parser.add_argument(
        "--answer-metrics",
        action="store_true",
        help=(
            "Also score answer quality (token F1, yes/no accuracy, abstention) "
            "for the first --modes entry, using the extractive generator offline."
        ),
    )
    args = parser.parse_args()

    # Torch is only imported for the neural stages; BM25-only runs stay fast.
    if args.threads is not None and any(m != "bm25" for m in args.modes):
        import torch

        torch.set_num_threads(args.threads)

    failure_sink: Callable[[dict[str, Any]], None] | None = None
    failures_fh = None

    if args.demo_local:
        raw_papers = build_demo_papers()
    else:
        raw_papers, _, _ = load_qasper_subset(split="validation", max_papers=args.num_papers)

    papers_data = [
        (extract_passages_from_paper(p), extract_qa_samples_from_paper(p)) for p in raw_papers
    ]

    if args.dump_failures is not None:
        # Create/truncate eagerly so the path exists even with zero misses.
        failures_fh = open(args.dump_failures, "w", encoding="utf-8")
        fh = failures_fh

        def _sink(record: dict[str, Any]) -> None:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

        failure_sink = _sink

    try:
        metrics = evaluate_modes(
            papers_data, args.modes, top_k=args.top_k, failure_sink=failure_sink
        )
    finally:
        if failures_fh is not None:
            failures_fh.close()

    print(
        "| Mode | Queries | Hit@{} | Evidence Recall@{} | MRR | Mean Latency (ms) |".format(
            args.top_k, args.top_k
        )
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for m in metrics:
        print(
            f"| `{m.mode}` | {m.num_queries} | {m.recall_at_k:.4f} "
            f"| {m.evidence_recall_at_k:.4f} | {m.mrr:.4f} | {m.mean_latency_ms:.2f} |"
        )

    if args.answer_metrics:
        answer_metrics = evaluate_answers(papers_data, mode=args.modes[0], top_k=args.top_k)
        print()
        print(
            "| Mode | Questions | Token F1 | Yes/No Accuracy | Yes/No Questions | Abstention Rate |"
        )
        print("| :--- | :---: | :---: | :---: | :---: | :---: |")
        print(
            f"| `{answer_metrics.mode}` | {answer_metrics.num_questions} "
            f"| {answer_metrics.token_f1:.4f} | {answer_metrics.yes_no_accuracy:.4f} "
            f"| {answer_metrics.yes_no_questions} | {answer_metrics.abstention_rate:.4f} |"
        )


if __name__ == "__main__":
    main()
