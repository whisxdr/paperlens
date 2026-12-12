"""Explicit BM25, Dense FAISS, Reciprocal Rank Fusion (RRF), and Cross-Encoder retrieval.

BM25 Okapi scoring is implemented directly in Python (no rank_bm25 dependency);
dense and rerank stages use sentence-transformers + FAISS.
"""

from __future__ import annotations

import math
import re
import threading
from collections import Counter
from dataclasses import dataclass
from typing import Any, Literal, Sequence

from src.ingest import Passage

RetrievalMode = Literal["bm25", "dense", "hybrid_rrf", "hybrid_rerank"]

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer for BM25."""
    return _TOKEN_PATTERN.findall(text.lower())


@dataclass(frozen=True)
class RetrievalResult:
    """A retrieved passage with its ranking score and retrieval stage."""

    passage: Passage
    score: float
    stage: str


class BM25Retriever:
    """Transparent BM25 Okapi retriever implemented in pure Python."""

    def __init__(self, passages: Sequence[Passage], k1: float = 1.5, b: float = 0.75) -> None:
        if not passages:
            raise ValueError("BM25Retriever requires at least one passage.")
        self.passages = list(passages)
        self.k1 = k1
        self.b = b
        # Token lists are only needed to build the index; keeping them on the
        # instance would duplicate every passage's tokens for the whole run.
        tokenized_docs = [tokenize(p.text) for p in self.passages]
        self._doc_freqs: Counter[str] = Counter()
        self._doc_lens = [len(doc) for doc in tokenized_docs]
        self._avgdl = sum(self._doc_lens) / len(self._doc_lens)
        self._term_counts = [Counter(doc) for doc in tokenized_docs]

        for counts in self._term_counts:
            for term in counts:
                self._doc_freqs[term] += 1

    def _idf(self, term: str) -> float:
        n_docs = len(self.passages)
        df = self._doc_freqs.get(term, 0)
        return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        """Return top_k passages ranked by BM25 score."""
        if top_k <= 0:
            return []
        q_tokens = tokenize(query)
        scores: list[float] = []
        for idx, counts in enumerate(self._term_counts):
            doc_len = self._doc_lens[idx]
            score = 0.0
            for term in q_tokens:
                tf = counts.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf(term)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / (self._avgdl or 1.0)))
                score += idf * (tf * (self.k1 + 1.0)) / denom
            scores.append(score)

        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        # A zero score means the passage shares no query term with the query.
        # Keeping that tail would make "no match" indistinguishable from a
        # match and defeat downstream abstention.
        ranked_indices = [i for i in ranked_indices if scores[i] > 0.0][:top_k]
        return [
            RetrievalResult(passage=self.passages[i], score=float(scores[i]), stage="bm25")
            for i in ranked_indices
        ]


class DenseRetriever:
    """Dense bi-encoder retriever backed by SentenceTransformers and FAISS."""

    # Shared across instances so eval loops over many papers (and API restarts)
    # don't reload the same weights from disk every time.
    _model_cache: dict[str, Any] = {}
    _model_cache_lock = threading.Lock()

    def __init__(
        self,
        passages: Sequence[Passage],
        model_name: str = "BAAI/bge-small-en-v1.5",
    ) -> None:
        if not passages:
            raise ValueError("DenseRetriever requires at least one passage.")
        try:
            import faiss
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "DenseRetriever requires 'sentence-transformers' and 'faiss-cpu'."
            ) from exc

        self.passages = list(passages)
        cached = DenseRetriever._model_cache.get(model_name)
        if cached is None:
            with DenseRetriever._model_cache_lock:
                cached = DenseRetriever._model_cache.get(model_name)
                if cached is None:
                    cached = SentenceTransformer(model_name)
                    DenseRetriever._model_cache[model_name] = cached
        self._model = cached
        embeddings = self._model.encode(
            [p.text for p in self.passages],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        dim = embeddings.shape[1]
        self._index = faiss.IndexFlatIP(dim)
        self._index.add(embeddings.astype("float32"))

    def search(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        """Return top_k passages ranked by cosine similarity."""
        if top_k <= 0:
            return []
        q_emb = self._model.encode([query], normalize_embeddings=True, show_progress_bar=False)
        k = min(top_k, len(self.passages))
        scores, indices = self._index.search(q_emb.astype("float32"), k)
        results: list[RetrievalResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            results.append(
                RetrievalResult(passage=self.passages[int(idx)], score=float(score), stage="dense")
            )
        return results


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[RetrievalResult]],
    k: int = 60,
    top_k: int = 20,
) -> list[RetrievalResult]:
    """Combine multiple ranked lists using Reciprocal Rank Fusion (RRF).

    Score(d) = sum_{r in lists} 1 / (k + rank_r(d)), where rank_r(d) is 1-indexed.
    """
    if k < 0:
        raise ValueError("RRF constant k must be non-negative.")
    fused_scores: dict[str, float] = {}
    passage_map: dict[str, Passage] = {}

    for ranked in ranked_lists:
        for rank_idx, item in enumerate(ranked, start=1):
            pid = item.passage.paragraph_id
            passage_map[pid] = item.passage
            fused_scores[pid] = fused_scores.get(pid, 0.0) + 1.0 / (k + rank_idx)

    sorted_ids = sorted(fused_scores.keys(), key=lambda pid: fused_scores[pid], reverse=True)[:top_k]
    return [
        RetrievalResult(passage=passage_map[pid], score=fused_scores[pid], stage="hybrid_rrf")
        for pid in sorted_ids
    ]


class CrossEncoderReranker:
    """Cross-encoder reranker for final top-K precision."""

    # See DenseRetriever: shared weights avoid repeated disk loads.
    _model_cache: dict[str, Any] = {}
    _model_cache_lock = threading.Lock()

    def __init__(self, model_name: str = "BAAI/bge-reranker-base") -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError("CrossEncoderReranker requires 'sentence-transformers'.") from exc
        cached = CrossEncoderReranker._model_cache.get(model_name)
        if cached is None:
            with CrossEncoderReranker._model_cache_lock:
                cached = CrossEncoderReranker._model_cache.get(model_name)
                if cached is None:
                    cached = CrossEncoder(model_name)
                    CrossEncoderReranker._model_cache[model_name] = cached
        self._model = cached

    def rerank(
        self, query: str, candidates: Sequence[RetrievalResult], top_k: int = 5
    ) -> list[RetrievalResult]:
        """Rerank candidate passages using joint query-passage cross-attention."""
        if not candidates or top_k <= 0:
            return []
        pairs = [(query, item.passage.text) for item in candidates]
        scores = self._model.predict(pairs)
        scored = [
            RetrievalResult(passage=item.passage, score=float(score), stage="hybrid_rerank")
            for item, score in zip(candidates, scores)
        ]
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]


class HybridRAGRetriever:
    """Unified retriever supporting bm25, dense, hybrid_rrf, and hybrid_rerank modes."""

    def __init__(
        self,
        passages: Sequence[Passage],
        embedding_model: str = "BAAI/bge-small-en-v1.5",
        reranker_model: str = "BAAI/bge-reranker-base",
        enable_dense: bool = True,
        enable_reranker: bool = True,
    ) -> None:
        if enable_reranker and not enable_dense:
            raise ValueError("enable_reranker requires enable_dense: hybrid_rerank needs dense retrieval.")
        self.bm25 = BM25Retriever(passages)
        self.dense = DenseRetriever(passages, model_name=embedding_model) if enable_dense else None
        self.reranker = CrossEncoderReranker(model_name=reranker_model) if enable_reranker else None

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = 5,
        candidate_k: int = 20,
    ) -> list[RetrievalResult]:
        """Retrieve top_k passages under the selected retrieval mode."""
        if mode == "bm25":
            return self.bm25.search(query, top_k=top_k)

        if self.dense is None:
            raise RuntimeError(f"Mode '{mode}' requires dense retrieval to be enabled.")

        if mode == "dense":
            return self.dense.search(query, top_k=top_k)

        # A caller asking for more final results than fused candidates would
        # otherwise get silently truncated to candidate_k.
        candidate_k = max(candidate_k, top_k)
        bm25_hits = self.bm25.search(query, top_k=candidate_k)
        dense_hits = self.dense.search(query, top_k=candidate_k)
        # RRF scores are always positive, so a fused score cannot signal "no
        # evidence". Abstain based on the underlying stage scores instead:
        # BM25 hits mean lexical evidence; dense cosine must be positive.
        if not bm25_hits and (not dense_hits or max(h.score for h in dense_hits) <= 0.0):
            return []
        fused = reciprocal_rank_fusion([bm25_hits, dense_hits], k=60, top_k=candidate_k)

        if mode == "hybrid_rrf":
            return fused[:top_k]

        if mode == "hybrid_rerank":
            if self.reranker is None:
                raise RuntimeError("Mode 'hybrid_rerank' requires reranker to be enabled.")
            return self.reranker.rerank(query, fused, top_k=top_k)

        raise ValueError(f"Unsupported retrieval mode: {mode}")
