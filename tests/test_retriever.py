import unittest

from src.ingest import Passage, build_demo_papers, extract_passages_from_paper
from src.retriever import (
    BM25Retriever,
    HybridRAGRetriever,
    RetrievalResult,
    reciprocal_rank_fusion,
)


class _FakeDense:
    """Minimal stand-in for DenseRetriever.search in offline tests."""

    def __init__(self, passages: list[Passage], score: float = 1.0) -> None:
        self.passages = passages
        self.score = score

    def search(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        return [
            RetrievalResult(p, self.score, "dense") for p in self.passages[:top_k]
        ]


class TestRetriever(unittest.TestCase):
    def setUp(self) -> None:
        self.passages = extract_passages_from_paper(build_demo_papers()[0])

    def test_bm25_retrieves_relevant_passage_first(self) -> None:
        retriever = BM25Retriever(self.passages)
        hits = retriever.search("What fusion constant k is used in Reciprocal Rank Fusion?", top_k=2)
        self.assertGreaterEqual(len(hits), 1)
        self.assertIn("k=60", hits[0].passage.text)
        self.assertTrue(all(hit.score > 0.0 for hit in hits))

    def test_bm25_returns_no_hits_when_no_term_matches(self) -> None:
        retriever = BM25Retriever(self.passages)
        self.assertEqual(retriever.search("quantum chromodynamics lattice", top_k=5), [])

    def test_reciprocal_rank_fusion_combines_scores(self) -> None:
        list_a = [
            RetrievalResult(self.passages[0], 10.0, "bm25"),
            RetrievalResult(self.passages[1], 8.0, "bm25"),
        ]
        list_b = [
            RetrievalResult(self.passages[1], 0.9, "dense"),
            RetrievalResult(self.passages[2], 0.7, "dense"),
        ]
        fused = reciprocal_rank_fusion([list_a, list_b], k=60, top_k=3)
        self.assertEqual(fused[0].passage.paragraph_id, self.passages[1].paragraph_id)
        self.assertEqual(len(fused), 3)

    def test_candidate_k_is_clamped_to_top_k(self) -> None:
        retriever = HybridRAGRetriever(self.passages, enable_dense=False, enable_reranker=False)
        extra = [
            Passage(
                paper_id="p",
                paper_title="t",
                section_name="s",
                paragraph_id=f"p::s0::p{i}",
                text=f"passage number {i}",
            )
            for i in range(12)
        ]
        retriever.dense = _FakeDense(extra)
        results = retriever.retrieve("fusion", mode="hybrid_rrf", top_k=10, candidate_k=2)
        self.assertEqual(len(results), 10)

    def test_bm25_does_not_retain_token_lists(self) -> None:
        # Only term counts and lengths are needed after indexing; keeping raw
        # token lists doubles memory for the lifetime of the retriever.
        retriever = BM25Retriever(self.passages)
        self.assertFalse(hasattr(retriever, "_tokenized_docs"))
        self.assertEqual(len(retriever._term_counts), len(self.passages))

    def test_reranker_requires_dense(self) -> None:
        with self.assertRaises(ValueError):
            HybridRAGRetriever(self.passages, enable_dense=False, enable_reranker=True)

    def _hybrid_retriever(self, dense_score: float) -> HybridRAGRetriever:
        retriever = HybridRAGRetriever(
            self.passages, enable_dense=False, enable_reranker=False
        )
        retriever.dense = _FakeDense(self.passages, score=dense_score)
        return retriever

    def test_hybrid_rrf_abstains_when_neither_stage_has_evidence(self) -> None:
        # RRF scores are always positive, so the fused score cannot signal
        # "no evidence"; the underlying stages must.
        results = self._hybrid_retriever(dense_score=-0.5).retrieve(
            "quantum chromodynamics lattice", mode="hybrid_rrf", top_k=5
        )
        self.assertEqual(results, [])

    def test_hybrid_rrf_keeps_dense_evidence_with_positive_score(self) -> None:
        results = self._hybrid_retriever(dense_score=0.5).retrieve(
            "quantum chromodynamics lattice", mode="hybrid_rrf", top_k=5
        )
        self.assertGreater(len(results), 0)

    def test_hybrid_rrf_keeps_bm25_hits_even_with_negative_dense_score(self) -> None:
        results = self._hybrid_retriever(dense_score=-0.5).retrieve(
            "fusion constant", mode="hybrid_rrf", top_k=5
        )
        self.assertGreater(len(results), 0)


if __name__ == "__main__":
    unittest.main()
