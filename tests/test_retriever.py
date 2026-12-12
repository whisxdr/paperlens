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

    def __init__(self, passages: list[Passage]) -> None:
        self.passages = passages

    def search(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        return [RetrievalResult(p, 1.0, "dense") for p in self.passages[:top_k]]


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

    def test_reranker_requires_dense(self) -> None:
        with self.assertRaises(ValueError):
            HybridRAGRetriever(self.passages, enable_dense=False, enable_reranker=True)


if __name__ == "__main__":
    unittest.main()
