import unittest

from src.ingest import build_demo_papers, extract_passages_from_paper
from src.retriever import BM25Retriever, RetrievalResult, reciprocal_rank_fusion


class TestRetriever(unittest.TestCase):
    def setUp(self) -> None:
        self.passages = extract_passages_from_paper(build_demo_papers()[0])

    def test_bm25_retrieves_relevant_passage_first(self) -> None:
        retriever = BM25Retriever(self.passages)
        hits = retriever.search("What fusion constant k is used in Reciprocal Rank Fusion?", top_k=2)
        self.assertEqual(len(hits), 2)
        self.assertIn("k=60", hits[0].passage.text)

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


if __name__ == "__main__":
    unittest.main()
