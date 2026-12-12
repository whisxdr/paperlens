"""HTTP-level tests for the FastAPI service (offline, BM25-only default)."""

import importlib
import os
import unittest
from unittest.mock import patch


def _load_api_module():
    """Reload src.api with dense/reranker explicitly disabled for determinism."""
    with patch.dict(
        os.environ, {"PAPERLENS_ENABLE_DENSE": "", "PAPERLENS_ENABLE_RERANKER": ""}
    ):
        import src.api as api_module

        return importlib.reload(api_module)


class TestAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from fastapi.testclient import TestClient

        cls.api = _load_api_module()
        cls.client = TestClient(cls.api.app)

    def test_health_reports_bm25_only_by_default(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertFalse(body["dense_enabled"])
        self.assertFalse(body["reranker_enabled"])
        self.assertEqual(body["retrieval_mode"], "bm25")

    def test_bm25_query_returns_valid_citation(self) -> None:
        resp = self.client.post(
            "/query",
            json={
                "question": "What fusion constant k is used in Reciprocal Rank Fusion?",
                "mode": "bm25",
                "top_k": 2,
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertTrue(body["citations_valid"])
        self.assertGreater(len(body["passages"]), 0)
        self.assertIn("k=60", body["answer"])
        self.assertIn("[", body["answer"])

    def test_dense_mode_rejected_when_disabled(self) -> None:
        resp = self.client.post(
            "/query",
            json={"question": "What fusion constant k is used?", "mode": "dense"},
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("dense", resp.json()["detail"].lower())

    def test_short_question_rejected(self) -> None:
        resp = self.client.post("/query", json={"question": "ab"})
        self.assertEqual(resp.status_code, 422)

    def test_dense_model_load_failure_degrades_to_bm25(self) -> None:
        from src.retriever import HybridRAGRetriever

        def fake_retriever(passages, **kwargs):
            if kwargs.get("enable_dense"):
                raise OSError("We couldn't connect to 'https://huggingface.co'")
            return HybridRAGRetriever(passages, enable_dense=False, enable_reranker=False)

        with patch.dict(os.environ, {"PAPERLENS_ENABLE_DENSE": "true"}):
            with patch.object(self.api, "HybridRAGRetriever", new=fake_retriever):
                retriever = self.api._init_default_retriever()
        self.assertIsNone(retriever.dense)
        self.assertIsNone(retriever.reranker)


if __name__ == "__main__":
    unittest.main()
