"""HTTP-level tests for the FastAPI service (offline, BM25-only default)."""

import importlib
import os
import unittest
from unittest.mock import patch


def _test_env() -> dict[str, str]:
    """Deterministic API environment: no dense/reranker models, no LLM."""
    return {
        "PAPERLENS_ENABLE_DENSE": "",
        "PAPERLENS_ENABLE_RERANKER": "",
        "LLM_BASE_URL": "",
    }


def _load_api_module():
    """Reload src.api and force lazy retriever init under a deterministic env."""
    with patch.dict(os.environ, _test_env()):
        import src.api as api_module

        api_module = importlib.reload(api_module)
        api_module._get_retriever()
        return api_module


class TestAPILazyInitialization(unittest.TestCase):
    def test_retriever_is_initialized_on_first_use(self) -> None:
        with patch.dict(os.environ, _test_env()):
            import src.api as api_module

            module = importlib.reload(api_module)
            self.assertIsNone(module._RETRIEVER)
            self.assertIsNotNone(module._get_retriever())
            self.assertIs(module._get_retriever(), module._RETRIEVER)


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
        self.assertFalse(body["llm_configured"])
        self.assertEqual(body["default_query_mode"], "bm25")
        self.assertEqual(body["available_modes"], ["bm25"])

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

    def test_overlong_question_rejected(self) -> None:
        resp = self.client.post("/query", json={"question": "a " * 600})
        self.assertEqual(resp.status_code, 422)

    def test_blank_question_rejected(self) -> None:
        resp = self.client.post("/query", json={"question": "   "})
        self.assertEqual(resp.status_code, 422)

    def test_generator_failure_returns_502(self) -> None:
        with patch.object(
            self.api._GENERATOR, "generate", side_effect=RuntimeError("LLM unavailable")
        ):
            resp = self.client.post(
                "/query",
                json={"question": "What fusion constant k is used?", "mode": "bm25"},
            )
        self.assertEqual(resp.status_code, 502)
        self.assertIn("LLM unavailable", resp.json()["detail"])

    def test_query_requires_api_key_when_configured(self) -> None:
        with patch.dict(os.environ, {"PAPERLENS_API_KEY": "secret"}):
            missing = self.client.post(
                "/query", json={"question": "What fusion constant k is used?"}
            )
            wrong = self.client.post(
                "/query",
                json={"question": "What fusion constant k is used?"},
                headers={"X-API-Key": "nope"},
            )
            allowed = self.client.post(
                "/query",
                json={"question": "What fusion constant k is used?"},
                headers={"X-API-Key": "secret"},
            )
            health = self.client.get("/health")
        self.assertEqual(missing.status_code, 401)
        self.assertEqual(wrong.status_code, 401)
        self.assertEqual(allowed.status_code, 200)
        # Health stays public for container health checks and the UI.
        self.assertEqual(health.status_code, 200)

    def test_papers_path_env_loads_custom_corpus(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        from src.ingest import build_demo_papers

        paper = build_demo_papers()[0]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "papers.jsonl"
            path.write_text(json.dumps(paper), encoding="utf-8")
            with patch.dict(
                os.environ,
                {"PAPERLENS_PAPERS_PATH": str(path), "PAPERLENS_ENABLE_DENSE": ""},
            ):
                retriever = self.api._init_default_retriever()
        self.assertEqual(len(retriever.bm25.passages), 4)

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

    def test_empty_corpus_fails_with_clear_error(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.jsonl"
            path.write_text("", encoding="utf-8")
            with patch.dict(
                os.environ,
                {"PAPERLENS_PAPERS_PATH": str(path), "PAPERLENS_ENABLE_DENSE": ""},
            ):
                with self.assertRaisesRegex(RuntimeError, "No passages"):
                    self.api._init_default_retriever()


if __name__ == "__main__":
    unittest.main()
