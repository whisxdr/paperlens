import unittest

from src.generator import ABSTENTION_TEXT, GroundedGenerator, validate_citations
from src.ingest import build_demo_papers, extract_passages_from_paper
from src.retriever import RetrievalResult


class TestGenerator(unittest.TestCase):
    def setUp(self) -> None:
        self.passages = extract_passages_from_paper(build_demo_papers()[0])

    def test_validate_citations_accepts_valid_and_flags_hallucinations(self) -> None:
        allowed = [self.passages[0].paragraph_id]
        ok = validate_citations(f"Hybrid retrieval helps [{allowed[0]}].", allowed)
        self.assertTrue(ok.is_valid)
        self.assertEqual(ok.invalid_ids, ())

        bad = validate_citations("Made up claim [fake::id].", allowed)
        self.assertFalse(bad.is_valid)
        self.assertEqual(bad.invalid_ids, ("fake::id",))

    def test_validate_abstention(self) -> None:
        res = validate_citations(ABSTENTION_TEXT, [self.passages[0].paragraph_id])
        self.assertTrue(res.is_valid)
        self.assertTrue(res.abstained)

    def test_empty_results_abstains(self) -> None:
        gen = GroundedGenerator()
        resp = gen.generate("What is k?", [], use_extractive_fallback=False)
        self.assertEqual(resp.answer, ABSTENTION_TEXT)
        self.assertTrue(resp.validation.abstained)
        self.assertTrue(resp.validation.is_valid)

    def test_extractive_fallback_produces_valid_citation(self) -> None:
        gen = GroundedGenerator()
        results = [RetrievalResult(self.passages[1], 5.0, "bm25")]
        resp = gen.generate("What is k?", results, use_extractive_fallback=True)
        self.assertTrue(resp.validation.is_valid)
        self.assertIn(self.passages[1].paragraph_id, resp.answer)


if __name__ == "__main__":
    unittest.main()
