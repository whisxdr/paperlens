"""Offline tests for eval.run_eval.evaluate_modes."""
from __future__ import annotations

import unittest

from eval.run_eval import (
    compute_evidence_recall,
    compute_query_metrics,
    compute_sample_evidence_recall,
    evaluate_mode,
    evaluate_modes,
)
from src.ingest import (
    QASample,
    build_demo_papers,
    extract_passages_from_paper,
    extract_qa_samples_from_paper,
)


def _demo_papers_data():
    return [
        (extract_passages_from_paper(p), extract_qa_samples_from_paper(p))
        for p in build_demo_papers()
    ]


class TestEvaluateModes(unittest.TestCase):
    def test_bm25_matches_evaluate_mode(self) -> None:
        data = _demo_papers_data()
        via_modes = evaluate_modes(data, ["bm25"], top_k=5)
        via_mode = evaluate_mode(
            data, "bm25", top_k=5, enable_dense=False, enable_reranker=False
        )
        self.assertEqual(len(via_modes), 1)
        self.assertEqual(via_modes[0].mode, "bm25")
        self.assertEqual(via_modes[0].num_queries, 2)
        self.assertEqual(via_modes[0].num_queries, via_mode.num_queries)
        self.assertAlmostEqual(via_modes[0].recall_at_k, via_mode.recall_at_k)
        self.assertAlmostEqual(via_modes[0].mrr, via_mode.mrr)

    def test_demo_bm25_recall_is_perfect(self) -> None:
        (metrics,) = evaluate_modes(_demo_papers_data(), ["bm25"], top_k=5)
        self.assertEqual(metrics.recall_at_k, 1.0)

    def test_duplicate_modes_are_deduplicated(self) -> None:
        metrics = evaluate_modes(_demo_papers_data(), ["bm25", "bm25"], top_k=5)
        self.assertEqual(len(metrics), 1)
        self.assertEqual(metrics[0].mode, "bm25")
        self.assertEqual(metrics[0].num_queries, 2)

    def test_empty_evidence_never_matches(self) -> None:
        hit, rr = compute_query_metrics(["some passage"], [""])
        self.assertEqual((hit, rr), (0, 0.0))

    def test_heading_only_chunk_is_not_a_hit(self) -> None:
        hit, rr = compute_query_metrics(
            ["Introduction"], ["Introduction We propose a novel transformer."]
        )
        self.assertEqual((hit, rr), (0, 0.0))

    def test_matching_ignores_case_and_whitespace(self) -> None:
        hit, rr = compute_query_metrics(
            ["  We  PROPOSE a Transformer "], ["we propose a transformer"]
        )
        self.assertEqual((hit, rr), (1, 1.0))

    def test_evidence_recall_ignores_heading_only_chunks(self) -> None:
        recall = compute_evidence_recall(
            ["Introduction"], ["Introduction We propose a novel transformer."]
        )
        self.assertEqual(recall, 0.0)

    def test_float_evidence_matches_caption_chunk(self) -> None:
        hit, rr = compute_query_metrics(
            ["Table 1: Data Statistics."],
            ["FLOAT SELECTED: Table 1: Data Statistics."],
        )
        self.assertEqual((hit, rr), (1, 1.0))

    def test_evidence_recall_uses_best_annotation_group(self) -> None:
        sample = QASample(
            paper_id="p",
            question_id="q",
            question="Q?",
            evidences=("A.", "B."),
            evidence_groups=(("A.",), ("B.",)),
        )
        # The union would score 0.5; the best annotation group is fully hit.
        self.assertEqual(compute_sample_evidence_recall(["A."], sample), 1.0)

    def test_evidence_recall_counts_gold_paragraphs(self) -> None:
        (metrics,) = evaluate_modes(_demo_papers_data(), ["bm25"], top_k=5)
        self.assertAlmostEqual(metrics.evidence_recall_at_k, 1.0)

    def test_empty_input_returns_zero_metrics_per_mode(self) -> None:
        results = evaluate_modes([], ["bm25"], top_k=5)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].num_queries, 0)
        self.assertEqual(results[0].recall_at_k, 0.0)
        self.assertEqual(results[0].mrr, 0.0)


if __name__ == "__main__":
    unittest.main()
