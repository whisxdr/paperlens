"""Offline tests for eval.run_eval.evaluate_modes."""
from __future__ import annotations

import unittest

from eval.run_eval import (
    best_token_f1,
    compute_evidence_recall,
    compute_query_metrics,
    compute_sample_evidence_recall,
    evaluate_answers,
    evaluate_mode,
    evaluate_modes,
    normalize_yes_no,
    strip_citations,
    token_f1,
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
        via_mode = evaluate_mode(data, "bm25", top_k=5)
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


class TestAnswerMetrics(unittest.TestCase):
    def test_token_f1_normalizes_case_articles_and_punctuation(self) -> None:
        self.assertEqual(token_f1("The Cat sat.", "cat sat"), 1.0)

    def test_token_f1_is_zero_without_overlap(self) -> None:
        self.assertEqual(token_f1("sixty", "no"), 0.0)
        self.assertEqual(token_f1("", ""), 1.0)

    def test_token_f1_rewards_partial_overlap(self) -> None:
        score = token_f1("k 60 fusion", "Reciprocal Rank Fusion with k=60")
        self.assertGreater(score, 0.0)
        self.assertLess(score, 1.0)

    def test_best_token_f1_picks_best_reference(self) -> None:
        self.assertEqual(best_token_f1("sixty", ["60", "sixty"]), 1.0)
        self.assertEqual(best_token_f1("sixty", []), 0.0)

    def test_normalize_yes_no_reads_leading_token(self) -> None:
        self.assertEqual(normalize_yes_no("Yes, because..."), "yes")
        self.assertEqual(normalize_yes_no("NO."), "no")
        self.assertIsNone(normalize_yes_no("maybe later"))

    def test_strip_citations_keeps_prose(self) -> None:
        self.assertEqual(
            strip_citations("k=60 [p::s1::p0] and [F1]"), "k=60 and [F1]"
        )

    def test_evaluate_answers_offline_on_demo(self) -> None:
        metrics = evaluate_answers(_demo_papers_data(), mode="bm25", top_k=5)
        self.assertEqual(metrics.mode, "bm25")
        self.assertEqual(metrics.num_questions, 2)
        self.assertEqual(metrics.abstention_rate, 0.0)
        self.assertGreater(metrics.token_f1, 0.0)
        self.assertEqual(metrics.yes_no_questions, 0)

    def test_evaluate_answers_empty_input(self) -> None:
        metrics = evaluate_answers([], mode="bm25")
        self.assertEqual(metrics.num_questions, 0)
        self.assertEqual(metrics.token_f1, 0.0)
        self.assertEqual(metrics.abstention_rate, 0.0)


if __name__ == "__main__":
    unittest.main()
