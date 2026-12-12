"""Offline tests for eval.run_eval.evaluate_modes."""
from __future__ import annotations

import unittest

from eval.run_eval import (
    best_token_f1,
    compute_chunk_query_metrics,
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
from src.generator import ABSTENTION_TEXT, GenerationResponse, validate_citations
from src.ingest import (
    Passage,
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


_LONG_EVIDENCE = (
    "Retrieval augmented generation combines a retriever with a generator. " * 4
)


def _passage(text: str, paragraph_id: str, source: str = "") -> Passage:
    return Passage(
        paper_id="p",
        paper_title="T",
        section_name="S",
        paragraph_id=paragraph_id,
        text=text,
        source_paragraph_id=source,
    )


def _unanswerable_papers_data():
    paper = {
        "id": "p1",
        "title": "T",
        "full_text": {
            "section_name": ["Intro"],
            "paragraphs": [["Cells divide and grow in culture."]],
        },
        "qas": {
            "question_id": ["q1", "q2"],
            "question": ["Unanswerable question?", "How do cells divide and grow?"],
            "answers": [
                {"answer": [{"unanswerable": True, "evidence": [], "yes_no": True}]},
                {
                    "answer": [
                        {
                            "unanswerable": False,
                            "evidence": ["Cells divide and grow in culture."],
                            "yes_no": False,
                        }
                    ]
                },
            ],
        },
    }
    return [(extract_passages_from_paper(paper), extract_qa_samples_from_paper(paper))]


class _StubGenerator:
    """Offline generator stand-in that records the extraction flag it receives."""

    base_url = "http://stub.invalid"

    def __init__(self, abstain_when=lambda question: False) -> None:
        self._abstain_when = abstain_when
        self.flags: list[bool] = []

    def generate(self, question, results, use_extractive_fallback=False):
        self.flags.append(use_extractive_fallback)
        allowed = [r.passage.paragraph_id for r in results]
        if self._abstain_when(question) or not results:
            answer = ABSTENTION_TEXT
        else:
            top = results[0].passage
            answer = f"{top.text} [{top.paragraph_id}]"
        return GenerationResponse(
            answer=answer, validation=validate_citations(answer, allowed)
        )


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


class TestChunkAwareMatching(unittest.TestCase):
    def test_split_part_is_not_a_full_hit(self) -> None:
        part = _passage(_LONG_EVIDENCE[:60], "p::s0::p0::part0", "p::s0::p0")
        self.assertEqual(compute_query_metrics([part], [_LONG_EVIDENCE]), (0, 0.0))
        self.assertEqual(
            compute_chunk_query_metrics([part.text], [_LONG_EVIDENCE]), (1, 1.0)
        )

    def test_whole_paragraph_chunk_inside_evidence_is_a_hit(self) -> None:
        whole = _passage(_LONG_EVIDENCE[:60], "p::s0::p0", "p::s0::p0")
        self.assertEqual(compute_query_metrics([whole], [_LONG_EVIDENCE]), (1, 1.0))

    def test_full_evidence_inside_split_part_is_a_hit(self) -> None:
        part = _passage(_LONG_EVIDENCE, "p::s0::p0::part0", "p::s0::p0")
        self.assertEqual(compute_query_metrics([part], [_LONG_EVIDENCE]), (1, 1.0))

    def test_evaluate_modes_reports_chunk_metrics_separately(self) -> None:
        part = _passage(_LONG_EVIDENCE[:80], "p::s0::p0::part0", "p::s0::p0")
        sample = QASample(
            paper_id="p",
            question_id="q",
            question="retrieval augmented generation",
            evidences=(_LONG_EVIDENCE,),
        )
        (metrics,) = evaluate_modes([([part], [sample])], ["bm25"], top_k=5)
        self.assertEqual(metrics.num_queries, 1)
        self.assertEqual(metrics.recall_at_k, 0.0)
        self.assertEqual(metrics.evidence_recall_at_k, 0.0)
        self.assertEqual(metrics.chunk_hit_at_k, 1.0)
        self.assertEqual(metrics.chunk_evidence_recall_at_k, 1.0)

    def test_evaluate_modes_skips_unanswerable_queries(self) -> None:
        (metrics,) = evaluate_modes(_unanswerable_papers_data(), ["bm25"], top_k=5)
        self.assertEqual(metrics.num_queries, 1)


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

    def test_answerability_metrics_separate_unanswerable(self) -> None:
        stub = _StubGenerator(
            abstain_when=lambda question: question.startswith("Unanswerable")
        )
        metrics = evaluate_answers(
            _unanswerable_papers_data(),
            mode="bm25",
            generator=stub,
            use_extractive=False,
        )
        self.assertEqual(metrics.num_questions, 2)
        self.assertEqual(metrics.answerable_questions, 1)
        self.assertEqual(metrics.unanswerable_questions, 1)
        self.assertEqual(metrics.unanswerable_abstention_recall, 1.0)
        self.assertEqual(metrics.answerable_abstention_rate, 0.0)
        self.assertEqual(metrics.answerability_accuracy, 1.0)

    def test_generator_base_url_does_not_switch_mode(self) -> None:
        stub = _StubGenerator()
        evaluate_answers(_demo_papers_data(), mode="bm25", generator=stub)
        self.assertTrue(stub.flags)
        self.assertTrue(all(stub.flags))

    def test_explicit_llm_mode_passes_false(self) -> None:
        stub = _StubGenerator()
        evaluate_answers(
            _demo_papers_data(), mode="bm25", generator=stub, use_extractive=False
        )
        self.assertTrue(stub.flags)
        self.assertTrue(all(flag is False for flag in stub.flags))


if __name__ == "__main__":
    unittest.main()
