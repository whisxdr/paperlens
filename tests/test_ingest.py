import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.ingest import (
    _MAX_PASSAGE_CHARS,
    _PASSAGE_OVERLAP_CHARS,
    _split_long_text,
    build_demo_papers,
    build_papers_data,
    extract_passages_from_paper,
    extract_qa_samples_from_paper,
    load_papers_jsonl,
    load_qasper_subset,
)


class _WhitespaceTokenizer:
    """Minimal offset tokenizer: every whitespace-delimited word is one token."""

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        return {
            "offset_mapping": [
                (match.start(), match.end()) for match in re.finditer(r"\S+", text)
            ]
        }


class TestIngest(unittest.TestCase):
    def test_extract_passages_and_samples(self) -> None:
        paper = build_demo_papers()[0]
        passages = extract_passages_from_paper(paper)
        samples = extract_qa_samples_from_paper(paper)

        self.assertEqual(len(passages), 4)
        self.assertEqual(passages[0].section_name, "Abstract")
        self.assertEqual(passages[1].paragraph_id, "demo-001::s1::p0")
        self.assertEqual(len(samples), 2)
        self.assertIn("k=60", samples[0].evidences[0])

    def test_extract_passages_skips_none_paragraphs(self) -> None:
        paper = {
            "id": "p1",
            "title": "T",
            "full_text": {
                "section_name": ["Intro"],
                "paragraphs": [[None, "Real text."]],
            },
        }
        passages = extract_passages_from_paper(paper)
        self.assertEqual(len(passages), 1)
        self.assertEqual(passages[0].text, "Real text.")

    def test_extract_passages_handles_null_metadata_and_sections(self) -> None:
        paper = {
            "id": None,
            "title": None,
            "full_text": {
                "section_name": [None],
                "paragraphs": [None, ["Real text."]],
            },
        }
        passages = extract_passages_from_paper(paper)
        self.assertEqual([p.text for p in passages], ["Real text."])
        self.assertEqual(passages[0].paper_id, "unknown")
        self.assertEqual(passages[0].paper_title, "")
        self.assertEqual(passages[0].section_name, "Section 2")

    def test_extract_passages_tolerates_non_dict_full_text(self) -> None:
        self.assertEqual(
            extract_passages_from_paper({"id": "p1", "full_text": "not a dict"}), []
        )
        self.assertEqual(
            extract_passages_from_paper(
                {"id": "p1", "full_text": {"section_name": "S", "paragraphs": "oops"}}
            ),
            [],
        )

    def test_extract_qa_tolerates_non_dict_qas(self) -> None:
        self.assertEqual(
            extract_qa_samples_from_paper({"id": "p1", "qas": ["not", "a", "dict"]}), []
        )
        self.assertEqual(
            extract_qa_samples_from_paper(
                {"id": "p1", "qas": {"question": "Q?", "answers": {"answer": []}}}
            ),
            [],
        )

    def test_long_paragraph_is_split_into_overlapping_parts(self) -> None:
        words = " ".join(f"word{i}" for i in range(600))
        self.assertGreater(len(words), 2 * _MAX_PASSAGE_CHARS)
        paper = {
            "id": "p1",
            "title": "T",
            "full_text": {"section_name": ["Intro"], "paragraphs": [[words]]},
        }
        passages = extract_passages_from_paper(paper)

        self.assertGreater(len(passages), 1)
        self.assertEqual(
            [p.paragraph_id for p in passages[:2]],
            ["p1::s0::p0::part0", "p1::s0::p0::part1"],
        )
        for passage in passages:
            self.assertLessEqual(len(passage.text), _MAX_PASSAGE_CHARS)
            self.assertEqual(passage.section_name, "Intro")
        # Consecutive parts share an overlap window, so the head of the next
        # part is text already present at the tail of the previous one.
        self.assertIn(passages[1].text[:50], passages[0].text)
        self.assertLess(_PASSAGE_OVERLAP_CHARS, _MAX_PASSAGE_CHARS)
        self.assertTrue(passages[-1].text.endswith(words[-20:]))

    def test_splitting_long_space_free_text_makes_progress(self) -> None:
        parts = _split_long_text("a" * 100 + " " + "b" * 5000)
        self.assertLessEqual(len(parts), 5)
        self.assertGreater(len(parts), 1)
        self.assertTrue(all(len(part) > _PASSAGE_OVERLAP_CHARS for part in parts))

    def test_extract_qa_samples_skips_null_entries(self) -> None:
        paper = {
            "id": "p1",
            "qas": {
                "question_id": ["q1", None],
                "question": [None, "Real question?"],
                "answers": [
                    {"answer": [None]},
                    {"answer": [{"evidence": [None, "Gold passage."]}]},
                ],
            },
        }
        samples = extract_qa_samples_from_paper(paper)
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0].question, "Real question?")
        self.assertEqual(samples[0].question_id, "p1::q1")
        self.assertEqual(samples[0].evidences, ("Gold passage.",))

    def test_extract_figures_and_tables_columnar(self) -> None:
        paper = {
            "id": "p1",
            "title": "T",
            "full_text": {"section_name": [], "paragraphs": []},
            "figures_and_tables": {
                "caption": ["Table 1: Data Statistics.", "Figure 1: Architecture."],
                "file": ["a.png", "b.png"],
            },
        }
        passages = extract_passages_from_paper(paper)
        self.assertEqual(
            [p.paragraph_id for p in passages], ["p1::float0", "p1::float1"]
        )
        self.assertEqual(passages[0].text, "Table 1: Data Statistics.")
        self.assertEqual(passages[0].section_name, "Figure/Table")

    def test_extract_table_body_rows(self) -> None:
        paper = {
            "id": "p2",
            "figures_and_tables": [
                {
                    "caption": "Table 2: Results.",
                    "column_names": ["Model", "F1"],
                    "rows": [["Ours", "0.9"], [None, "0.8"]],
                }
            ],
        }
        passages = extract_passages_from_paper(paper)
        self.assertEqual(len(passages), 2)
        self.assertEqual(passages[1].paragraph_id, "p2::float0::body")
        self.assertIn("Model | F1", passages[1].text)
        self.assertIn("Ours | 0.9", passages[1].text)
        # Empty cells keep their column position instead of shifting left.
        self.assertIn(" | 0.8", passages[1].text)

    def test_extract_table_body_rows_preserve_columns_and_dict_rows(self) -> None:
        paper = {
            "id": "p2",
            "figures_and_tables": [
                {
                    "caption": "Table 3: More results.",
                    "column_names": ["Model", None, "F1"],
                    "rows": [
                        ["Ours", None, "0.9"],
                        {"row": [None, "x", "0.8"], "header": ["A", "B", "C"]},
                        [None, None, None],
                    ],
                }
            ],
        }
        passages = extract_passages_from_paper(paper)
        lines = passages[1].text.splitlines()
        self.assertEqual(lines[0], "Model |  | F1")
        self.assertEqual(lines[1], "Ours |  | 0.9")
        self.assertEqual(lines[2], " | x | 0.8")
        self.assertEqual(len(lines), 3)  # the all-empty row is skipped

    def test_qa_evidence_groups_preserve_annotations(self) -> None:
        paper = {
            "id": "p1",
            "qas": {
                "question_id": ["q1"],
                "question": ["Q?"],
                "answers": [
                    {
                        "answer": [
                            {"evidence": ["A1.", "A2."]},
                            {"evidence": ["B1."]},
                            {"evidence": ["A1."]},
                        ]
                    }
                ],
            },
        }
        (sample,) = extract_qa_samples_from_paper(paper)
        self.assertEqual(sample.evidences, ("A1.", "A2.", "B1."))
        self.assertEqual(
            sample.evidence_groups, (("A1.", "A2."), ("B1.",), ("A1.",))
        )

    def test_extract_qa_keeps_free_form_and_yes_no_answers(self) -> None:
        paper = {
            "id": "p1",
            "qas": {
                "question_id": ["q1"],
                "question": ["How many?"],
                "answers": [
                    {
                        "answer": [
                            {"evidence": ["E."], "free_form_answer": "Sixty.", "yes_no": True},
                            {
                                "evidence": ["E."],
                                "extractive_spans": ["about", "sixty"],
                                "yes_no": None,
                            },
                            {"evidence": ["E."], "free_form_answer": "", "yes_no": "no"},
                            {"evidence": ["E."], "free_form_answer": "Sixty.", "yes_no": True},
                        ]
                    }
                ],
            },
        }
        (sample,) = extract_qa_samples_from_paper(paper)
        self.assertEqual(sample.free_form_answers, ("Sixty.", "about sixty"))
        self.assertEqual(sample.yes_no_answers, ("yes", "no"))

    def test_extract_qa_keeps_unanswerable_sample(self) -> None:
        paper = {
            "id": "p1",
            "qas": {
                "question_id": ["q1"],
                "question": ["Is the moon made of cheese?"],
                "answers": [
                    {
                        "answer": [
                            {
                                "unanswerable": True,
                                "evidence": [],
                                "yes_no": True,
                                "free_form_answer": "Yes.",
                            }
                        ]
                    }
                ],
            },
        }
        (sample,) = extract_qa_samples_from_paper(paper)
        self.assertTrue(sample.unanswerable)
        self.assertEqual(sample.evidences, ())
        # References from unanswerable annotations must not leak into scoring.
        self.assertEqual(sample.yes_no_answers, ())
        self.assertEqual(sample.free_form_answers, ())

    def test_extract_qa_mixed_annotations_is_answerable(self) -> None:
        paper = {
            "id": "p1",
            "qas": {
                "question_id": ["q1"],
                "question": ["Q?"],
                "answers": [
                    {
                        "answer": [
                            {"unanswerable": True, "evidence": [], "yes_no": True},
                            {"unanswerable": False, "evidence": ["Gold."], "yes_no": False},
                        ]
                    }
                ],
            },
        }
        (sample,) = extract_qa_samples_from_paper(paper)
        self.assertFalse(sample.unanswerable)
        self.assertEqual(sample.evidences, ("Gold.",))
        self.assertEqual(sample.yes_no_answers, ("no",))

    def test_extract_table_body_is_split_when_oversized(self) -> None:
        rows = [[f"row{i}", "x" * 100] for i in range(100)]
        paper = {
            "id": "p2",
            "figures_and_tables": [
                {
                    "caption": "Table 4: Big.",
                    "column_names": ["A", "B"],
                    "rows": rows,
                }
            ],
        }
        passages = extract_passages_from_paper(paper)
        bodies = [p for p in passages if "::body" in p.paragraph_id]
        self.assertGreater(len(bodies), 1)
        self.assertEqual(bodies[0].paragraph_id, "p2::float0::body::part0")
        for body in bodies:
            self.assertLessEqual(len(body.text), _MAX_PASSAGE_CHARS)
            self.assertEqual(body.section_name, "Table body")

    def test_split_long_text_respects_token_limit(self) -> None:
        text = " ".join(f"w{i}" for i in range(200))
        parts = _split_long_text(
            text, tokenizer=_WhitespaceTokenizer(), max_tokens=50, token_overlap=10
        )
        self.assertGreater(len(parts), 1)
        for part in parts:
            self.assertLessEqual(len(part.split()), 50)
        # Consecutive parts overlap by roughly token_overlap tokens.
        self.assertIn(parts[1].split()[0], parts[0].split())

    def test_extract_passages_uses_tokenizer(self) -> None:
        words = " ".join(f"word{i}" for i in range(800))
        paper = {
            "id": "p1",
            "title": "T",
            "full_text": {"section_name": ["Intro"], "paragraphs": [[words]]},
        }
        passages = extract_passages_from_paper(
            paper, tokenizer=_WhitespaceTokenizer()
        )
        self.assertGreater(len(passages), 1)
        for idx, passage in enumerate(passages):
            self.assertLessEqual(len(passage.text.split()), 500)
            self.assertTrue(passage.paragraph_id.endswith(f"::part{idx}"))
            self.assertEqual(passage.source_paragraph_id, "p1::s0::p0")

    def test_build_papers_data_groups_per_paper(self) -> None:
        papers = build_demo_papers() + [{**build_demo_papers()[0], "id": "demo-002"}]
        data = build_papers_data(papers)
        self.assertEqual(len(data), 2)
        self.assertEqual(len(data[0][0]), 4)
        self.assertEqual(len(data[0][1]), 2)
        self.assertTrue(all(p.paper_id == "demo-001" for p in data[0][0]))

    def test_load_papers_jsonl_skips_blank_lines(self) -> None:
        paper = build_demo_papers()[0]
        second = {**paper, "id": "demo-002"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "papers.jsonl"
            path.write_text(
                json.dumps(paper) + "\n\n" + json.dumps(second) + "\n", encoding="utf-8"
            )
            loaded = load_papers_jsonl(path)
        self.assertEqual(len(loaded), 2)
        self.assertEqual(loaded[0]["id"], "demo-001")
        self.assertEqual(loaded[1]["id"], "demo-002")

    def test_load_papers_jsonl_reports_bad_line(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "papers.jsonl"
            path.write_text('{"id": "ok"}\nnot-json\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "line 2"):
                load_papers_jsonl(path)

    def test_load_papers_jsonl_rejects_missing_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "papers.jsonl"
            path.write_text('{"title": "no id"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing a non-empty string 'id'"):
                load_papers_jsonl(path)

    def test_load_papers_jsonl_rejects_duplicate_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "papers.jsonl"
            path.write_text('{"id": "p1"}\n{"id": " p1 "}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate paper id 'p1'"):
                load_papers_jsonl(path)


class TestLoadQasperSubset(unittest.TestCase):
    def test_defaults_to_parquet_export_revision(self) -> None:
        env = {"PAPERLENS_QASPER_REVISION": ""}
        with mock.patch.dict("os.environ", env), mock.patch(
            "src.ingest._load_hf_dataset", return_value=[]
        ) as loader:
            papers, passages, samples = load_qasper_subset(max_papers=3)
        self.assertEqual((papers, passages, samples), ([], [], []))
        self.assertEqual(loader.call_args.kwargs["revision"], "refs/convert/parquet")
        self.assertEqual(loader.call_args.kwargs["split"], "validation[:3]")

    def test_revision_from_env_is_pinned(self) -> None:
        env = {"PAPERLENS_QASPER_REVISION": "abc123"}
        with mock.patch.dict("os.environ", env), mock.patch(
            "src.ingest._load_hf_dataset", return_value=[]
        ) as loader:
            load_qasper_subset()
        self.assertEqual(loader.call_args.kwargs["revision"], "abc123")

    def test_revision_argument_overrides_env(self) -> None:
        env = {"PAPERLENS_QASPER_REVISION": "env-sha"}
        with mock.patch.dict("os.environ", env), mock.patch(
            "src.ingest._load_hf_dataset", return_value=[]
        ) as loader:
            load_qasper_subset(revision="arg-sha")
        self.assertEqual(loader.call_args.kwargs["revision"], "arg-sha")

    def test_load_failure_mentions_pin_hint(self) -> None:
        env = {"PAPERLENS_QASPER_REVISION": "abc123"}
        with mock.patch.dict("os.environ", env), mock.patch(
            "src.ingest._load_hf_dataset", side_effect=ValueError("boom")
        ):
            with self.assertRaisesRegex(RuntimeError, "refs/convert/parquet"):
                load_qasper_subset()

    def test_rejects_non_positive_max_papers(self) -> None:
        with self.assertRaises(ValueError):
            load_qasper_subset(max_papers=0)


if __name__ == "__main__":
    unittest.main()
