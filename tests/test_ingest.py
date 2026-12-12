import json
import tempfile
import unittest
from pathlib import Path

from src.ingest import (
    build_demo_papers,
    extract_passages_from_paper,
    extract_qa_samples_from_paper,
    load_papers_jsonl,
)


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

    def test_load_papers_jsonl_skips_blank_lines(self) -> None:
        paper = build_demo_papers()[0]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "papers.jsonl"
            path.write_text(
                json.dumps(paper) + "\n\n" + json.dumps(paper) + "\n", encoding="utf-8"
            )
            loaded = load_papers_jsonl(path)
        self.assertEqual(len(loaded), 2)
        self.assertEqual(loaded[0]["id"], "demo-001")

    def test_load_papers_jsonl_reports_bad_line(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "papers.jsonl"
            path.write_text('{"id": "ok"}\nnot-json\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "line 2"):
                load_papers_jsonl(path)


if __name__ == "__main__":
    unittest.main()
