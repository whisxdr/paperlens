import unittest

from src.ingest import (
    build_demo_papers,
    extract_passages_from_paper,
    extract_qa_samples_from_paper,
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


if __name__ == "__main__":
    unittest.main()
