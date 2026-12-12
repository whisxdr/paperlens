"""Paragraph-level ingestion with section metadata for the allenai/qasper dataset."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Passage:
    """A single paragraph chunk with section and paper metadata."""

    paper_id: str
    paper_title: str
    section_name: str
    paragraph_id: str
    text: str


@dataclass(frozen=True)
class QASample:
    """An evaluation question paired with ground-truth evidence paragraphs."""

    paper_id: str
    question_id: str
    question: str
    evidences: tuple[str, ...]


def extract_passages_from_paper(paper: dict[str, Any]) -> list[Passage]:
    """Extract paragraph-level passages (with section metadata) from a QASPER paper record.

    Args:
        paper: A dictionary matching the `allenai/qasper` schema.

    Returns:
        Ordered list of non-empty Passage objects with deterministic IDs.
    """
    paper_id = str(paper.get("id") or "unknown")
    paper_title = str(paper.get("title") or "").strip()
    full_text = paper.get("full_text") or {}
    section_names = full_text.get("section_name") or []
    section_paragraphs = full_text.get("paragraphs") or []

    passages: list[Passage] = []
    for sec_idx, para_list in enumerate(section_paragraphs):
        sec_name = (
            str(section_names[sec_idx]).strip()
            if sec_idx < len(section_names) and section_names[sec_idx]
            else f"Section {sec_idx + 1}"
        )
        for p_idx, raw_text in enumerate(para_list or []):
            if raw_text is None:
                continue
            cleaned = str(raw_text).strip()
            if not cleaned:
                continue
            paragraph_id = f"{paper_id}::s{sec_idx}::p{p_idx}"
            passages.append(
                Passage(
                    paper_id=paper_id,
                    paper_title=paper_title,
                    section_name=sec_name,
                    paragraph_id=paragraph_id,
                    text=cleaned,
                )
            )
    return passages


def extract_qa_samples_from_paper(paper: dict[str, Any]) -> list[QASample]:
    """Extract questions that have non-empty ground-truth evidence."""
    paper_id = str(paper.get("id") or "unknown")
    qas = paper.get("qas") or {}
    questions = qas.get("question") or []
    question_ids = qas.get("question_id") or []
    answers_list = qas.get("answers") or []

    samples: list[QASample] = []
    for idx, question in enumerate(questions):
        q_text = str(question or "").strip()
        if not q_text or idx >= len(answers_list):
            continue
        q_id = (
            str(question_ids[idx] or f"{paper_id}::q{idx}")
            if idx < len(question_ids)
            else f"{paper_id}::q{idx}"
        )
        ans_group = answers_list[idx] or {}
        if not isinstance(ans_group, dict):
            continue
        raw_answers = ans_group.get("answer") or []

        evidence_set: list[str] = []
        seen: set[str] = set()
        for ans in raw_answers:
            if not isinstance(ans, dict):
                continue
            for ev in ans.get("evidence") or []:
                if ev is None:
                    continue
                ev_clean = str(ev).strip()
                if ev_clean and ev_clean not in seen:
                    seen.add(ev_clean)
                    evidence_set.append(ev_clean)

        if evidence_set:
            samples.append(
                QASample(
                    paper_id=paper_id,
                    question_id=q_id,
                    question=q_text,
                    evidences=tuple(evidence_set),
                )
            )
    return samples


def load_papers_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load QASPER-like paper records from a UTF-8 JSON Lines file.

    Blank lines are ignored; every other line must be a JSON object.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If a line is not valid JSON or not a JSON object.
    """
    papers: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_no} of {path}: {exc}"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected a JSON object on line {line_no} of {path}.")
            papers.append(record)
    return papers


def load_qasper_subset(
    split: str = "validation", max_papers: int = 100
) -> tuple[list[dict[str, Any]], list[Passage], list[QASample]]:
    """Load a subset of `allenai/qasper` from Hugging Face Datasets."""
    if max_papers <= 0:
        raise ValueError("max_papers must be a positive integer.")

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "The 'datasets' package is required. Install dependencies via `pip install -r requirements.txt`."
        ) from exc

    try:
        # allenai/qasper ships a loading script; datasets>=3 refuses to run it
        # without trust_remote_code=True.
        dataset = load_dataset(
            "allenai/qasper", split=f"{split}[:{max_papers}]", trust_remote_code=True
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to load 'allenai/qasper' split '{split}': {exc}") from exc
    papers = [dict(row) for row in dataset]

    all_passages: list[Passage] = []
    all_samples: list[QASample] = []
    for paper in papers:
        all_passages.extend(extract_passages_from_paper(paper))
        all_samples.extend(extract_qa_samples_from_paper(paper))

    return papers, all_passages, all_samples


def build_demo_papers() -> list[dict[str, Any]]:
    """Return a tiny deterministic in-memory QASPER-like fixture for offline testing."""
    return [
        {
            "id": "demo-001",
            "title": "Hybrid Retrieval for Scientific Literature",
            "full_text": {
                "section_name": ["Abstract", "Method", "Experiments"],
                "paragraphs": [
                    [
                        "We study hybrid retrieval combining BM25 and dense bi-encoders for scientific QA.",
                    ],
                    [
                        "Our pipeline fuses top-20 sparse BM25 results and dense BGE-small vectors using Reciprocal Rank Fusion with k=60.",
                        "A cross-encoder reranker (bge-reranker-base) scores the fused candidates down to top-5.",
                    ],
                    [
                        "On the QASPER validation subset, hybrid retrieval with reranking improves Recall@5 by 11.4 points over BM25.",
                    ],
                ],
            },
            "qas": {
                "question_id": ["q1", "q2"],
                "question": [
                    "What fusion constant k is used in Reciprocal Rank Fusion?",
                    "Which cross-encoder model is used for reranking?",
                ],
                "answers": [
                    {
                        "answer": [
                            {
                                "evidence": [
                                    "Our pipeline fuses top-20 sparse BM25 results and dense BGE-small vectors using Reciprocal Rank Fusion with k=60."
                                ]
                            }
                        ]
                    },
                    {
                        "answer": [
                            {
                                "evidence": [
                                    "A cross-encoder reranker (bge-reranker-base) scores the fused candidates down to top-5."
                                ]
                            }
                        ]
                    },
                ],
            },
        }
    ]
