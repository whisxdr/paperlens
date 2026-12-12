"""Paragraph-level ingestion with section metadata for the allenai/qasper dataset."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# bge-small-en-v1.5 and bge-reranker-base truncate input at 512 tokens, so a
# very long paragraph would silently lose its tail in dense/rerank stages.
_MAX_PASSAGE_CHARS = 1800
_PASSAGE_OVERLAP_CHARS = 200


def _split_long_text(
    text: str,
    max_chars: int = _MAX_PASSAGE_CHARS,
    overlap: int = _PASSAGE_OVERLAP_CHARS,
) -> list[str]:
    """Split text into overlapping chunks of at most ``max_chars`` characters.

    Cuts prefer the last whitespace inside the window so words stay intact,
    and each chunk starts ``overlap`` characters before the previous cut so
    evidence straddling a boundary is still retrievable. Text already within
    the limit is returned unchanged as a single chunk.
    """
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + 1, end)
            # Snap only when the boundary keeps most of the window. Snapping
            # to an early space on a long space-free run would make the next
            # step tiny and emit many nested duplicate chunks.
            if boundary >= start + max_chars - overlap:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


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
    """An evaluation question paired with ground-truth evidence paragraphs.

    ``evidences`` is the deduplicated union across answer annotations;
    ``evidence_groups`` preserves each annotation's own evidence set so
    evaluation can score the best-matching annotation instead of the union.
    ``free_form_answers`` and ``yes_no_answers`` keep the reference answers
    for answer-quality metrics.
    """

    paper_id: str
    question_id: str
    question: str
    evidences: tuple[str, ...]
    evidence_groups: tuple[tuple[str, ...], ...] = ()
    free_form_answers: tuple[str, ...] = ()
    yes_no_answers: tuple[str, ...] = ()


def _render_table_rows(rows: Any, column_names: Any) -> list[str]:
    """Render table rows as plain lines, preserving column positions.

    Empty cells stay as empty fields so a value remains aligned with its
    column instead of shifting left. Rows shaped as
    ``{"row": [...], "header": [...]}`` (the raw QASPER JSON style) are
    unwrapped, and non-sequence entries are skipped.
    """
    lines: list[str] = []
    if column_names:
        header = ["" if name is None else str(name).strip() for name in column_names]
        if any(header):
            lines.append(" | ".join(header))
    for row in rows or []:
        if isinstance(row, dict):
            row = row.get("row")
        if not isinstance(row, (list, tuple)):
            continue
        cells = ["" if cell is None else str(cell).strip() for cell in row]
        while cells and not cells[-1]:
            cells.pop()
        if any(cells):
            lines.append(" | ".join(cells))
    return lines


def _extract_figures_and_tables(
    paper: dict[str, Any], paper_id: str, paper_title: str
) -> list[Passage]:
    """Index figure/table captions (and table bodies when present) as passages.

    QASPER keeps figures and tables outside ``full_text.paragraphs``, and its
    gold evidence for them is the caption prefixed with ``FLOAT SELECTED: ``.
    Captions are therefore stored verbatim in their own passage so evidence
    matching can find them; table rows become a second searchable passage.
    Both the Hub's columnar ``{caption, file}`` shape and the original
    script's list-of-structs shape are supported.
    """
    floats = paper.get("figures_and_tables") or []
    entries: list[dict[str, Any]]
    if isinstance(floats, dict):
        entries = [
            {"caption": caption} for caption in (floats.get("caption") or [])
        ]
    elif isinstance(floats, list):
        entries = [entry for entry in floats if isinstance(entry, dict)]
    else:
        entries = []

    passages: list[Passage] = []
    for idx, entry in enumerate(entries):
        caption = str(entry.get("caption") or "").strip()
        if caption:
            passages.append(
                Passage(
                    paper_id=paper_id,
                    paper_title=paper_title,
                    section_name="Figure/Table",
                    paragraph_id=f"{paper_id}::float{idx}",
                    text=caption,
                )
            )
        body_lines = _render_table_rows(entry.get("rows"), entry.get("column_names"))
        if body_lines:
            passages.append(
                Passage(
                    paper_id=paper_id,
                    paper_title=paper_title,
                    section_name="Table body",
                    paragraph_id=f"{paper_id}::float{idx}::body",
                    text="\n".join(body_lines),
                )
            )
    return passages


def extract_passages_from_paper(paper: dict[str, Any]) -> list[Passage]:
    """Extract paragraph-level passages (with section metadata) from a QASPER paper record.

    Args:
        paper: A dictionary matching the `allenai/qasper` schema.

    Returns:
        Ordered list of non-empty Passage objects with deterministic IDs.
    """
    paper_id = str(paper.get("id") or "unknown")
    paper_title = str(paper.get("title") or "").strip()
    full_text = paper.get("full_text")
    if not isinstance(full_text, dict):
        full_text = {}
    section_names = full_text.get("section_name") or []
    if not isinstance(section_names, list):
        section_names = []
    section_paragraphs = full_text.get("paragraphs") or []
    if not isinstance(section_paragraphs, list):
        section_paragraphs = []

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
            parts = _split_long_text(cleaned)
            for part_idx, part in enumerate(parts):
                passages.append(
                    Passage(
                        paper_id=paper_id,
                        paper_title=paper_title,
                        section_name=sec_name,
                        # Only split paragraphs carry a part suffix, so IDs of
                        # ordinary paragraphs stay stable.
                        paragraph_id=(
                            paragraph_id if len(parts) == 1 else f"{paragraph_id}::part{part_idx}"
                        ),
                        text=part,
                    )
                )
    passages.extend(_extract_figures_and_tables(paper, paper_id, paper_title))
    return passages


def extract_qa_samples_from_paper(paper: dict[str, Any]) -> list[QASample]:
    """Extract questions that have non-empty ground-truth evidence."""
    paper_id = str(paper.get("id") or "unknown")
    qas = paper.get("qas")
    if not isinstance(qas, dict):
        qas = {}
    questions = qas.get("question") or []
    question_ids = qas.get("question_id") or []
    answers_list = qas.get("answers") or []
    if not isinstance(questions, list) or not isinstance(answers_list, list):
        return []
    if not isinstance(question_ids, list):
        question_ids = []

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
        evidence_groups: list[tuple[str, ...]] = []
        free_form_answers: list[str] = []
        yes_no_answers: list[str] = []
        for ans in raw_answers:
            if not isinstance(ans, dict):
                continue
            group: list[str] = []
            for ev in ans.get("evidence") or []:
                if ev is None:
                    continue
                ev_clean = str(ev).strip()
                if not ev_clean:
                    continue
                if ev_clean not in group:
                    group.append(ev_clean)
                if ev_clean not in seen:
                    seen.add(ev_clean)
                    evidence_set.append(ev_clean)
            if group:
                evidence_groups.append(tuple(group))

            free_form = str(ans.get("free_form_answer") or "").strip()
            if not free_form:
                spans = [str(s).strip() for s in ans.get("extractive_spans") or [] if s]
                free_form = " ".join(span for span in spans if span)
            if free_form and free_form not in free_form_answers:
                free_form_answers.append(free_form)

            raw_yes_no = ans.get("yes_no")
            if isinstance(raw_yes_no, bool):
                normalized = "yes" if raw_yes_no else "no"
            elif isinstance(raw_yes_no, str) and raw_yes_no.strip().casefold() in {"yes", "no"}:
                normalized = raw_yes_no.strip().casefold()
            else:
                normalized = ""
            if normalized and normalized not in yes_no_answers:
                yes_no_answers.append(normalized)

        if evidence_set:
            samples.append(
                QASample(
                    paper_id=paper_id,
                    question_id=q_id,
                    question=q_text,
                    evidences=tuple(evidence_set),
                    evidence_groups=tuple(evidence_groups),
                    free_form_answers=tuple(free_form_answers),
                    yes_no_answers=tuple(yes_no_answers),
                )
            )
    return samples


def load_papers_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load QASPER-like paper records from a UTF-8 JSON Lines file.

    Blank lines are ignored; every other line must be a JSON object carrying a
    non-empty, unique string ``id`` (paper IDs are part of every passage ID, so
    duplicates would collide in fused retrieval results).

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If a line is not valid JSON, not a JSON object, or has a
            missing/duplicate paper ID.
    """
    papers: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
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
            paper_id = record.get("id")
            if not isinstance(paper_id, str) or not paper_id.strip():
                raise ValueError(
                    f"Paper on line {line_no} of {path} is missing a non-empty string 'id'."
                )
            normalized_id = paper_id.strip()
            if normalized_id in seen_ids:
                raise ValueError(
                    f"Duplicate paper id '{normalized_id}' on line {line_no} of {path}."
                )
            seen_ids.add(normalized_id)
            papers.append({**record, "id": normalized_id})
    return papers


def _load_hf_dataset(**kwargs: Any) -> Any:
    """Import `datasets` lazily and load `allenai/qasper` from the Hub."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "The 'datasets' package is required. Install dependencies via `pip install -r requirements.txt`."
        ) from exc
    return load_dataset("allenai/qasper", **kwargs)


def load_qasper_subset(
    split: str = "validation",
    max_papers: int = 100,
    revision: str | None = None,
) -> tuple[list[dict[str, Any]], list[Passage], list[QASample]]:
    """Load a subset of `allenai/qasper` from Hugging Face Datasets.

    The Hub's auto-converted Parquet data is used, so the dataset's remote
    loading script is never executed. ``revision`` (or the
    ``PAPERLENS_QASPER_REVISION`` environment variable) pins a commit for
    reproducible evaluation runs; it must be a commit on the
    ``refs/convert/parquet`` branch, since commits on ``main`` only exist
    alongside the dataset script.
    """
    if max_papers <= 0:
        raise ValueError("max_papers must be a positive integer.")

    pinned_revision = (
        revision or os.getenv("PAPERLENS_QASPER_REVISION", "")
    ).strip() or None
    load_kwargs: dict[str, Any] = {
        "split": f"{split}[:{max_papers}]",
        # Pin to the Parquet conversion branch: unlike `main`, it has no
        # dataset script, so `datasets` resolves the Parquet files directly
        # instead of falling back to executing remote code.
        "revision": pinned_revision or "refs/convert/parquet",
    }
    try:
        dataset = _load_hf_dataset(**load_kwargs)
    except Exception as exc:
        hint = (
            " A pinned PAPERLENS_QASPER_REVISION must be a commit on the"
            " 'refs/convert/parquet' branch; commits on 'main' require the"
            " dataset script."
            if pinned_revision
            else ""
        )
        raise RuntimeError(
            f"Failed to load 'allenai/qasper' split '{split}': {exc}{hint}"
        ) from exc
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
                                ],
                                "free_form_answer": "Reciprocal Rank Fusion with k=60.",
                            }
                        ]
                    },
                    {
                        "answer": [
                            {
                                "evidence": [
                                    "A cross-encoder reranker (bge-reranker-base) scores the fused candidates down to top-5."
                                ],
                                "free_form_answer": "bge-reranker-base",
                            }
                        ]
                    },
                ],
            },
        }
    ]
