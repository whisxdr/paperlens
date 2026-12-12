# Eval completion design

Date: 2026-12-11
Approach: A — finish the evaluation story

## Intent

Complete the benchmark promised in `README.md`: fill the `_pending_` rows
(`dense`, `hybrid_rrf`, `hybrid_rerank`) with measured numbers on the same
100-paper QASPER validation slice as the BM25 baseline (264 queries,
Recall@5 = 0.5644), document concrete failure cases, and commit the
in-progress work from the previous session.

## Goals

- One index build per paper across all evaluated modes (today
  `evaluate_mode` rebuilds a retriever per mode per paper, re-encoding
  every passage for dense modes).
- Full benchmark run for all four modes; README table updated with real
  numbers (queries, Recall@5, MRR, mean latency ms).
- Error analysis section with 3–5 concrete failure cases from the run,
  categorized per the existing checklist (tables/figures, multi-hop,
  abstention calibration).
- Previous session's uncommitted changes committed; probe scripts removed.

## Non-goals

- Changing retrieval semantics (BM25, RRF k=60, reranker stay as-is).
- API productization (real paper ingestion) or LLM-path changes — those
  are approaches B and C.
- Tuning hyperparameters to chase recall.

## Design

### `eval/run_eval.py`

- Add `evaluate_modes(papers_data, modes, top_k) -> list[EvalMetrics]`:
  builds one `HybridRAGRetriever` per paper with `enable_dense` /
  `enable_reranker` derived from the requested modes, then runs every
  mode × sample on that shared retriever. Latency remains query-only
  (index build excluded), matching current semantics.
- Keep `evaluate_mode(...)` as a thin wrapper over `evaluate_modes` so
  the existing public signature and behavior are preserved.
- Add `--threads N` (default: torch default) calling
  `torch.set_num_threads` — the cross-encoder stage dominates rerank
  latency and results are meaningless without stating the thread count.
- Add `--dump-failures PATH`: writes one JSON line per missed query
  (mode, question, paper id, retrieved paragraph ids/texts, gold
  evidences) for the error-analysis write-up.

### Run and docs

1. Smoke: `python -m eval.run_eval --demo-local --modes bm25`.
2. Full: `python -m eval.run_eval --num-papers 100 --top-k 5
   --modes bm25 dense hybrid_rrf hybrid_rerank --threads 4
   --dump-failures failures.jsonl` (run in background; rerank is slow).
3. Update the README benchmark table with measured values and the
   thread count; rewrite the error-analysis checklist items with
   concrete cases drawn from `failures.jsonl`.
4. Delete `_probe_eval.py` and `_probe2.py`; delete `failures.jsonl`
   after use (or keep it out of git — it is run output, not source).

### Tests

- New `tests/test_eval.py`: `evaluate_modes` on the demo fixture with
  `bm25` agrees with `evaluate_mode` (2 queries, Recall@5 = 1.0), and
  a multi-mode call returns one `EvalMetrics` per requested mode.
  BM25-only so tests stay offline.
- Full suite (`pytest -q`) green before committing.

## Commit plan

Single commit covering: eval harness changes, README numbers and error
analysis, new test, and the previous session's pending changes. Probe
scripts deleted in the same commit (they were never committed).
