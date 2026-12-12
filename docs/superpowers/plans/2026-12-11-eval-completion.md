# Eval Completion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fill the `_pending_` benchmark rows in `README.md` with measured Recall@5/MRR/latency for `dense`, `hybrid_rrf`, and `hybrid_rerank` on the 100-paper QASPER slice, by making `eval/run_eval.py` build each paper's index once across modes.

**Architecture:** Add `evaluate_modes()` that builds one `HybridRAGRetriever` per paper and runs every requested mode on it; keep `evaluate_mode()` as a wrapper so the public signature is unchanged. Add `--threads` and `--dump-failures` CLI options, then run the full benchmark and update the README table and error-analysis section from real output.

**Tech Stack:** Python 3.11+, pytest, sentence-transformers, FAISS, torch (thread control only)

**Spec:** `docs/superpowers/specs/2026-12-11-eval-completion-design.md`

## Global Constraints

- No black-box frameworks (no LangChain/LlamaIndex/Haystack); retrieval and metrics stay explicit Python.
- Full type hints and docstrings on all new/changed functions.
- Latency stays query-only (index build excluded), matching current `evaluate_mode` semantics.
- Tests stay offline (BM25 only); `pytest -q` green after every task.
- Windows PowerShell commands use `.\.venv\Scripts\python.exe`.

## File Structure

- Modify: `eval/run_eval.py` — add `evaluate_modes`, refactor `evaluate_mode` into a wrapper, add `--threads` / `--dump-failures` CLI flags.
- Create: `tests/test_eval.py` — offline tests for `evaluate_modes` parity with `evaluate_mode`.
- Modify: `README.md` — measured benchmark rows + concrete error-analysis cases.
- Delete: `_probe_eval.py`, `_probe2.py` (never committed), `failures.jsonl` after use.

## Review Focus

- `evaluate_modes` with a mode list containing `dense` but not `hybrid_rerank`: must not load the reranker (slow model load) — pinned by the `needs_dense`/`needs_rerank` derivation in Task 1.
- `evaluate_mode` called with its current signature (positional `mode`, keyword `top_k`) must keep working — pinned by existing callers and Task 1 wrapper test.
- Empty `papers_data` or a paper with no samples: metrics must return `num_queries=0` and `0.0` values, not divide by zero — covered by the existing guards, exercised in Task 1 test.
- `--dump-failures` must only record misses (hit=0), one JSON line each, so the error analysis is not flooded — Task 2 adds one line per miss; verified by inspecting the file before writing README cases.
- Rerank latency on CPU at the chosen thread count could make the full run take hours; if it does not finish within a reasonable window, fall back to fewer papers and state the paper count honestly in the README rather than fabricate numbers.

---

### Task 1: `evaluate_modes` with shared retriever + parity tests

**Files:**
- Modify: `eval/run_eval.py:37-108` (replace `evaluate_mode` body; add `evaluate_modes`)
- Test: `tests/test_eval.py`

**Interfaces:**
- Consumes: `HybridRAGRetriever(passages, enable_dense=..., enable_reranker=...)`, `compute_query_metrics(texts, evidences) -> (int, float)`, `EvalMetrics(mode, num_queries, recall_at_k, mrr, mean_latency_ms)`, `build_demo_papers()`, `extract_passages_from_paper(paper)`, `extract_qa_samples_from_paper(paper)`.
- Produces: `evaluate_modes(papers_data: Sequence[tuple[list[Passage], list[QASample]]], modes: Sequence[RetrievalMode], top_k: int = 5) -> list[EvalMetrics]` returning one metrics object per mode, in input order. `evaluate_mode(...)` keeps its current signature and delegates.

- [ ] **Step 1: Write the failing test**

```python
"""Offline tests for eval.run_eval.evaluate_modes."""
from __future__ import annotations

import unittest

from eval.run_eval import evaluate_mode, evaluate_modes
from src.ingest import (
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

    def test_empty_input_returns_zero_metrics_per_mode(self) -> None:
        results = evaluate_modes([], ["bm25"], top_k=5)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].num_queries, 0)
        self.assertEqual(results[0].recall_at_k, 0.0)
        self.assertEqual(results[0].mrr, 0.0)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_eval.py -v`
Expected: FAIL with `ImportError: cannot import name 'evaluate_modes'`.

- [ ] **Step 3: Implement `evaluate_modes` and refactor `evaluate_mode` in `eval/run_eval.py`**

`evaluate_modes` body: derive `needs_dense = any(m != "bm25" for m in modes)` and `needs_rerank = "hybrid_rerank" in modes`; per paper, build one `HybridRAGRetriever(passages, enable_dense=needs_dense, enable_reranker=needs_rerank)`; for each mode and sample, time `retriever.retrieve(...)`, accumulate hits/RR/ms per mode; build `EvalMetrics` per mode in input order. Skip papers with no passages or no samples (existing guard). `evaluate_mode` becomes a wrapper returning `evaluate_modes(papers_data, [mode], top_k)[0]`, preserving its current signature (`enable_dense`/`enable_reranker` params kept for backward compatibility and forwarded as mode-derived flags — simplest: ignore them and derive from `mode`, since a single-mode call's flags are fully determined by the mode; keep the parameters accepted but unused is ugly, so instead have the wrapper pass them through by constructing the modes list and letting `evaluate_modes` derive flags — document that `enable_*` are deprecated no-ops when they conflict with `mode`. Decision: wrapper derives flags from `mode` only; keep params in signature for compatibility).

- [ ] **Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_eval.py -v`
Expected: PASS (3 tests). Then full suite: `.\.venv\Scripts\python.exe -m pytest -q` → all pass.

- [ ] **Step 5: Commit**

```powershell
git add eval/run_eval.py tests/test_eval.py
git commit -m "feat(eval): share one retriever per paper across modes"
```

(Include the Co-authored-by trailer per repo convention.)

---

### Task 2: CLI flags `--threads` and `--dump-failures`

**Files:**
- Modify: `eval/run_eval.py` (`main()` and the per-query loop in `evaluate_modes`)

**Interfaces:**
- Consumes: `evaluate_modes` from Task 1.
- Produces: `python -m eval.run_eval --threads N` sets `torch.set_num_threads(N)` before any model import/use; `--dump-failures PATH` appends one JSON object per missed query with keys `mode`, `paper_id`, `question`, `retrieved_paragraph_ids`, `retrieved_texts`, `evidences`. `evaluate_modes` accepts an optional `failure_sink: Callable[[dict], None] | None = None` invoked only on misses.

- [ ] **Step 1: Add the failure-sink parameter and CLI flags**

In `evaluate_modes`, add `failure_sink: Callable[[dict[str, Any]], None] | None = None`; after computing `(hit, rr)` for a sample, when `hit == 0` and sink is not None, call it with the dict above (`paper_id` from the sample, retrieved ids/texts from `results`). In `main()`, add `--threads type=int default=None` (when set, `import torch; torch.set_num_threads(args.threads)` at the top of `main` before `evaluate_modes`) and `--dump-failures` (path string); when provided, open the file lazily on first miss and write one `json.dumps(...)` line per call. Replace the per-mode loop in `main` with a single `evaluate_modes(papers_data, args.modes, top_k=args.top_k, failure_sink=sink)` call and print the same markdown table from the returned metrics.

- [ ] **Step 2: Verify demo run still works**

Run: `.\.venv\Scripts\python.exe -m eval.run_eval --demo-local --modes bm25`
Expected: table row `| \`bm25\` | 2 | 1.0000 | ... |` printed, exit 0. Then with `--dump-failures failures.jsonl` on the demo fixture: file created but empty (no misses), confirming misses-only behavior.

- [ ] **Step 3: Run full tests**

Run: `.\.venv\Scripts\python.exe -m pytest -q`
Expected: all pass.

- [ ] **Step 4: Commit**

```powershell
git add eval/run_eval.py
git commit -m "feat(eval): add --threads and --dump-failures options"
```

---

### Task 3: Full benchmark run and README update

**Files:**
- Modify: `README.md` (benchmark table rows for `dense`/`hybrid_rrf`/`hybrid_rerank`; error-analysis section)

**Interfaces:**
- Consumes: `python -m eval.run_eval --num-papers 100 --top-k 5 --modes bm25 dense hybrid_rrf hybrid_rerank --threads 4 --dump-failures failures.jsonl` output and `failures.jsonl`.
- Produces: README table with measured values for all four modes (query counts must match across modes), thread count stated in the latency note, and 3–5 concrete error-analysis cases quoting real questions/passages from `failures.jsonl`, each mapped to one of the existing checklist categories. The BM25 row may be refreshed from the same run (same slice) — keep the note that latency includes only query time.

- [ ] **Step 1: Smoke-run dense on a tiny slice first**

Run: `.\.venv\Scripts\python.exe -m eval.run_eval --num-papers 5 --top-k 5 --modes dense hybrid_rrf --threads 4`
Expected: completes and prints plausible rows (guards against a broken dense path before the long rerank run).

- [ ] **Step 2: Run the full benchmark in the background**

Run (async, long `initial_wait`): `.\.venv\Scripts\python.exe -m eval.run_eval --num-papers 100 --top-k 5 --modes bm25 dense hybrid_rrf hybrid_rerank --threads 4 --dump-failures failures.jsonl`
Expected: four markdown rows; each mode reports the same query count. If rerank does not finish in a reasonable window, rerun with `--num-papers 50` and state the actual count used in the README — never write unmeasured numbers.

- [ ] **Step 3: Inspect failures and update README**

Read `failures.jsonl`; pick 3–5 representative misses across categories (table/figure references, multi-hop across sections, abstention-style tangential hits). Update the README table with the measured values, note the thread count, and replace the three placeholder checklist bullets with the concrete cases (short question excerpt + what retrieval returned vs what gold evidence required).

- [ ] **Step 4: Clean up and verify**

Delete `_probe_eval.py`, `_probe2.py`, and `failures.jsonl`. Run `.\.venv\Scripts\python.exe -m pytest -q` → all pass. Run `git --no-pager status --short` → only intended files changed (prior session's pending changes included, to be committed in Task 4).

- [ ] **Step 5: Commit**

```powershell
git add README.md
git rm --cached _probe_eval.py _probe2.py 2>$null; Remove-Item _probe_eval.py,_probe2.py,failures.jsonl -ErrorAction SilentlyContinue
git commit -m "docs: fill benchmark table with measured dense/hybrid results"
```

---

### Task 4: Commit the carried-over working tree

**Files:** `.env.example`, `app.py`, `requirements.txt`, `src/api.py`, `src/ingest.py`, `src/retriever.py`, `tests/test_generator.py`, `tests/test_api.py`, `.dockerignore` (previous session's uncommitted changes, already test-verified: 11 passed at session start).

**Interfaces:** Consumes the green suite from Task 3 Step 4.

- [ ] **Step 1: Review the pending diff briefly**

Run: `git --no-pager diff --stat` and skim `git --no-pager diff src/api.py src/retriever.py`
Expected: changes match the README description (BM25-only default, `/health`, model caching, env flags). No secrets, no probe leftovers.

- [ ] **Step 2: Final verification**

Run: `.\.venv\Scripts\python.exe -m pytest -q`
Expected: all tests pass including `tests/test_eval.py`.

- [ ] **Step 3: Commit everything remaining**

```powershell
git add -A
git commit -m "feat(api): BM25-only default with dense/reranker env flags and health endpoint"
```

- [ ] **Step 4: Verify clean tree**

Run: `git --no-pager status --short; git --no-pager log --oneline -5`
Expected: clean tree; new commits on top of `53afe95`.
