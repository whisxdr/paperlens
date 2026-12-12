# PaperLens — Scientific Paper Hybrid RAG & Evaluation Harness

**PaperLens** is an end-to-end, framework-free Retrieval-Augmented Generation (RAG) system and evaluation harness built on the [`allenai/qasper`](https://huggingface.co/datasets/allenai/qasper) scientific NLP paper dataset.

Instead of wrapping black-box frameworks, PaperLens implements **paragraph-level chunking that preserves section metadata and splits oversized paragraphs/tables by token budget**, **BM25 sparse retrieval**, **BGE dense vector search (FAISS)**, **Reciprocal Rank Fusion (RRF)**, **Cross-Encoder reranking**, **citation-validated generation with explicit abstention**, and an **automated evaluation suite** from scratch.

## Architecture

```text
[allenai/qasper]
       │
       ▼
Section-Metadata Ingest (src/ingest.py)
       ├──► BM25 Sparse Index ──────┐
       │                            ├──► Reciprocal Rank Fusion (Top-20)
       └──► BGE-Small + FAISS ──────┘              │
                                                   ▼
                                     Cross-Encoder Reranker (Top-5)
                                                   │
                                                   ▼
                                   Grounded Generator + Citation Check
                                                   │
                                                   ▼
                               FastAPI (/query) + Streamlit UI (app.py)
```

## Quickstart

### 1. Install Dependencies
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

### 2. Run Unit Tests (Offline, Zero API Key Required)
```bash
python -m unittest discover -s tests -v
# or with pytest:
pytest -v
```

### 3. Run Retrieval Benchmark on `allenai/qasper`
```bash
# Offline smoke test with built-in fixture:
python -m eval.run_eval --demo-local

# Full benchmark on 100 QASPER validation papers (one shared index per paper):
python -m eval.run_eval --num-papers 100 --top-k 5 --modes bm25 dense hybrid_rrf hybrid_rerank \
    --threads 4 --dump-failures failures.jsonl
```

`--threads N` pins the torch CPU thread count (dense/rerank latency is highly sensitive to it) and `--dump-failures PATH` writes one JSON line per missed query (question, retrieved passages, gold evidence) for error analysis. `--answer-metrics` adds an answer-quality table for the first `--modes` entry: QASPER-style token F1 over free-form references, yes/no accuracy, abstention rate, and answerability metrics (abstention recall on unanswerable questions, abstention rate on answerable ones, and overall answerability accuracy). `--answer-eval extractive|llm` picks the generation path (the offline extractive fallback by default; `llm` requires `LLM_BASE_URL`). `--tokenizer auto|off` controls long-paragraph chunking: `auto` uses the embedding tokenizer's token limit when it is cached locally, `off` uses the character heuristic.

The harness reports **Hit@K** (stored in the `recall_at_k` field for compatibility) — the fraction of queries with at least one gold evidence paragraph in the top-K results — plus **Evidence Recall@K**, the mean fraction of a question's gold paragraphs that were retrieved, and **MRR**. Matching is chunk-aware: a retrieved chunk counts when the full gold evidence is contained in it, and a partial overlap only counts when the chunk is a complete, unsplit paragraph. Chunk-level variants (`chunk_hit_at_k`, `chunk_evidence_recall_at_k`) keep the older lenient ≥40-character substring rule and are reported separately so split-chunk effects stay visible. They are an upper bound, not a replacement for the strict metrics: a chunk that covers only part of the evidence counts there, so evidence spanning adjacent chunks appears as a strict miss but a lenient partial hit. Unanswerable QASPER questions are kept for answerability scoring but skipped for retrieval metrics, since they have no gold evidence.

### 4. Launch API & Demo UI
```bash
# Terminal 1: FastAPI backend
uvicorn src.api:app --reload --port 8000

# Terminal 2: Streamlit frontend
streamlit run app.py
```

Or run both via Docker Compose:
```bash
docker compose up --build
```
`.env` is optional for Compose: the API starts with built-in defaults when it is absent. Both services bind to `127.0.0.1` only (port `8000` for the API, `8501` for the UI), so nothing is reachable from your network unless you edit `docker-compose.yml`. Model downloads are kept in the `hf-cache` named volume, and the UI waits for the API `/health` check before starting.

To serve your own corpus in Compose, place the JSONL file at `./data/papers.jsonl` (mounted read-only as `/data`) and set `PAPERLENS_PAPERS_PATH=/data/papers.jsonl` in `.env`. To require a key on `/query`, set `PAPERLENS_API_KEY=<secret>`: the API then expects it as the `X-API-Key` header (the bundled Streamlit UI forwards it automatically), while `/health` stays public.

### API retrieval backend

The FastAPI service (`src/api.py`) starts **BM25-only by default** so it boots instantly without model downloads — `dense`, `hybrid_rrf`, and `hybrid_rerank` requests then return HTTP 400 with a clear message. To enable the neural stages locally:

```bash
# .env
PAPERLENS_ENABLE_DENSE=true
PAPERLENS_ENABLE_RERANKER=true   # optional, on top of dense
```

`GET /health` reports the default query mode (`default_query_mode`, always `bm25` to match the `/query` default), the modes the loaded backend can serve (`available_modes`), `dense_enabled`, `reranker_enabled`, and whether an LLM endpoint is configured (`llm_configured`). The Streamlit UI surfaces API errors instead of crashing, and its **Extractive only** checkbox chooses between citing the top passage and calling the LLM.

By default the API indexes the built-in 4-passage demo fixture. Set `PAPERLENS_PAPERS_PATH` to a JSON Lines file (one QASPER-like paper record per line, as returned by `load_qasper_subset`) to serve your own corpus; records must have unique, non-blank `id` values, and a missing or malformed file fails at startup instead of silently serving the demo data.

`/query` responses include `citations_valid`, which reports only whether each `[paragraph_id]` citation refers to a retrieved passage — it does not verify that the passage entails the generated claim. When `PAPERLENS_API_KEY` is set, `/query` requires a matching `X-API-Key` header and returns 401 otherwise; `app.py` reads the same variable and sends it.

## Benchmark results

Measured with `python -m eval.run_eval --num-papers 100 --top-k 5 --modes bm25 dense hybrid_rrf hybrid_rerank --threads 4` on the first 100 `validation` papers of `allenai/qasper` (264 questions with ground-truth evidence), using `bge-small-en-v1.5` for dense retrieval and `bge-reranker-base` for reranking. Latency is query-only (index build and the first lazy-load call per mode are excluded), CPU-only with 4 torch threads on a Qualcomm Snapdragon X X126100 (Oryon) with 15.6 GB RAM; dense/rerank latencies are machine-dependent and the cross-encoder dominates. The QASPER revision is not pinned by default (the `refs/convert/parquet` branch head is used): set `PAPERLENS_QASPER_REVISION` to a commit on that branch to reproduce a run exactly, since the head can move.

| Retrieval Mode | Queries | Hit@5 | Evidence Recall@5 | MRR | Mean Latency (ms) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `bm25` (Baseline) | 264 | 0.5720 | 0.3725 | 0.3401 | 0.26 | Strong on exact model/metric names; cheapest by far |
| `dense` (`bge-small-en-v1.5`) | 264 | **0.6856** | **0.4745** | **0.4383** | 29.03 | Best Hit@5, Evidence Recall and MRR; wins the paraphrase-heavy questions BM25 misses |
| `hybrid_rrf` (BM25 + Dense) | 264 | 0.6553 | 0.4430 | 0.4309 | 27.17 | Between the two: recovers some BM25-only hits but dilutes dense's edge |
| `hybrid_rerank` (+ `bge-reranker-base`) | 264 | 0.6250 | 0.4265 | 0.3816 | 11418.11 | Cross-encoder *lowers* every metric vs. dense on this slice and is far too slow on CPU |

`dense` beats `bm25` by +11.4 Hit@5 points and +10.2 Evidence Recall@5 points; `hybrid_rrf` lands between the two. The cross-encoder reranker does not pay for itself here (it reorders the RRF top-20 and demotes gold passages): it loses 6.1 Hit@5 points vs. `dense` while costing 11.4 s/query on CPU, impractical without a GPU. Reranking could still help precision on a harder slice or with a stronger cross-encoder, but these numbers do not support the claim.

Re-run the benchmark anytime with the command above; update this table with the fresh numbers. The table predates long-paragraph and table-body splitting, the chunk-aware matchers, and the hybrid abstention guard, so its numbers should be treated as stale until re-measured.

## Error analysis

From the 394 misses logged by `--dump-failures` on the 264-query slice (115 BM25, 84 dense, 93 hybrid_rrf, 102 hybrid_rerank; 39 questions missed by every mode; the dump predates the current matcher, so per-mode counts are off by a couple of queries):

1. **Tables & figures (46 unique questions).** Gold evidence is often table content that text extraction flattens, e.g. *"What accuracy does the proposed system achieve?"* whose gold is `FLOAT SELECTED: Table 2: Main results on the DL-PS data.` The retrieved top-1 is a related method paragraph, never the table. Standard QASPER ingestion only provides float captions (and file names), so captions are now indexed as their own passages; table bodies are indexed only for corpora that actually carry rows (e.g. custom JSONL or the raw AI2 tarball). This miss count predates float indexing and should shrink on the next run, but questions whose answer lives inside a table body rather than its caption remain hard.
2. **Multi-hop evidence (60 unique questions).** Questions like *"did they use a crowdsourcing platform for manual annotations?"* carry 3 gold paragraphs spread across sections; Top-5 retrieval rarely returns all of them, and Hit@5 counts a query as a hit only if one evidence paragraph appears.
3. **Lexical vs. semantic mismatch.** *"What predictive model do they build?"* is missed by all modes: BM25 matches the paper's topic words while the gold paragraph (`logistic regression ... bag-of-words`) uses different vocabulary. Conversely, 15 questions are BM25-only misses that dense hits (e.g. *"What does KBQA abbreviate for"*), which is where dense's +11.4 Hit@5 points come from.
4. **Reranker demotion.** `hybrid_rerank` loses 6.1 Hit@5 points vs. `dense`: the cross-encoder sometimes pushes a gold passage out of the top-5 that RRF had ranked inside it. The rerank gain would need a harder slice (where fused candidates are noisy) or a stronger cross-encoder to show.
5. **Abstention calibration (generation, not retrieval).** BM25 now drops zero-score passages and the extractive fallback abstains when the top score is non-positive, so out-of-domain questions abstain in the default BM25 path. Dense and reranker scores still lack calibrated thresholds, so those modes can answer a tangential passage; with the LLM path, `validate_citations` flags unsupported `[paragraph_id]` citations.

## Limitations

- **CPU-only latencies.** Dense and especially cross-encoder reranking are slow on CPU; the API defaults to BM25 so it starts without model downloads, and the neural modes must be enabled explicitly.
- **Retrieval metrics are text-based, not ID-based.** QASPER gold evidence is matched as normalized text (case/whitespace-insensitive) against retrieved chunks, not by paragraph ID. The strict matcher requires the full evidence inside a chunk, or a reversed partial match only when the chunk is a complete, unsplit paragraph; the separate chunk-level metrics keep the lenient ≥40-character rule. A paraphrase of the gold passage still scores as a miss.
- **Answer quality is measured with the extractive generator by default.** `--answer-metrics` reports token F1, yes/no accuracy, abstention and answerability, but without an LLM endpoint (`--answer-eval llm`) it scores the extractive fallback, so it is a lower bound rather than a measure of the LLM path. Faithfulness still relies on citation validation.
- **Uncalibrated abstention thresholds.** Only non-positive scores trigger abstention; dense cosine and reranker logits need per-mode thresholds measured on the eval set.
- **QASPER revision is not pinned by default.** Loading uses the `refs/convert/parquet` branch of the Hub repo (the dataset's remote loading script is never executed), but that branch head can move, so benchmark numbers can shift if the dataset is updated; set `PAPERLENS_QASPER_REVISION` to a commit on that branch to reproduce a run exactly. A commit on `main` cannot be used without executing the dataset script.
- **Single-process serving.** The FastAPI app loads the corpus and models in-process; authentication is at most a single static API key (`PAPERLENS_API_KEY`, off by default) with no rate limiting, and there is no index persistence, so it is a demo service rather than a production deployment.
- **Reranker parameters are library defaults.** `bge-reranker-base` is used without warm-up or tuned batching, which contributes to the high CPU latency.

## License

MIT - see [LICENSE](LICENSE).

The QASPER dataset is distributed by AI2 under CC BY 4.0; PaperLens downloads it at runtime and does not redistribute it.
