# PaperLens — Scientific Paper Hybrid RAG & Evaluation Harness

**PaperLens** is an end-to-end, framework-free Retrieval-Augmented Generation (RAG) system and evaluation harness built on the [`allenai/qasper`](https://huggingface.co/datasets/allenai/qasper) scientific NLP paper dataset.

Instead of wrapping black-box frameworks, PaperLens implements **section-aware chunking**, **BM25 sparse retrieval**, **BGE dense vector search (FAISS)**, **Reciprocal Rank Fusion (RRF)**, **Cross-Encoder reranking**, **citation-enforced generation**, and an **automated evaluation suite** from scratch.

## Architecture

```text
[allenai/qasper]
       │
       ▼
Section-Aware Ingest (src/ingest.py)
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

# Full benchmark on 100 QASPER validation papers:
python -m eval.run_eval --num-papers 100 --top-k 5 --modes bm25 dense hybrid_rrf hybrid_rerank
```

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

## Benchmark Template (Fill After Running `eval/run_eval.py`)

| Retrieval Mode | Recall@5 | MRR | Mean Latency (ms) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `bm25` (Baseline) | _TBD_ | _TBD_ | _TBD_ | Strong on exact model/metric names |
| `dense` (`bge-small-en-v1.5`) | _TBD_ | _TBD_ | _TBD_ | Captures paraphrased queries |
| `hybrid_rrf` (BM25 + Dense) | _TBD_ | _TBD_ | _TBD_ | Combines lexical + semantic signals |
| `hybrid_rerank` (+ `bge-reranker-base`) | _TBD_ | _TBD_ | _TBD_ | Highest precision at Top-5 |

## Error Analysis Checklist

Document 3–5 failure cases observed during evaluation in your final portfolio submission:
1. **Tables & Figures**: QASPER questions referencing numeric tables where text extraction lacks column headers.
2. **Multi-hop Evidence**: Questions requiring synthesis across *Method* and *Experiments* sections beyond Top-5.
3. **Abstention Calibration**: Cases where the generator abstains too conservatively or cites tangentially related passages.
