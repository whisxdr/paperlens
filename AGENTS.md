# AGENTS.md — PaperLens Engineering Contract

1. **No Black-Box Frameworks**: Do not introduce LangChain, LlamaIndex, or Haystack. Keep chunking, BM25, FAISS, RRF, cross-encoder reranking, and evaluation metrics explicit in Python.
2. **Type Hints & Error Handling**: Python 3.11+, full type hints, docstrings, and explicit exception handling.
3. **Evaluation First**: Measure every retrieval change in `eval/run_eval.py` (Recall@5, MRR, mean latency in ms).
4. **Grounded Generation**: Enforce `[paragraph_id]` citations and explicit abstention when evidence is missing. Validate citations programmatically.
5. **Testing**: Keep `tests/` passing (`pytest` or `python -m unittest discover -s tests -v`) after every change.
