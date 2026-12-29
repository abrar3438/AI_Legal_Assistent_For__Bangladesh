# CHANGELOG_RAG.md

This file summarizes the RAG architecture upgrade, one section per phase, the new
settings, and migration notes.

## Phase 1 — Grounding, Safety, and Citation

- Added `Citation`, `ChunkRef`, and `RAGAnswer` models in `core/models.py`.
- Added threshold filtering, refusal path, and citation extraction to
  `RAGChainService.query_with_grounding()`.
- Added `RETRIEVAL_SCORE_THRESHOLD`, `MIN_RELEVANT_CHUNKS`, `REFUSAL_MESSAGE`,
  and `ENABLE_CITATIONS` settings.
- Added page-aware PDF extraction and structure-aware chunking metadata
  (`act_name`, `section_number`, `page_number`, `chunk_index`).

## Phase 2 — Hybrid Retrieval + Reranking

- Added `HybridRetrieverService` (`services/hybrid_retriever.py`): BM25 sparse
  retrieval over the FAISS docstore fused with dense similarity via Reciprocal
  Rank Fusion (RRF).
- Added `RerankerService` (`services/reranker.py`): lazy-loaded cross-encoder
  (`BAAI/bge-reranker-v2-m3`) with optional disable and graceful fallback.
- Wired `query_with_grounding()` to condense the question with history, retrieve
  hybrid, rerank, filter by threshold, then generate with citations.
- Added `rank-bm25==0.2.2` to `requirements.txt` and `pyproject.toml`.
- Settings: `USE_HYBRID_RETRIEVAL`, `HYBRID_INITIAL_K`, `HYBRID_RRF_K`,
  `HYBRID_DENSE_WEIGHT`, `HYBRID_SPARSE_WEIGHT`, `RERANKER_ENABLED`,
  `RERANKER_MODEL`, `RERANKER_DEVICE`, `RERANKER_TOP_N`.
- Note: `query()` (legacy LangChain chain) still uses the plain FAISS retriever;
  `query_with_grounding()` uses hybrid + rerank. Both share the same chat history.

## Phase 3 — Embedding Upgrade

- Switched the default embedding model from
  `sentence-transformers/all-mpnet-base-v2` to `BAAI/bge-m3`.
- Added `EMBEDDING_BATCH_SIZE`; wired it into HuggingFaceEmbeddings.
- Updated `.env.example` and README.

## Phase 4 — Evaluation Harness

- Added `EvalHarness` with precision@k, recall@k, and MRR for retrieval.
- Added `src/legal_assistant/evaluation/` package (implementation lives in
  `evaluation/eval_harness.py`); `services/eval_harness.py` re-exports it.

## Phase 5 — Query Understanding

- Added `QueryUnderstandingService` (`services/query_understanding.py`):
  normalization, synonym expansion, and intent detection.

## Phase 6 — Production Robustness

- Added `RateLimiter` token-bucket and wired it into `LegalAssistantApp.chat`.
- Removed unused imports / fixed lint across new modules.

## Migration Notes

### Embedding model index rebuild (required)

Changing the embedding model changes the vector dimension and the embedding
space. The existing FAISS index built with `all-mpnet-base-v2` is **incompatible**
with `BAAI/bge-m3` and must be rebuilt:

1. Set `EMBEDDING_MODEL=BAAI/bge-m3` (default now) and optionally
   `EMBEDDING_DEVICE`.
2. Delete/replace the contents of `vector_store/` (or start the app with a
   rebuild/rebuild-index option), or clear the index and re-ingest the PDFs.
3. Re-run ingestion so chunks are embedded with bge-m3 and the FAISS index is
   re-saved.

Embedding the same PDFs with the new model will produce different vectors; do
not mix old and new indices.

### Reranker download

`RERANKER_MODEL` downloads a HuggingFace cross-encoder on first use. If offline,
set `RERANKER_ENABLED=false` or provide a cached model.

### Index consistency

The vector store, reranker, and embedding model must match. After changing any
of these, rebuild the index.

## Testing

- All new services are covered; the suite runs offline and passes
  (46 tests before the evaluation harness; extend with retrieval/metric
  fixtures when the evaluation dataset is ready).
- Linting passes with ruff.

## Environment

| Variable | Default |
|----------|---------|
| `EMBEDDING_MODEL` | `BAAI/bge-m3` |
| `EMBEDDING_BATCH_SIZE` | `32` |
| `USE_HYBRID_RETRIEVAL` | `true` |
| `HYBRID_INITIAL_K` | `20` |
| `HYBRID_RRF_K` | `60` |
| `RERANKER_ENABLED` | `true` |
| `RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` |
| `RERANKER_TOP_N` | `5` |

## Cleanup — Post-Phase 6 (2026-12-24)

### Dependencies removed from manifests
- `pypdf`, `numpy`, `scipy`, `python-dotenv`, `python-multipart`,
  `huggingface-hub`.
- `pypdf` had no transitive consumer and no imports; it was removed from the
  lockfile. The other five remain installed transitively by scikit-learn,
  Gradio, sentence-transformers, and pydantic-settings.
- `uv.lock` regenerated; `uv sync` uninstalled `pypdf` and installed
  `rank-bm25`.

### Files removed
- Empty `src/legal_assistant/utils/` directory.
- Generated caches: `__pycache__/`, `.pytest_cache/`, `.ruff_cache/`.
- `services/eval_harness.py` redundant re-export (tests now import from
  `legal_assistant.evaluation`).

### Configuration/build fixes
- `Dockerfile`: Python 3.12 base (matches `requires-python >= 3.12`), removed
  unused Postgres/build packages, installs the project package, uses the
  `legal-assistant` entry point, and replaced the no-op healthcheck.
- `docker-compose.yml`: removed obsolete `version` key and commented-out Redis
  service; replaced no-op healthcheck.
- Added `.dockerignore`.

### Verification
- `uv lock --check` ✅, `uv build` (sdist + wheel) ✅, `ruff check` ✅,
  58 tests pass offline on Python 3.12 ✅, `compileall`/imports ✅,
  `docker compose config` ✅. Docker image build not run (Docker daemon
  unavailable).
- FAISS index rebuild still required after the BGE-M3 embedding change.

## Chat Model Update — gpt-oss-120b (2026-12-24)

- Switched the default `GROQ_MODEL` to `openai/gpt-oss-120b` (reasoning model).
- Bumped `groq` 0.13.0 → 1.7.0 to support `max_completion_tokens` and
  `reasoning_effort` (0.13.0 exposed neither).
- Added `GROQ_MAX_COMPLETION_TOKENS` (default 4096; reasoning tokens count
  toward the limit) and `GROQ_REASONING_EFFORT` (default `low`; gpt-oss
  supports low/medium/high).
- `GroqLLM` no longer swallows failures: API/parameter/auth errors raise
  `LLMError`. If content is empty (e.g. `finish_reason=length`), it retries
  once with `reasoning_effort=low` and double the completion budget, then
  raises a clear `LLMError`. Non-gpt-oss models omit `reasoning_effort`.
- `RAGChainService` now routes casual small-talk (greetings/thanks with no
  legal keyword) to a direct conversational answer, bypassing retrieval and
  citations. Legal queries still use hybrid retrieval + reranking + citations
  + the refusal path.
- No FAISS index rebuild is needed: embeddings are unchanged.

## Post-Upgrade Fixes — 2026-12-29

### Case-level similarity search
- Rewrote `services/case_search.py` around the structured `Case N:` headings in
  `data/pdfs/Legal Cases in Bangladesh.pdf`: 50 cases parsed with court, case
  number, date, category, and full text.
- Fixed two parser defects caught by tests: the heading regex could consume
  preceding newlines (shifting `content`), and the inline-artifact regex could
  delete a legitimate first case at the start of the document. Inline artifacts
  are now removed only when not at a line start.
- `CaseSearchResult.case_text` is the case body without the duplicated heading;
  metadata carries `title`, `court`, `case_reference`, `date`, `category`, and
  the index number. `CaseSearchService.from_text()` builds an index without the
  PDF for tests and offline use.
- `requirements.txt` now lists the same 14 direct dependencies as
  `pyproject.toml` (transitive pins removed).
- Ruff config moved under `[tool.ruff.lint]`, removing the deprecated
  top-level `select`/`ignore` warning.
- `GroqLLM` uses `max_tokens` for non-gpt-oss models and
  `max_completion_tokens` for gpt-oss; the chat-model test was updated.
- Added case-search tests (parsing, duplicates, artifacts, ranking, save/load,
  missing PDF). Suite: 79 passed offline; `ruff check` clean;
  `uv lock --check` clean.
- Docker image build still not run (Docker daemon unavailable); compose config
  validated. README Docker snippet updated to match the actual Dockerfile.
- Note: queries whose terms are absent from the case PDF (e.g. "bail") correctly
  return zero results; TF-IDF is lexical, not semantic.
