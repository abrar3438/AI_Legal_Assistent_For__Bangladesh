# AI Legal Assistant for Bangladesh

An AI-powered legal aid system that provides legal information, document summarization, and case similarity search for Bangladesh law using Retrieval-Augmented Generation (RAG).

## Features

- 🤖 **Legal Chatbot**: Ask questions about Bangladesh law and get accurate, cited answers
- 📄 **Document Summarizer**: Upload PDF legal documents and get AI-generated summaries
- ⚖️ **Case Similarity Search**: Find relevant legal precedents and similar cases
- 🔒 **Privacy-First**: All processing happens locally (except LLM API calls)
- 🌐 **Multi-language Ready**: Extensible architecture for Bangla support

## Technology Stack

- **LLM**: Groq (openai/gpt-oss-120b, reasoning model)
- **Embeddings**: BAAI/bge-m3
- **Vector Store**: FAISS
- **Framework**: LangChain 0.3
- **UI**: Gradio
- **PDF Processing**: PyMuPDF (fitz)
- **Configuration**: Pydantic Settings

## Quick Start

### Prerequisites

- Python 3.12+
- Groq API key (free at [console.groq.com](https://console.groq.com/keys))

### Installation

```bash
# Clone the repository
cd AI_Legal_Assistent_For__Bangladesh

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Or use uv with the committed lockfile (recommended)
uv sync

# Include dev dependencies (pytest, ruff, mypy, ...)
uv sync --extra dev

# Configure environment
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
```

### Running the Application

```bash
# Run via the installed entry point (recommended)
uv run legal-assistant

# Or run the module directly
PYTHONPATH=src python -m legal_assistant
```
```

The Gradio interface will be available at `http://localhost:7860`

## Project Structure

```
```
AI_Legal_Assistent_For__Bangladesh/
├── src/
│   └── legal_assistant/
│       ├── __init__.py
│       ├── __main__.py              # Entry point
│       ├── config/
│       │   └── settings.py          # Configuration management
│       ├── core/
│       │   ├── __init__.py
│       │   ├── exceptions.py        # Custom exceptions
│       │   └── models.py            # Data models
│       ├── services/
│       │   ├── __init__.py
│       │   ├── pdf_processor.py     # PDF text extraction
│       │   ├── text_splitter.py     # Token-based chunking
│       │   ├── embedding_service.py # Embedding management (bge-m3)
│       │   ├── vector_store.py      # FAISS operations
│       │   ├── llm_service.py       # Groq LLM wrapper
│       │   ├── rag_chain.py         # RAG conversational chain (grounding)
│       │   ├── hybrid_retriever.py  # BM25 + dense RRF fusion
│       │   ├── reranker.py          # Cross-encoder reranking
│       │   ├── query_understanding.py # Normalization/expansion/intent
│       │   ├── rate_limiter.py      # Token-bucket rate limiting
│       │   ├── summarization.py     # Document summarization
│       │   └── case_search.py       # TF-IDF case similarity (50 cases)
│       ├── evaluation/
│       │   ├── __init__.py
│       │   └── eval_harness.py      # EvalHarness metrics/results
│       ├── api/
│       │   └── app.py               # Main application orchestrator
│       └── ui/
│           └── gradio_app.py        # Gradio interface
├── tests/                           # (under src/legal_assistant/tests/)
├── data/
│   └── pdfs/                        # Legal documents (PDF)
├── vector_store/                    # FAISS index (generated)
├── logs/                            # Application logs
├── requirements.txt                 # Python dependencies (14 direct)
├── pyproject.toml                   # Project + tooling config
├── uv.lock                          # Locked dependency versions
├── .env.example                     # Environment template
├── .dockerignore
├── Dockerfile
├── docker-compose.yml
├── .gitignore
└── README.md
```

## Configuration

All settings can be configured via environment variables or `.env` file:

| Variable | Default | Description |
|----------|---------|-------------|
| `GROQ_API_KEY` | *required* | Groq API key |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | LLM model to use |
| `GROQ_MAX_COMPLETION_TOKENS` | `4096` | Max completion tokens (includes reasoning) |
| `GROQ_REASONING_EFFORT` | `low` | gpt-oss reasoning effort: low/medium/high |
| `GROQ_TEMPERATURE` | `0.3` | LLM temperature |
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | Embedding model |
| `EMBEDDING_BATCH_SIZE` | `32` | Embedding batch size |
| `CHUNK_SIZE` | `1000` | Token chunk size |
| `CHUNK_OVERLAP` | `200` | Token overlap between chunks |
| `RETRIEVAL_K` | `4` | Number of documents to retrieve |
| `USE_HYBRID_RETRIEVAL` | `true` | Enable BM25 + dense fusion |
| `HYBRID_INITIAL_K` | `20` | Candidates per retriever before RRF |
| `HYBRID_RRF_K` | `60` | RRF fusion constant |
| `RERANKER_ENABLED` | `true` | Enable cross-encoder reranking |
| `RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | Reranker model |
| `RERANKER_TOP_N` | `5` | Final documents after reranking |
| `RETRIEVAL_SCORE_THRESHOLD` | `0.3` | Minimum relevance score |
| `MIN_RELEVANT_CHUNKS` | `1` | Minimum chunks to avoid refusal |
| `GRADIO_PORT` | `7860` | Gradio server port |
| `GRADIO_SHARE` | `false` | Create public Gradio link |
| `LOG_LEVEL` | `INFO` | Logging level |

## Adding Legal Documents

Place PDF files in `data/pdfs/` directory. The application will automatically process them on first run or when you click "Rebuild Index" in the UI.

> Note: changing the embedding model (default `BAAI/bge-m3`) requires rebuilding the FAISS index — delete/replace `vector_store/` and re-ingest the PDFs. Mixing old and new indices is not supported.

Supported document types:
- Acts and Ordinances
- Case law and precedents
- Legal FAQs and guides
- Rules and regulations

## Architecture

### RAG Pipeline

1. **Document Ingestion**: PDFs → Text Extraction → Chunking
2. **Embedding**: Chunks → Vector Embeddings → FAISS Index
3. **Retrieval**: Query → Embedding → Similarity Search → Top-K Chunks
4. **Generation**: Context + Query → LLM → Cited Answer

### Services

- **PDFProcessor**: Extracts text from PDFs using PyMuPDF
- **TextSplitterService**: Token-aware chunking with tiktoken
- **EmbeddingService**: Manages HuggingFace embeddings (singleton)
- **VectorStoreService**: FAISS index creation, persistence, retrieval
- **LLMService**: Groq API wrapper with LangChain compatibility
- **RAGChainService**: Conversational retrieval chain with grounding/refusal
- **HybridRetrieverService**: BM25 (sparse) + FAISS (dense) fused via RRF
- **RerankerService**: Cross-encoder reranking of retrieved candidates
- **QueryUnderstandingService**: Normalization, synonym expansion, intent detection
- **EvalHarness**: Precision@k, recall@k, MRR evaluation
- **RateLimiter**: Per-client token-bucket rate limiting
- **SummarizationService**: Multi-chunk document summarization
- **CaseSearchService**: TF-IDF based legal case similarity (50 cases)

## Security Considerations

- API keys stored in environment variables only
- No sensitive data logged
- FAISS deserialization restricted to trusted sources
- Optional Gradio authentication support
- Input validation on all user inputs

## Testing

```bash
# Run tests (offline; no Groq API key required)
pytest src/legal_assistant/tests/

# With uv (recommended)
uv run --with pytest pytest -q

# Run with coverage
pytest --cov=src/legal_assistant src/legal_assistant/tests/
```

## Development

### Code Style

```bash
# Format code
black src/

# Lint
ruff check src/

# Type check
mypy src/
```

### Adding New Features

1. Create service in `services/`
2. Add data models in `core/models.py`
3. Integrate in `api/app.py`
4. Add UI components in `ui/gradio_app.py`
5. Update configuration in `config/settings.py`

## Deployment

### Docker (Recommended)

```dockerfile
FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY data/ ./data/
RUN pip install --no-cache-dir .

EXPOSE 7860
CMD ["legal-assistant"]
```

Pass `GROQ_API_KEY` at runtime (e.g. `-e GROQ_API_KEY=...` or via Compose
`environment:`); do not bake it into the image. The repository's `Dockerfile`
and `docker-compose.yml` are the canonical deployment definitions (non-root
user, healthcheck, persisted data volumes). Prefer
`docker compose up --build` over the snippet above.

### Production Considerations

- Use a process manager (systemd, supervisor)
- Set up reverse proxy (nginx)
- Enable HTTPS
- Configure log rotation
- Monitor resource usage
- Set up health checks

## Legal Disclaimer

⚠️ **This system provides legal information, not legal advice.**

- Always consult qualified legal professionals for official advice
- Information may not reflect the most recent legal changes
- The AI can make mistakes - verify critical information
- Use at your own risk

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests and linting
5. Submit a pull request

## License

MIT License - See LICENSE file for details.

## Acknowledgments

- Legal documents sourced from Bangladesh government publications
- Built with LangChain, Groq, and HuggingFace
- Inspired by the need for accessible legal information in Bangladesh