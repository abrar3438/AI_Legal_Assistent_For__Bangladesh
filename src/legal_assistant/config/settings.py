"""Configuration management for AI Legal Assistant."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Project paths
    PROJECT_ROOT: Path = Path(__file__).parent.parent.parent.parent
    DATA_DIR: Path = PROJECT_ROOT / "data"
    PDF_DIR: Path = DATA_DIR / "pdfs"
    VECTOR_STORE_DIR: Path = PROJECT_ROOT / "vector_store"
    LOGS_DIR: Path = PROJECT_ROOT / "logs"

    # Groq API
    GROQ_API_KEY: str | None = Field(default=None, validation_alias="GROQ_API_KEY")
    GROQ_MODEL: str = "openai/gpt-oss-120b"
    GROQ_MAX_COMPLETION_TOKENS: int = 4096
    GROQ_REASONING_EFFORT: str = "low"
    GROQ_TEMPERATURE: float = 0.3

    # Embedding model
    EMBEDDING_MODEL: str = "BAAI/bge-m3"
    EMBEDDING_DEVICE: str = "cpu"
    EMBEDDING_NORMALIZE: bool = True
    EMBEDDING_BATCH_SIZE: int = 32
    EMBEDDING_QUERY_PREFIX: str = "Represent this sentence for searching relevant passages: "

    # Text splitting
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200

    # Retrieval
    RETRIEVAL_K: int = 4
    RETRIEVAL_SEARCH_TYPE: str = "similarity"

    # Conversation memory
    MEMORY_MAX_TOKENS: int = 2000

    # PDF Processing
    PDF_MAX_TOKENS_FOR_SUMMARY: int = 6000
    PDF_MAX_CHUNKS_FOR_SUMMARY: int = 10

    # Case search
    CASE_PDF_NAME: str = "Legal Cases in Bangladesh.pdf"
    TFIDF_MAX_FEATURES: int = 5000
    TFIDF_NGRAM_RANGE: tuple = (1, 2)
    TFIDF_MIN_DF: int = 2
    TFIDF_MAX_DF: float = 0.8

    # Phase 1: Retrieval quality & grounding
    RETRIEVAL_SCORE_THRESHOLD: float = 0.3
    MIN_RELEVANT_CHUNKS: int = 1
    REFUSAL_MESSAGE: str = "I could not find this in the available legal documents. Please consult a licensed lawyer."
    ENABLE_CITATIONS: bool = True

    # Phase 2: Hybrid retrieval + Reranking
    USE_HYBRID_RETRIEVAL: bool = True
    HYBRID_INITIAL_K: int = 10  # Number of docs to retrieve from each retriever before RRF
    HYBRID_RRF_K: int = 60  # RRF constant (default 60)
    HYBRID_DENSE_WEIGHT: float = 1.0  # Weight for dense retriever in RRF
    HYBRID_SPARSE_WEIGHT: float = 1.0  # Weight for sparse retriever in RRF

    RERANKER_ENABLED: bool = True
    RERANKER_MODEL: str = "BAAI/bge-reranker-v2-m3"
    RERANKER_DEVICE: str = "cpu"
    RERANKER_TOP_N: int = 5  # Final number of docs after reranking

    # Gradio UI
    GRADIO_HOST: str = "0.0.0.0"
    GRADIO_PORT: int = 7860
    GRADIO_SHARE: bool = False
    GRADIO_DEBUG: bool = False
    GRADIO_AUTH: str | None = None  # Format: "username:password"

    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True
        extra = "ignore"


settings = Settings()

# Ensure directories exist
settings.PDF_DIR.mkdir(parents=True, exist_ok=True)
settings.VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
settings.LOGS_DIR.mkdir(parents=True, exist_ok=True)
