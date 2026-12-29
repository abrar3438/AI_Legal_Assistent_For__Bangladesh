"""Embedding service for generating vector embeddings."""

import logging
from typing import Optional

from langchain_huggingface import HuggingFaceEmbeddings

from ..config.settings import settings
from ..core.exceptions import EmbeddingError

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Service for managing text embeddings."""

    _instance: Optional["EmbeddingService"] = None
    _embeddings: HuggingFaceEmbeddings | None = None

    def __new__(cls) -> "EmbeddingService":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if self._embeddings is None:
            self._initialize_embeddings()

    def _initialize_embeddings(self) -> None:
        """Initialize the embedding model."""
        try:
            self._embeddings = HuggingFaceEmbeddings(
                model_name=settings.EMBEDDING_MODEL,
                model_kwargs={"device": settings.EMBEDDING_DEVICE},
                encode_kwargs={
                    "normalize_embeddings": settings.EMBEDDING_NORMALIZE,
                    "batch_size": settings.EMBEDDING_BATCH_SIZE,
                },
            )
            logger.info(f"Initialized embedding model: {settings.EMBEDDING_MODEL}")
        except Exception as e:
            logger.error(f"Failed to initialize embeddings: {e}")
            raise EmbeddingError(f"Failed to initialize embedding model: {e}") from e

    @property
    def embeddings(self) -> HuggingFaceEmbeddings:
        """Get the embeddings instance."""
        if self._embeddings is None:
            self._initialize_embeddings()
        assert self._embeddings is not None
        return self._embeddings

    def embed_query(self, text: str) -> list[float]:
        """Generate embedding for a query."""
        try:
            return self.embeddings.embed_query(text)
        except Exception as e:
            logger.error(f"Failed to embed query: {e}")
            raise EmbeddingError(f"Failed to embed query: {e}") from e

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple documents."""
        try:
            return self.embeddings.embed_documents(texts)
        except Exception as e:
            logger.error(f"Failed to embed documents: {e}")
            raise EmbeddingError(f"Failed to embed documents: {e}") from e

    def get_embedding_dimension(self) -> int:
        """Get the embedding dimension."""
        # Test with a simple query
        test_embedding = self.embed_query("test")
        return len(test_embedding)


def get_embedding_service() -> EmbeddingService:
    """Get the singleton embedding service instance."""
    return EmbeddingService()
