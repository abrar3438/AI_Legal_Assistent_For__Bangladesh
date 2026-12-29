"""Vector store service for managing FAISS index."""

import logging
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever

from ..config.settings import settings
from ..core.exceptions import VectorStoreError
from ..core.models import DocumentChunk, RetrievalResult
from ..services.embedding_service import get_embedding_service

logger = logging.getLogger(__name__)


class VectorStoreService:
    """Service for managing FAISS vector store."""

    def __init__(self, store_dir: Path | None = None):
        self.store_dir = store_dir or settings.VECTOR_STORE_DIR
        self.embedding_service = get_embedding_service()
        self._vector_store: FAISS | None = None
        self._retriever: VectorStoreRetriever | None = None

    def create_from_documents(self, documents: list[DocumentChunk]) -> FAISS:
        """Create a new vector store from documents."""
        try:
            langchain_docs = [
                Document(page_content=doc.content, metadata=doc.metadata)
                for doc in documents
            ]

            self._vector_store = FAISS.from_documents(
                documents=langchain_docs,
                embedding=self.embedding_service.embeddings,
            )

            logger.info(f"Created vector store with {len(documents)} documents")
            return self._vector_store

        except Exception as e:
            logger.error(f"Failed to create vector store: {e}")
            raise VectorStoreError(f"Failed to create vector store: {e}") from e

    def save(self, path: Path | None = None) -> None:
        """Save the vector store to disk."""
        if self._vector_store is None:
            raise VectorStoreError("No vector store to save")

        save_path = path or self.store_dir
        save_path.mkdir(parents=True, exist_ok=True)

        try:
            self._vector_store.save_local(str(save_path))
            logger.info(f"Saved vector store to {save_path}")
        except Exception as e:
            logger.error(f"Failed to save vector store: {e}")
            raise VectorStoreError(f"Failed to save vector store: {e}") from e

    def load(self, path: Path | None = None) -> FAISS:
        """Load the vector store from disk."""
        load_path = path or self.store_dir

        if not load_path.exists():
            raise VectorStoreError(f"Vector store not found at {load_path}")

        try:
            self._vector_store = FAISS.load_local(
                str(load_path),
                self.embedding_service.embeddings,
                allow_dangerous_deserialization=True,
            )
            logger.info(f"Loaded vector store from {load_path}")
            return self._vector_store
        except Exception as e:
            logger.error(f"Failed to load vector store: {e}")
            raise VectorStoreError(f"Failed to load vector store: {e}") from e

    def get_retriever(
        self,
        search_type: str | None = None,
        k: int | None = None,
    ) -> VectorStoreRetriever:
        """Get a retriever for the vector store."""
        if self._vector_store is None:
            raise VectorStoreError("Vector store not initialized")

        search_type = search_type or settings.RETRIEVAL_SEARCH_TYPE
        k = k or settings.RETRIEVAL_K

        self._retriever = self._vector_store.as_retriever(
            search_type=search_type,
            search_kwargs={"k": k},
        )
        return self._retriever

    def similarity_search(
        self,
        query: str,
        k: int | None = None,
    ) -> list[RetrievalResult]:
        """Perform similarity search."""
        if self._vector_store is None:
            raise VectorStoreError("Vector store not initialized")

        k = k or settings.RETRIEVAL_K

        try:
            results = self._vector_store.similarity_search_with_score(query, k=k)
            return [
                RetrievalResult(
                    content=doc.page_content,
                    metadata=doc.metadata,
                    score=float(score),
                )
                for doc, score in results
            ]
        except Exception as e:
            logger.error(f"Similarity search failed: {e}")
            raise VectorStoreError(f"Similarity search failed: {e}") from e

    @property
    def vector_store(self) -> FAISS | None:
        """Get the vector store instance."""
        return self._vector_store

    @property
    def retriever(self) -> VectorStoreRetriever | None:
        """Get the retriever instance."""
        return self._retriever

    def is_initialized(self) -> bool:
        """Check if vector store is initialized."""
        return self._vector_store is not None
