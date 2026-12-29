"""Hybrid retriever combining dense FAISS and sparse BM25 via RRF."""

import logging
from collections import defaultdict
from typing import Any

from rank_bm25 import BM25Okapi

from ..config.settings import settings
from ..core.exceptions import RetrievalError
from ..core.models import RetrievalResult
from ..services.vector_store import VectorStoreService

logger = logging.getLogger(__name__)


class HybridRetrieverService:
    """Hybrid retriever: dense (FAISS) + sparse (BM25) fused with RRF."""

    def __init__(self, vector_store_service: VectorStoreService):
        self.vector_store_service = vector_store_service
        self._docs: list[Any] = []
        self._bm25: BM25Okapi | None = None
        self._is_initialized = False

    def initialize(self) -> None:
        if self._is_initialized:
            return
        if not self.vector_store_service.is_initialized():
            raise RetrievalError("Vector store not initialized")

        vs = self.vector_store_service.vector_store
        if vs is None:
            raise RetrievalError("Vector store not initialized")
        docstore = vs.docstore
        index_to_docstore_id = vs.index_to_docstore_id

        self._docs = []
        for _idx, docstore_id in index_to_docstore_id.items():
            doc = docstore.search(docstore_id)
            if doc is not None:
                self._docs.append(doc)

        tokenized = [d.page_content.lower().split() for d in self._docs]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None
        self._is_initialized = True
        logger.info(f"Hybrid retriever initialized with {len(self._docs)} docs")

    def retrieve(
        self,
        query: str,
        initial_k: int | None = None,
        dense_weight: float | None = None,
        sparse_weight: float | None = None,
        rrf_k: int | None = None,
    ) -> list[RetrievalResult]:
        if not self._is_initialized:
            self.initialize()

        initial_k = initial_k or settings.HYBRID_INITIAL_K
        dense_weight = dense_weight if dense_weight is not None else settings.HYBRID_DENSE_WEIGHT
        sparse_weight = sparse_weight if sparse_weight is not None else settings.HYBRID_SPARSE_WEIGHT
        rrf_k = rrf_k or settings.HYBRID_RRF_K

        if not self._docs:
            return []

        # Dense retrieval
        vs = self.vector_store_service.vector_store
        if vs is None:
            raise RetrievalError("Vector store not initialized")
        dense_pairs = vs.similarity_search_with_score(
            query, k=initial_k
        )

        # Sparse retrieval
        tokenized_query = query.lower().split()
        bm25_scores = self._bm25.get_scores(tokenized_query) if self._bm25 else []
        sparse_indices = sorted(
            range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True
        )[:initial_k]

        # RRF fusion keyed by doc index
        rrf: dict[int, float] = defaultdict(float)
        # map dense result -> index in _docs
        content_to_indices: dict[str, list[int]] = defaultdict(list)
        for i, d in enumerate(self._docs):
            content_to_indices[d.page_content].append(i)

        dense_indices = []
        for doc, _score in dense_pairs:
            idxs = content_to_indices.get(doc.page_content, [])
            if idxs:
                dense_indices.append(idxs[0])

        for rank, idx in enumerate(dense_indices, start=1):
            rrf[idx] += dense_weight / (rrf_k + rank)
        for rank, idx in enumerate(sparse_indices, start=1):
            rrf[idx] += sparse_weight / (rrf_k + rank)

        sorted_indices = sorted(rrf.keys(), key=lambda i: rrf[i], reverse=True)

        results = []
        for idx in sorted_indices:
            doc = self._docs[idx]
            results.append(RetrievalResult(
                content=doc.page_content,
                metadata=dict(doc.metadata) if hasattr(doc, "metadata") else {},
                score=float(rrf[idx]),
                chunk_id=str(idx),
            ))
        return results

    @property
    def is_initialized(self) -> bool:
        return self._is_initialized

    @property
    def doc_count(self) -> int:
        return len(self._docs)
