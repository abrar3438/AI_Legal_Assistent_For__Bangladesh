"""Reranker service wrapping a cross-encoder."""

import logging

from ..config.settings import settings
from ..core.models import RetrievalResult

logger = logging.getLogger(__name__)


class RerankerService:
    """Rerank retrieved documents using a cross-encoder."""

    def __init__(self):
        self._model = None
        self._loaded = False

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not settings.RERANKER_ENABLED:
            return
        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(
                settings.RERANKER_MODEL, device=settings.RERANKER_DEVICE
            )
            logger.info(f"Loaded reranker model: {settings.RERANKER_MODEL}")
        except Exception as e:
            logger.warning(f"Failed to load reranker: {e}; disabling")
            self._model = None

    def rerank(
        self, query: str, docs: list[RetrievalResult], top_n: int | None = None
    ) -> list[RetrievalResult]:
        self._load()
        top_n = top_n or settings.RERANKER_TOP_N
        if not docs:
            return []
        if not settings.RERANKER_ENABLED or self._model is None:
            return docs[:top_n]

        try:
            pairs = [(query, d.content) for d in docs]
            scores = self._model.predict(pairs)
            for d, s in zip(docs, scores, strict=False):
                d.score = float(s)
            ordered = sorted(docs, key=lambda d: d.score, reverse=True)
            return ordered[:top_n]
        except Exception as e:
            logger.warning(f"Reranking failed: {e}; returning original order")
            return docs[:top_n]
