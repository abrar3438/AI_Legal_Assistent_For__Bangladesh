"""Tests for Phase 2-6 new services."""

from unittest.mock import MagicMock

import pytest

from legal_assistant.config.settings import settings
from legal_assistant.core.models import RetrievalResult
from legal_assistant.evaluation import EvalHarness
from legal_assistant.services.hybrid_retriever import HybridRetrieverService
from legal_assistant.services.query_understanding import QueryUnderstandingService
from legal_assistant.services.rate_limiter import RateLimiter
from legal_assistant.services.reranker import RerankerService


class _FakeDocStore:
    def __init__(self, docs):
        self._docs = docs

    def search(self, docstore_id):
        return self._docs[int(docstore_id)]


class _FakeVectorStore:
    def __init__(self, docs):
        self.docstore = _FakeDocStore(docs)
        self.index_to_docstore_id = {str(i): str(i) for i in range(len(docs))}
        self.docs = docs

    def similarity_search_with_score(self, query, k=4):
        # Return first k docs with a fixed score
        return [(d, 0.1) for d in self.docs[:k]]


class _FakeVectorStoreService:
    def __init__(self, docs):
        self.vector_store = _FakeVectorStore(docs)

    def is_initialized(self):
        return True


class TestHybridRetrieverService:
    def _make(self):
        docs = [
            MagicMock(page_content="the quick brown fox", metadata={"source": "a.pdf"}),
            MagicMock(page_content="lazy dog jumps", metadata={"source": "b.pdf"}),
        ]
        for d in docs:
            d.page_content = d.page_content
        return HybridRetrieverService(_FakeVectorStoreService(docs))

    def test_initialize_and_retrieve(self):
        r = self._make()
        assert r.initialize() is None
        assert r.doc_count == 2
        results = r.retrieve("quick fox")
        assert len(results) >= 1
        assert all(isinstance(x, RetrievalResult) for x in results)

    def test_retrieve_empty_index(self):
        r = HybridRetrieverService(_FakeVectorStoreService([]))
        r.initialize()
        assert r.retrieve("anything") == []


class TestRerankerService:
    def test_disabled_returns_truncated(self, monkeypatch):
        r = RerankerService()
        monkeypatch.setattr(settings, "RERANKER_ENABLED", False)
        docs = [
            RetrievalResult(content="a", metadata={}, score=0.1),
            RetrievalResult(content="b", metadata={}, score=0.2),
        ]
        out = r.rerank("q", docs, top_n=1)
        assert len(out) == 1

    def test_empty_docs(self, monkeypatch):
        r = RerankerService()
        monkeypatch.setattr(settings, "RERANKER_ENABLED", False)
        assert r.rerank("q", []) == []


class TestQueryUnderstandingService:
    def test_normalize(self):
        q = QueryUnderstandingService()
        assert q.normalize("  Hello   World  ") == "hello world"

    def test_expand(self):
        q = QueryUnderstandingService()
        variants = q.expand("fir filed")
        assert any("first information report" in v for v in variants)

    def test_intent_definition(self):
        q = QueryUnderstandingService()
        assert q.detect_intent("What is bail?") == "definition"

    def test_rewrite(self):
        q = QueryUnderstandingService()
        assert q.rewrite("  what is bail") == "What is bail"


class TestRateLimiter:
    def test_allows_within_limit(self):
        rl = RateLimiter(rate=2, per_seconds=60)
        assert rl.allow("k", now=0.0) is True
        assert rl.allow("k", now=0.0) is True
        assert rl.allow("k", now=0.0) is False

    def test_refill(self):
        rl = RateLimiter(rate=1, per_seconds=60)
        assert rl.allow("k", now=0.0) is True
        assert rl.allow("k", now=0.0) is False
        assert rl.allow("k", now=61.0) is True


class TestEvalHarness:
    def test_precision_recall_mrr(self):
        e = EvalHarness()
        retrieved = ["a", "b", "c"]
        relevant = {"a", "c"}
        assert e.precision_at_k(retrieved, relevant, 3) == pytest.approx(2 / 3)
        assert e.recall_at_k(retrieved, relevant, 3) == pytest.approx(1.0)
        assert e.mrr(retrieved, relevant) == pytest.approx(1.0)

    def test_run_with_mock_retriever(self):
        class Retriever:
            def __init__(self):
                self.calls = []

            def retrieve(self, query):
                self.calls.append(query)
                return [
                    RetrievalResult(content="x", metadata={}, score=0.5, chunk_id="a"),
                    RetrievalResult(content="y", metadata={}, score=0.4, chunk_id="b"),
                ]

        e = EvalHarness(Retriever())
        result = e.run([{"query": "q1", "relevant": ["a", "b"]}])
        assert result["num_cases"] == 1
        assert result["mean_recall_at_k"] == pytest.approx(1.0)
