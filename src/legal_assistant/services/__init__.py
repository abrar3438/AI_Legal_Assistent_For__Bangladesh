"""Services module for AI Legal Assistant."""

from ..evaluation import EvalHarness
from .case_search import CaseSearchService
from .embedding_service import EmbeddingService, get_embedding_service
from .hybrid_retriever import HybridRetrieverService
from .llm_service import GroqLLM, LLMService
from .pdf_processor import PDFProcessor
from .query_understanding import QueryUnderstandingService
from .rag_chain import RAGChainService
from .rate_limiter import RateLimiter
from .reranker import RerankerService
from .summarization import SummarizationService
from .text_splitter import TextSplitterService
from .vector_store import VectorStoreService

__all__ = [
    "PDFProcessor",
    "QueryUnderstandingService",
    "RateLimiter",
    "TextSplitterService",
    "EmbeddingService",
    "get_embedding_service",
    "VectorStoreService",
    "LLMService",
    "GroqLLM",
    "RAGChainService",
    "SummarizationService",
    "CaseSearchService",
    "EvalHarness",
    "HybridRetrieverService",
    "RerankerService",
]
