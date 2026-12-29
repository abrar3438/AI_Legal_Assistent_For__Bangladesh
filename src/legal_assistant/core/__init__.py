"""Core module for AI Legal Assistant."""

from .exceptions import (
    AuthenticationError,
    CaseSearchError,
    ConfigurationError,
    EmbeddingError,
    LegalAssistantError,
    LLMError,
    PDFProcessingError,
    RetrievalError,
    SummarizationError,
    ValidationError,
    VectorStoreError,
)
from .models import (
    CaseSearchResult,
    ChatMessage,
    ChatResponse,
    DocumentChunk,
    HealthCheckResult,
    RetrievalResult,
    SummaryResult,
)

__all__ = [
    "LegalAssistantError",
    "ConfigurationError",
    "PDFProcessingError",
    "VectorStoreError",
    "EmbeddingError",
    "LLMError",
    "RetrievalError",
    "SummarizationError",
    "CaseSearchError",
    "ValidationError",
    "AuthenticationError",
    "DocumentChunk",
    "RetrievalResult",
    "ChatMessage",
    "ChatResponse",
    "SummaryResult",
    "CaseSearchResult",
    "HealthCheckResult",
]
