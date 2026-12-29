"""Custom exceptions for the AI Legal Assistant."""

from typing import Any


class LegalAssistantError(Exception):
    """Base exception for all legal assistant errors."""

    def __init__(
        self,
        message: str,
        error_code: str = "LEGAL_ASSISTANT_ERROR",
        details: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.details = details or {}

    def __str__(self) -> str:
        return f"[{self.error_code}] {self.message}"


class ConfigurationError(LegalAssistantError):
    """Raised when configuration is invalid or missing."""

    def __init__(self, message: str, details: dict[str, Any] | None = None):
        super().__init__(message, "CONFIGURATION_ERROR", details)


class PDFProcessingError(LegalAssistantError):
    """Raised when PDF processing fails."""

    def __init__(self, message: str, details: dict[str, Any] | None = None):
        super().__init__(message, "PDF_PROCESSING_ERROR", details)


class VectorStoreError(LegalAssistantError):
    """Raised when vector store operations fail."""

    def __init__(self, message: str, details: dict[str, Any] | None = None):
        super().__init__(message, "VECTOR_STORE_ERROR", details)


class EmbeddingError(LegalAssistantError):
    """Raised when embedding generation fails."""

    def __init__(self, message: str, details: dict[str, Any] | None = None):
        super().__init__(message, "EMBEDDING_ERROR", details)


class LLMError(LegalAssistantError):
    """Raised when LLM operations fail."""

    def __init__(self, message: str, details: dict[str, Any] | None = None):
        super().__init__(message, "LLM_ERROR", details)


class RetrievalError(LegalAssistantError):
    """Raised when document retrieval fails."""

    def __init__(self, message: str, details: dict[str, Any] | None = None):
        super().__init__(message, "RETRIEVAL_ERROR", details)


class SummarizationError(LegalAssistantError):
    """Raised when document summarization fails."""

    def __init__(self, message: str, details: dict[str, Any] | None = None):
        super().__init__(message, "SUMMARIZATION_ERROR", details)


class CaseSearchError(LegalAssistantError):
    """Raised when case similarity search fails."""

    def __init__(self, message: str, details: dict[str, Any] | None = None):
        super().__init__(message, "CASE_SEARCH_ERROR", details)


class ValidationError(LegalAssistantError):
    """Raised when input validation fails."""

    def __init__(self, message: str, details: dict[str, Any] | None = None):
        super().__init__(message, "VALIDATION_ERROR", details)


class AuthenticationError(LegalAssistantError):
    """Raised when authentication fails."""

    def __init__(self, message: str, details: dict[str, Any] | None = None):
        super().__init__(message, "AUTHENTICATION_ERROR", details)
