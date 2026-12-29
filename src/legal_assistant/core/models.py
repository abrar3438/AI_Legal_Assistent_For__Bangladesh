"""Data models for the AI Legal Assistant."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from uuid import uuid4


@dataclass
class DocumentChunk:
    """Represents a chunk of text from a document."""

    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    chunk_id: str = field(default_factory=lambda: str(uuid4()))

    def __post_init__(self):
        if "source" not in self.metadata:
            self.metadata["source"] = "unknown"
        if "chunk_index" not in self.metadata:
            self.metadata["chunk_index"] = 0


@dataclass
class RetrievalResult:
    """Result from document retrieval."""

    content: str
    metadata: dict[str, Any]
    score: float
    chunk_id: str | None = None


@dataclass
class Citation:
    """Represents a legal citation extracted from source documents."""

    act_name: str | None = None
    section_number: str | None = None
    page_number: int | None = None
    source_file: str | None = None
    chunk_index: int | None = None

    def to_string(self) -> str:
        """Format citation as a human-readable string."""
        parts = []
        if self.act_name:
            parts.append(self.act_name)
        if self.section_number:
            parts.append(f"Section {self.section_number}")
        if self.page_number:
            parts.append(f"p. {self.page_number}")
        if self.source_file:
            parts.append(f"({self.source_file})")
        return ", ".join(parts) if parts else "Unknown source"


@dataclass
class ChunkRef:
    """Reference to a retrieved chunk with its metadata."""

    chunk_id: str
    content: str
    metadata: dict[str, Any]
    score: float
    citation: Citation | None = None


@dataclass
class RAGAnswer:
    """Structured answer from RAG chain with citations."""

    answer: str
    citations: list[Citation] = field(default_factory=list)
    sources: list[ChunkRef] = field(default_factory=list)
    refusal: bool = False
    refusal_message: str | None = None


@dataclass
class ChatMessage:
    """Represents a chat message."""

    role: str  # "user" or "assistant"
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ChatResponse:
    """Response from the chat system."""

    answer: str
    source_documents: list[RetrievalResult] = field(default_factory=list)
    conversation_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SummaryResult:
    """Result from document summarization."""

    summary: str
    source_document: str
    chunk_count: int
    token_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CaseSearchResult:
    """Result from case similarity search."""

    case_text: str
    source: str
    similarity_score: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class HealthCheckResult:
    """Health check result for system components."""

    component: str
    status: str  # "healthy", "degraded", "unhealthy"
    message: str
    timestamp: datetime = field(default_factory=datetime.now)
    details: dict[str, Any] = field(default_factory=dict)
