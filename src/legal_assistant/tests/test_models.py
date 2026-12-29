"""Unit tests for core models."""

from datetime import datetime

from legal_assistant.core.models import (
    CaseSearchResult,
    ChatMessage,
    ChatResponse,
    ChunkRef,
    Citation,
    DocumentChunk,
    HealthCheckResult,
    RAGAnswer,
    RetrievalResult,
    SummaryResult,
)


class TestDocumentChunk:
    """Tests for DocumentChunk model."""

    def test_create_minimal(self):
        chunk = DocumentChunk(content="Test content")
        assert chunk.content == "Test content"
        assert chunk.chunk_id is not None
        assert chunk.metadata == {"source": "unknown", "chunk_index": 0}

    def test_create_with_metadata(self):
        chunk = DocumentChunk(
            content="Test content",
            metadata={"source": "test.pdf", "page": 1},
        )
        assert chunk.metadata["source"] == "test.pdf"
        assert chunk.metadata["page"] == 1
        assert chunk.metadata["chunk_index"] == 0

    def test_metadata_defaults(self):
        chunk = DocumentChunk(content="Test")
        assert "source" in chunk.metadata
        assert "chunk_index" in chunk.metadata


class TestRetrievalResult:
    """Tests for RetrievalResult model."""

    def test_create(self):
        result = RetrievalResult(
            content="Test content",
            metadata={"source": "test.pdf"},
            score=0.95,
        )
        assert result.content == "Test content"
        assert result.score == 0.95
        assert result.chunk_id is None


class TestCitation:
    """Tests for Citation model."""

    def test_create_minimal(self):
        citation = Citation()
        assert citation.act_name is None
        assert citation.section_number is None
        assert citation.page_number is None
        assert citation.source_file is None
        assert citation.chunk_index is None

    def test_create_full(self):
        citation = Citation(
            act_name="Digital Security Act",
            section_number="32",
            page_number=15,
            source_file="Digital Security Act of Bangladesh.pdf",
            chunk_index=3,
        )
        assert citation.act_name == "Digital Security Act"
        assert citation.section_number == "32"
        assert citation.page_number == 15
        assert citation.source_file == "Digital Security Act of Bangladesh.pdf"
        assert citation.chunk_index == 3

    def test_to_string_full(self):
        citation = Citation(
            act_name="Digital Security Act",
            section_number="32",
            page_number=15,
            source_file="Digital Security Act of Bangladesh.pdf",
        )
        result = citation.to_string()
        assert "Digital Security Act" in result
        assert "Section 32" in result
        assert "p. 15" in result
        assert "Digital Security Act of Bangladesh.pdf" in result

    def test_to_string_partial(self):
        citation = Citation(act_name="Test Act")
        result = citation.to_string()
        assert result == "Test Act"

    def test_to_string_empty(self):
        citation = Citation()
        result = citation.to_string()
        assert result == "Unknown source"


class TestChunkRef:
    """Tests for ChunkRef model."""

    def test_create(self):
        citation = Citation(act_name="Test Act", section_number="5")
        chunk_ref = ChunkRef(
            chunk_id="test-123",
            content="Test content",
            metadata={"source": "test.pdf"},
            score=0.9,
            citation=citation,
        )
        assert chunk_ref.chunk_id == "test-123"
        assert chunk_ref.content == "Test content"
        assert chunk_ref.score == 0.9
        assert chunk_ref.citation == citation


class TestRAGAnswer:
    """Tests for RAGAnswer model."""

    def test_create_minimal(self):
        answer = RAGAnswer(answer="Test answer")
        assert answer.answer == "Test answer"
        assert answer.citations == []
        assert answer.sources == []
        assert answer.refusal is False
        assert answer.refusal_message is None

    def test_create_with_citations(self):
        citation = Citation(act_name="Test Act", section_number="5")
        chunk_ref = ChunkRef(
            chunk_id="test-123",
            content="Test content",
            metadata={"source": "test.pdf"},
            score=0.9,
            citation=citation,
        )
        answer = RAGAnswer(
            answer="Test answer",
            citations=[citation],
            sources=[chunk_ref],
        )
        assert len(answer.citations) == 1
        assert len(answer.sources) == 1
        assert answer.refusal is False

    def test_create_refusal(self):
        answer = RAGAnswer(
            answer="",
            refusal=True,
            refusal_message="Custom refusal message",
        )
        assert answer.refusal is True
        assert answer.refusal_message == "Custom refusal message"


class TestChatMessage:
    """Tests for ChatMessage model."""

    def test_create_user_message(self):
        msg = ChatMessage(role="user", content="Hello")
        assert msg.role == "user"
        assert msg.content == "Hello"
        assert isinstance(msg.timestamp, datetime)

    def test_create_assistant_message(self):
        msg = ChatMessage(role="assistant", content="Hi there")
        assert msg.role == "assistant"


class TestChatResponse:
    """Tests for ChatResponse model."""

    def test_create_minimal(self):
        response = ChatResponse(answer="Test answer")
        assert response.answer == "Test answer"
        assert response.source_documents == []
        assert response.conversation_id is None

    def test_create_with_sources(self):
        source = RetrievalResult(
            content="Source text",
            metadata={"source": "test.pdf"},
            score=0.9,
        )
        response = ChatResponse(
            answer="Test answer",
            source_documents=[source],
        )
        assert len(response.source_documents) == 1


class TestSummaryResult:
    """Tests for SummaryResult model."""

    def test_create(self):
        result = SummaryResult(
            summary="Test summary",
            source_document="test.pdf",
            chunk_count=5,
            token_count=1000,
        )
        assert result.summary == "Test summary"
        assert result.chunk_count == 5
        assert result.token_count == 1000


class TestCaseSearchResult:
    """Tests for CaseSearchResult model."""

    def test_create(self):
        result = CaseSearchResult(
            case_text="Case text",
            source="cases.pdf",
            similarity_score=0.85,
        )
        assert result.case_text == "Case text"
        assert result.similarity_score == 0.85


class TestHealthCheckResult:
    """Tests for HealthCheckResult model."""

    def test_create(self):
        result = HealthCheckResult(
            component="test",
            status="healthy",
            message="All good",
        )
        assert result.component == "test"
        assert result.status == "healthy"
        assert isinstance(result.timestamp, datetime)
