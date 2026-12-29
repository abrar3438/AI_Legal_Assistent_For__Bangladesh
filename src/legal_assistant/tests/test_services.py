"""Unit tests for services."""

from unittest.mock import MagicMock, patch

import pytest

from legal_assistant.core.exceptions import PDFProcessingError, ValidationError
from legal_assistant.core.models import ChunkRef, Citation, RAGAnswer, RetrievalResult
from legal_assistant.services.pdf_processor import PDFProcessor
from legal_assistant.services.text_splitter import TextSplitterService


class TestTextSplitterService:
    """Tests for TextSplitterService."""

    def test_initialization(self):
        splitter = TextSplitterService(chunk_size=100, chunk_overlap=20)
        assert splitter.chunk_size == 100
        assert splitter.chunk_overlap == 20
        assert splitter.encoder is not None

    def test_count_tokens(self):
        splitter = TextSplitterService()
        text = "This is a test sentence."
        tokens = splitter.count_tokens(text)
        assert tokens > 0
        assert isinstance(tokens, int)

    def test_truncate_to_tokens(self):
        splitter = TextSplitterService()
        text = "This is a test sentence with many words." * 10
        truncated = splitter.truncate_to_tokens(text, 50)
        assert splitter.count_tokens(truncated) <= 50

    def test_split_text(self):
        splitter = TextSplitterService(chunk_size=50, chunk_overlap=10)
        text = "This is a test. " * 20  # Long enough to split
        chunks = splitter.split_text(text, metadata={"source": "test.txt"})

        assert len(chunks) > 1
        for chunk in chunks:
            assert chunk.content
            assert chunk.metadata["source"] == "test.txt"

    def test_split_empty_text_raises(self):
        splitter = TextSplitterService()
        with pytest.raises(ValidationError):
            splitter.split_text("")

    def test_split_whitespace_only_raises(self):
        splitter = TextSplitterService()
        with pytest.raises(ValidationError):
            splitter.split_text("   \n\t  ")

    def test_structure_aware_splitting(self):
        """Test that legal structure is detected and used for splitting."""
        splitter = TextSplitterService(chunk_size=30, chunk_overlap=5)
        # Text with legal section markers
        text = "Section 1. This is the first section.\n\nSection 2. This is the second section.\n\nSection 3. This is the third section."
        chunks = splitter.split_text(text, metadata={"source": "test.txt"})

        # Should detect structure and split on section boundaries
        assert len(chunks) >= 2  # At least some splitting occurred
        # Check that section numbers are extracted
        section_numbers = [c.metadata.get("section_number") for c in chunks]
        assert any(s is not None for s in section_numbers)

    def test_fallback_splitting_no_structure(self):
        """Test fallback to regular splitting when no legal structure."""
        splitter = TextSplitterService(chunk_size=30, chunk_overlap=5)
        text = "This is a regular paragraph without legal markers. " * 5
        chunks = splitter.split_text(text, metadata={"source": "test.txt"})

        assert len(chunks) > 1
        # No section numbers should be extracted
        section_numbers = [c.metadata.get("section_number") for c in chunks]
        assert all(s is None for s in section_numbers)

    def test_chunk_index_assignment(self):
        """Test that chunk_index is properly assigned."""
        splitter = TextSplitterService(chunk_size=30, chunk_overlap=5)
        text = "Sentence one. Sentence two. Sentence three. Sentence four."
        chunks = splitter.split_text(text, metadata={"source": "test.txt"})

        for i, chunk in enumerate(chunks):
            assert chunk.metadata["chunk_index"] == i


class TestPDFProcessor:
    """Tests for PDFProcessor."""

    def test_initialization_with_default_path(self):
        processor = PDFProcessor()
        assert processor.pdf_dir is not None

    def test_initialization_with_custom_path(self, tmp_path):
        processor = PDFProcessor(pdf_dir=tmp_path)
        assert processor.pdf_dir == tmp_path

    def test_validate_directory_missing(self, tmp_path):
        missing_dir = tmp_path / "missing"
        with pytest.raises(ValidationError):
            PDFProcessor(pdf_dir=missing_dir)

    def test_validate_directory_not_a_dir(self, tmp_path):
        file_path = tmp_path / "file.txt"
        file_path.write_text("test")
        with pytest.raises(ValidationError):
            PDFProcessor(pdf_dir=file_path)

    @patch("legal_assistant.services.pdf_processor.fitz.open")
    def test_extract_text(self, mock_fitz_open, tmp_path):
        # Create a mock PDF file
        pdf_path = tmp_path / "test.pdf"
        pdf_path.touch()

        # Mock fitz document
        mock_doc = MagicMock()
        mock_page = MagicMock()
        mock_page.get_text.return_value = "Test page content"
        mock_doc.__iter__.return_value = [mock_page]
        mock_doc.__enter__.return_value = mock_doc
        mock_doc.__exit__.return_value = None
        mock_fitz_open.return_value = mock_doc

        processor = PDFProcessor(pdf_dir=tmp_path)
        text = processor.extract_text(pdf_path)

        assert text == "Test page content"
        mock_fitz_open.assert_called_once_with(pdf_path)

    @patch("legal_assistant.services.pdf_processor.fitz.open")
    def test_extract_text_empty(self, mock_fitz_open, tmp_path):
        pdf_path = tmp_path / "test.pdf"
        pdf_path.touch()

        mock_doc = MagicMock()
        mock_page = MagicMock()
        mock_page.get_text.return_value = ""
        mock_doc.__iter__.return_value = [mock_page]
        mock_fitz_open.return_value = mock_doc

        processor = PDFProcessor(pdf_dir=tmp_path)
        text = processor.extract_text(pdf_path)

        assert text == ""

    def test_extract_text_file_not_found(self, tmp_path):
        processor = PDFProcessor(pdf_dir=tmp_path)
        with pytest.raises(PDFProcessingError):
            processor.extract_text(tmp_path / "nonexistent.pdf")

    def test_get_pdf_files(self, tmp_path):
        # Create test PDF files
        (tmp_path / "doc1.pdf").touch()
        (tmp_path / "doc2.pdf").touch()
        (tmp_path / "not_pdf.txt").touch()

        processor = PDFProcessor(pdf_dir=tmp_path)
        pdf_files = processor.get_pdf_files()

        assert len(pdf_files) == 2
        assert all(f.suffix == ".pdf" for f in pdf_files)

    @patch("legal_assistant.services.pdf_processor.fitz.open")
    def test_extract_text_with_pages(self, mock_fitz_open, tmp_path):
        """Test extracting text with page numbers."""
        pdf_path = tmp_path / "test.pdf"
        pdf_path.touch()

        # Mock fitz document with multiple pages
        mock_doc = MagicMock()
        mock_page1 = MagicMock()
        mock_page1.get_text.return_value = "Page 1 content"
        mock_page2 = MagicMock()
        mock_page2.get_text.return_value = "Page 2 content"
        mock_doc.__iter__.return_value = [mock_page1, mock_page2]
        mock_doc.__enter__.return_value = mock_doc
        mock_doc.__exit__.return_value = None
        mock_fitz_open.return_value = mock_doc

        processor = PDFProcessor(pdf_dir=tmp_path)
        pages_data = processor.extract_text_with_pages(pdf_path)

        assert len(pages_data) == 2
        assert pages_data[0]["page_number"] == 1
        assert pages_data[0]["text"] == "Page 1 content"
        assert pages_data[1]["page_number"] == 2
        assert pages_data[1]["text"] == "Page 2 content"


class TestCitationModel:
    """Tests for Citation model functionality."""

    def test_citation_to_string(self):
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

    def test_citation_deduplication(self):
        c1 = Citation(act_name="Act A", section_number="1")
        c2 = Citation(act_name="Act A", section_number="1")
        c3 = Citation(act_name="Act B", section_number="2")

        seen = set()
        for c in [c1, c2, c3]:
            key = (c.act_name, c.section_number, c.page_number)
            if key not in seen:
                seen.add(key)

        assert len(seen) == 2


class TestRAGAnswerModel:
    """Tests for RAGAnswer model functionality."""

    def test_rag_answer_creation(self):
        answer = RAGAnswer(answer="Test answer")
        assert answer.answer == "Test answer"
        assert answer.refusal is False

    def test_rag_answer_with_citations(self):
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

    def test_rag_answer_refusal(self):
        answer = RAGAnswer(
            answer="",
            refusal=True,
            refusal_message="Custom refusal",
        )
        assert answer.refusal is True
        assert answer.refusal_message == "Custom refusal"


class TestRetrievalResultModel:
    """Tests for RetrievalResult model."""

    def test_retrieval_result_creation(self):
        result = RetrievalResult(
            content="Test content",
            metadata={"source": "test.pdf", "page_number": 5},
            score=0.95,
        )
        assert result.content == "Test content"
        assert result.score == 0.95
        assert result.metadata["page_number"] == 5


class TestRAGChainThresholdFiltering:
    """Tests for RAG chain threshold filtering logic (mocked)."""

    def test_threshold_filtering_logic(self):
        """Test the threshold filtering logic in isolation."""
        # Create mock retrieval results with different scores
        sources = [
            RetrievalResult(content="High relevance", metadata={}, score=0.9),
            RetrievalResult(content="Medium relevance", metadata={}, score=0.5),
            RetrievalResult(content="Low relevance", metadata={}, score=0.2),
        ]

        threshold = 0.3
        filtered = [s for s in sources if s.score >= threshold]

        assert len(filtered) == 2
        assert filtered[0].score == 0.9
        assert filtered[1].score == 0.5

    def test_min_relevant_chunks_check(self):
        """Test minimum relevant chunks check."""
        sources = [
            RetrievalResult(content="High relevance", metadata={}, score=0.9),
        ]
        min_chunks = 2

        # Should trigger refusal
        assert len(sources) < min_chunks

        sources.append(RetrievalResult(content="Medium", metadata={}, score=0.5))
        assert len(sources) >= min_chunks
