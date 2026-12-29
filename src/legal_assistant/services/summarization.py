"""Document summarization service."""

import logging
from pathlib import Path

import fitz  # PyMuPDF

from ..config.settings import settings
from ..core.exceptions import PDFProcessingError, ValidationError
from ..core.models import SummaryResult
from ..services.llm_service import LLMService
from ..services.text_splitter import TextSplitterService

logger = logging.getLogger(__name__)


class SummarizationService:
    """Service for generating document summaries."""

    SUMMARY_PROMPT = """Please provide a comprehensive summary of the following document:

{document_text}

Create a well-structured summary covering:
1. Main topic and purpose
2. Key points and findings
3. Important conclusions or recommendations

Summary:"""

    CHUNK_SUMMARY_PROMPT = """Summarize the following text section concisely, focusing on key points:

{chunk_text}

Provide a brief summary (2-3 sentences):"""

    COMBINE_SUMMARIES_PROMPT = """Create a comprehensive summary of this document based on the following section summaries:

{combined_summaries}

Provide a well-structured summary covering:
1. Main topic and purpose
2. Key points and findings
3. Important conclusions or recommendations

Summary:"""

    def __init__(
        self,
        llm_service: LLMService,
        text_splitter: TextSplitterService | None = None,
    ):
        self.llm_service = llm_service
        self.text_splitter = text_splitter or TextSplitterService()

    def extract_pdf_text(self, pdf_path: Path) -> str:
        """Extract text from a PDF file."""
        if not pdf_path.exists():
            raise PDFProcessingError(f"PDF file not found: {pdf_path}")

        try:
            doc = fitz.open(pdf_path)
            full_text = "\n".join([page.get_text() for page in doc])
            doc.close()

            if not full_text.strip():
                raise PDFProcessingError("No text could be extracted from the PDF")

            logger.info(f"Extracted {len(full_text)} characters from {pdf_path.name}")
            return full_text

        except Exception as e:
            logger.error(f"Failed to extract text from PDF: {e}")
            raise PDFProcessingError(f"Failed to extract text: {e}") from e

    def summarize_pdf(self, pdf_path: Path) -> SummaryResult:
        """Generate a summary of a PDF document."""
        full_text = self.extract_pdf_text(pdf_path)
        token_count = self.text_splitter.count_tokens(full_text)

        if token_count <= settings.PDF_MAX_TOKENS_FOR_SUMMARY:
            return self._summarize_direct(full_text, pdf_path.name, token_count)
        else:
            return self._summarize_in_chunks(full_text, pdf_path.name, token_count)

    def _summarize_direct(
        self, text: str, source: str, token_count: int
    ) -> SummaryResult:
        """Summarize text directly if within token limits."""
        prompt = self.SUMMARY_PROMPT.format(document_text=text)
        summary = self.llm_service.generate_response(prompt)

        return SummaryResult(
            summary=summary,
            source_document=source,
            chunk_count=1,
            token_count=token_count,
        )

    def _summarize_in_chunks(
        self, text: str, source: str, token_count: int
    ) -> SummaryResult:
        """Summarize large documents in chunks."""
        logger.info(f"Document is large ({token_count} tokens). Processing in chunks...")

        # Split into chunks for summarization
        chunks = self.text_splitter.split_text(text, metadata={"source": source})

        # Limit chunks to process
        chunks_to_process = chunks[:settings.PDF_MAX_CHUNKS_FOR_SUMMARY]

        # Summarize each chunk
        chunk_summaries = []
        for i, chunk in enumerate(chunks_to_process):
            chunk_prompt = self.CHUNK_SUMMARY_PROMPT.format(chunk_text=chunk.content)
            summary = self.llm_service.generate_response(chunk_prompt)
            chunk_summaries.append(summary)

            if (i + 1) % 3 == 0:
                logger.info(f"Processed {i + 1} chunks...")

        # Combine chunk summaries
        combined = "\n\n".join(chunk_summaries)
        final_prompt = self.COMBINE_SUMMARIES_PROMPT.format(combined_summaries=combined)
        final_summary = self.llm_service.generate_response(final_prompt)

        return SummaryResult(
            summary=final_summary,
            source_document=source,
            chunk_count=len(chunks_to_process),
            token_count=token_count,
        )

    def summarize_text(self, text: str, source: str = "unknown") -> SummaryResult:
        """Generate a summary from raw text."""
        if not text or not text.strip():
            raise ValidationError("Cannot summarize empty text")

        token_count = self.text_splitter.count_tokens(text)

        if token_count <= settings.PDF_MAX_TOKENS_FOR_SUMMARY:
            return self._summarize_direct(text, source, token_count)
        else:
            return self._summarize_in_chunks(text, source, token_count)
