"""PDF processing service for extracting text from legal documents."""

import logging
import re
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF

from ..config.settings import settings
from ..core.exceptions import PDFProcessingError, ValidationError
from ..core.models import DocumentChunk

logger = logging.getLogger(__name__)


# Regex patterns for detecting legal structure
SECTION_PATTERNS = [
    r"(?:Section|Sec\.?)\s+(\d+[A-Za-z]?)",  # Section 302, Sec. 47
    r"(?:Article|Art\.?)\s+(\d+[A-Za-z]?)",   # Article 47, Art. 19
    r"(?:Clause|Cl\.?)\s+(\d+[A-Za-z]?)",     # Clause 5, Cl. 3
    r"(?:Rule|R\.?)\s+(\d+[A-Za-z]?)",        # Rule 12, R. 5
    r"(?:Schedule|Sch\.?)\s+(\d+[A-Za-z]?)",  # Schedule 1, Sch. 2
    r"ধারা\s+(\d+[A-Za-z]?)",                 # Bangla: ধারা ৩০২
    r"অনুচ্ছেদ\s+(\d+[A-Za-z]?)",             # Bangla: অনুচ্ছেদ ৫
]
SECTION_REGEX = re.compile("|".join(SECTION_PATTERNS), re.IGNORECASE)

ACT_NAME_PATTERNS = [
    r"(?:Act|Ordinance|Regulation|Code)\s+of\s+\d{4}",
    r"(?:The\s+)?[\w\s]+\s+(?:Act|Ordinance|Regulation|Code)\s*,?\s*\d{4}",
    r"[\w\s]+\s+Act\s+\d{4}",
]
ACT_NAME_REGEX = re.compile("|".join(ACT_NAME_PATTERNS), re.IGNORECASE)


class PDFProcessor:
    """Service for processing PDF documents."""

    def __init__(self, pdf_dir: Path | None = None):
        self.pdf_dir = pdf_dir or settings.PDF_DIR
        self._validate_directory()

    def _validate_directory(self) -> None:
        """Validate that the PDF directory exists."""
        if not self.pdf_dir.exists():
            raise ValidationError(f"PDF directory does not exist: {self.pdf_dir}")
        if not self.pdf_dir.is_dir():
            raise ValidationError(f"PDF path is not a directory: {self.pdf_dir}")

    def get_pdf_files(self) -> list[Path]:
        """Get all PDF files in the directory."""
        pdf_files = list(self.pdf_dir.glob("*.pdf"))
        logger.info(f"Found {len(pdf_files)} PDF files in {self.pdf_dir}")
        return pdf_files

    def _extract_act_name(self, text: str) -> str | None:
        """Extract act name from document text (first few pages)."""
        # Look in first 2000 characters for act name
        search_text = text[:2000]
        match = ACT_NAME_REGEX.search(search_text)
        if match:
            return match.group(0).strip()
        return None

    def _extract_sections_from_text(self, text: str) -> list[str]:
        """Extract section/article numbers from text."""
        matches = SECTION_REGEX.findall(text)
        # Flatten tuples from alternation groups
        sections = []
        for match in matches:
            if isinstance(match, tuple):
                sections.extend([m for m in match if m])
            else:
                sections.append(match)
        return list(set(sections))  # deduplicate

    def extract_text_with_pages(self, pdf_path: Path) -> list[dict[str, Any]]:
        """Extract text from a single PDF file with page numbers."""
        if not pdf_path.exists():
            raise PDFProcessingError(f"PDF file not found: {pdf_path}")

        if not pdf_path.suffix.lower() == ".pdf":
            raise ValidationError(f"File is not a PDF: {pdf_path}")

        try:
            doc = fitz.open(pdf_path)
            pages_data = []

            for page_num, page in enumerate(doc, start=1):
                text = page.get_text()
                pages_data.append({
                    "page_number": page_num,
                    "text": text,
                })

            doc.close()

            if not any(p["text"].strip() for p in pages_data):
                logger.warning(f"No text extracted from {pdf_path.name}")

            logger.info(f"Extracted {len(pages_data)} pages from {pdf_path.name}")
            return pages_data

        except Exception as e:
            logger.error(f"Failed to extract text from {pdf_path}: {e}")
            raise PDFProcessingError(
                f"Failed to extract text from {pdf_path.name}", {"error": str(e)}
            ) from e

    def extract_text(self, pdf_path: Path) -> str:
        """Extract text from a single PDF file (legacy method for compatibility)."""
        pages_data = self.extract_text_with_pages(pdf_path)
        return "\n".join([p["text"] for p in pages_data])

    def extract_all_texts(self) -> list[DocumentChunk]:
        """Extract text from all PDFs and return as document chunks with page metadata."""
        pdf_files = self.get_pdf_files()
        all_chunks = []

        for pdf_file in pdf_files:
            try:
                pages_data = self.extract_text_with_pages(pdf_file)
                if not pages_data:
                    continue

                # Extract act name from first few pages
                full_text = "\n".join([p["text"] for p in pages_data])
                act_name = self._extract_act_name(full_text)

                # Create chunks per page (will be further split by TextSplitterService)
                for page_data in pages_data:
                    if not page_data["text"].strip():
                        continue

                    # Extract sections from this page
                    sections = self._extract_sections_from_text(page_data["text"])

                    chunk = DocumentChunk(
                        content=page_data["text"],
                        metadata={
                            "source": str(pdf_file),
                            "filename": pdf_file.name,
                            "page_number": page_data["page_number"],
                            "act_name": act_name,
                            "sections": sections,
                        },
                    )
                    all_chunks.append(chunk)

            except PDFProcessingError as e:
                logger.error(f"Skipping {pdf_file.name}: {e}")
                continue

        logger.info(f"Successfully processed {len(all_chunks)} pages from PDF documents")
        return all_chunks

    def extract_text_by_filename(self, filename: str) -> str:
        """Extract text from a specific PDF by filename."""
        pdf_path = self.pdf_dir / filename
        return self.extract_text(pdf_path)
