"""Text splitting service for chunking documents."""

import logging
import re

import tiktoken
from langchain.text_splitter import RecursiveCharacterTextSplitter

from ..config.settings import settings
from ..core.exceptions import ValidationError
from ..core.models import DocumentChunk

logger = logging.getLogger(__name__)


# Regex patterns for detecting legal section boundaries
LEGAL_SECTION_PATTERNS = [
    r"\n\s*(?:Section|Sec\.?)\s+\d+[A-Za-z]?(?:\s|$|\.)",
    r"\n\s*(?:Article|Art\.?)\s+\d+[A-Za-z]?(?:\s|$|\.)",
    r"\n\s*(?:Clause|Cl\.?)\s+\d+[A-Za-z]?(?:\s|$|\.)",
    r"\n\s*(?:Rule|R\.?)\s+\d+[A-Za-z]?(?:\s|$|\.)",
    r"\n\s*(?:Schedule|Sch\.?)\s+\d+[A-Za-z]?(?:\s|$|\.)",
    r"\n\s*ধারা\s+\d+[A-Za-z]?(?:\s|$|\.)",
    r"\n\s*অনুচ্ছেদ\s+\d+[A-Za-z]?(?:\s|$|\.)",
]
STRUCTURE_SEPARATORS = LEGAL_SECTION_PATTERNS + ["\n\n", "\n", ". ", " ", ""]


class TextSplitterService:
    """Service for splitting text into chunks using token-based splitting."""

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        encoding_model: str = "gpt-4",
    ):
        self.chunk_size = chunk_size or settings.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP
        self.encoding_model = encoding_model

        try:
            self.encoder = tiktoken.encoding_for_model(encoding_model)
        except Exception as e:
            logger.warning(f"Failed to load {encoding_model} encoder, using cl100k_base: {e}")
            self.encoder = tiktoken.get_encoding("cl100k_base")

        # Structure-aware splitter: prefers legal section boundaries
        self.structure_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=lambda x: len(self.encoder.encode(x)),
            separators=STRUCTURE_SEPARATORS,
        )

        # Fallback splitter for when no structure is detected
        self.fallback_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=lambda x: len(self.encoder.encode(x)),
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def _has_legal_structure(self, text: str) -> bool:
        """Check if text contains legal section markers."""
        structure_indicators = [
            r"(?:Section|Sec\.?)\s+\d+",
            r"(?:Article|Art\.?)\s+\d+",
            r"(?:Clause|Cl\.?)\s+\d+",
            r"(?:Rule|R\.?)\s+\d+",
            r"ধারা\s+\d+",
            r"অনুচ্ছেদ\s+\d+",
        ]
        for pattern in structure_indicators:
            if re.search(pattern, text, re.IGNORECASE):
                return True
        return False

    def _extract_section_from_chunk(self, chunk_text: str) -> str | None:
        """Extract section/article number from chunk text."""
        patterns = [
            r"(?:Section|Sec\.?)\s+(\d+[A-Za-z]?)",
            r"(?:Article|Art\.?)\s+(\d+[A-Za-z]?)",
            r"(?:Clause|Cl\.?)\s+(\d+[A-Za-z]?)",
            r"(?:Rule|R\.?)\s+(\d+[A-Za-z]?)",
            r"(?:Schedule|Sch\.?)\s+(\d+[A-Za-z]?)",
            r"ধারা\s+(\d+[A-Za-z]?)",
            r"অনুচ্ছেদ\s+(\d+[A-Za-z]?)",
        ]
        for pattern in patterns:
            match = re.search(pattern, chunk_text, re.IGNORECASE)
            if match:
                return match.group(1)
        return None

    def split_text(self, text: str, metadata: dict | None = None) -> list[DocumentChunk]:
        """Split text into chunks with structure awareness."""
        if not text or not text.strip():
            raise ValidationError("Cannot split empty text")

        # Choose splitter based on whether text has legal structure
        has_structure = self._has_legal_structure(text)
        splitter = self.structure_splitter if has_structure else self.fallback_splitter

        docs = splitter.create_documents(
            [text],
            metadatas=[metadata or {"source": "unknown"}],
        )

        chunks = []
        for i, doc in enumerate(docs):
            chunk_metadata = doc.metadata.copy()
            chunk_metadata["chunk_index"] = i

            # Extract section number from chunk if present
            section = self._extract_section_from_chunk(doc.page_content)
            if section:
                chunk_metadata["section_number"] = section

            chunks.append(DocumentChunk(
                content=doc.page_content,
                metadata=chunk_metadata,
            ))

        logger.info(f"Split text into {len(chunks)} chunks (structure-aware: {has_structure})")
        return chunks

    def split_documents(self, documents: list[DocumentChunk]) -> list[DocumentChunk]:
        """Split multiple documents into chunks."""
        all_chunks = []
        for doc in documents:
            chunks = self.split_text(doc.content, doc.metadata)
            # Preserve original chunk_index from parent if exists
            parent_index = doc.metadata.get("chunk_index", 0)
            for i, chunk in enumerate(chunks):
                chunk.metadata["parent_chunk_index"] = parent_index
                chunk.metadata["sub_chunk_index"] = i
            all_chunks.extend(chunks)
        return all_chunks

    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        return len(self.encoder.encode(text))

    def truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        """Truncate text to maximum token count."""
        encoded = self.encoder.encode(text)
        if len(encoded) <= max_tokens:
            return text
        return self.encoder.decode(encoded[:max_tokens])
