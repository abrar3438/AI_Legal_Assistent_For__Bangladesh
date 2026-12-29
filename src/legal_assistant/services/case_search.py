"""Case similarity search using TF-IDF at case granularity."""

import logging
import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import fitz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ..config.settings import settings
from ..core.exceptions import CaseSearchError
from ..core.models import CaseSearchResult

logger = logging.getLogger(__name__)

CASE_HEADING_RE = re.compile(r"(?m)^[ \t]*Case\s+(\d+)\s*:\s*(.+?)\s*$")
SECTION_HEADING_RE = re.compile(r"(?m)^(\d{1,2})\.\s+([A-Z][^\n]{3,120})$")
ARTIFACT_RE = re.compile(r"RetryMMContinueEdit", re.IGNORECASE)
INLINE_CASE_RE = re.compile(
    r"(?<!\n)\bCase\s+\d+\s*:[^\n]*\n\s*Court:[^\n]*\n",
    re.IGNORECASE,
)
FIELD_PATTERNS = {
    "court": re.compile(r"(?m)^Court:\s*(.*)$"),
    "case_number": re.compile(r"(?m)^Case Number:\s*(.*)$"),
    "date": re.compile(r"(?m)^Date:\s*(.*)$"),
}


@dataclass
class CaseRecord:
    number: int
    title: str
    court: str | None
    case_number: str | None
    date: str | None
    category: str | None
    content: str
    text: str
    search_text: str
    source: str


def _remove_inline_case_artifacts(text: str) -> str:
    """Drop glued 'Case N: ... Court:' artifacts, never whole headings at line start."""

    def replace(match: re.Match[str]) -> str:
        start = match.start()
        if start == 0 or text[start - 1] == "\n":
            return match.group(0)
        return ""

    return INLINE_CASE_RE.sub(replace, text)


def _clean_text(text: str) -> str:
    text = ARTIFACT_RE.sub(" ", text)
    return _remove_inline_case_artifacts(text)


def _extract_field(block: str, name: str) -> str | None:
    match_obj = FIELD_PATTERNS[name].search(block)
    return match_obj.group(1).strip() if match_obj else None


def parse_cases_from_text(text: str, source: str) -> list[CaseRecord]:
    """Parse structured case records from the case-law PDF text."""
    text = _clean_text(text)
    matches = list(CASE_HEADING_RE.finditer(text))
    if not matches:
        raise CaseSearchError("No cases found in the case-law document")

    sections = [
        (match.start(), match.group(2).strip())
        for match in SECTION_HEADING_RE.finditer(text)
    ]
    seen: set[int] = set()
    cases: list[CaseRecord] = []

    for index, match in enumerate(matches):
        number = int(match.group(1))
        if number in seen:
            continue
        seen.add(number)

        start = match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        block = text[start:end].rstrip()

        content = block.split("\n", 1)[1].strip() if "\n" in block else ""

        category = None
        for position, title in sections:
            if position < match.start():
                category = title
            else:
                break

        cases.append(
            CaseRecord(
                number=number,
                title=match.group(2).strip(),
                court=_extract_field(block, "court"),
                case_number=_extract_field(block, "case_number"),
                date=_extract_field(block, "date"),
                category=category,
                content=content,
                text=block,
                search_text=f"{match.group(2).strip()}\n{content}",
                source=source,
            )
        )

    return cases


class CaseIndex:
    """TF-IDF index over parsed case records."""

    def __init__(self, cases: list[CaseRecord], vectorizer, matrix):
        self.cases = cases
        self.vectorizer = vectorizer
        self.matrix = matrix

    @classmethod
    def from_text(cls, text: str, source: str) -> "CaseIndex":
        cases = parse_cases_from_text(text, source)
        vectorizer = TfidfVectorizer(
            max_features=settings.TFIDF_MAX_FEATURES,
            stop_words="english",
            ngram_range=settings.TFIDF_NGRAM_RANGE,
            min_df=1,
            max_df=1.0,
        )
        matrix = vectorizer.fit_transform([case.search_text for case in cases])
        return cls(cases, vectorizer, matrix)

    def search(self, query: str, top_k: int = 5) -> list[tuple[CaseRecord, float]]:
        if not query or not query.strip():
            raise CaseSearchError("Query text cannot be empty")

        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.matrix).flatten()
        top_indices = scores.argsort()[-top_k:][::-1]
        return [
            (self.cases[index], float(scores[index]))
            for index in top_indices
            if scores[index] > 0
        ]


class CaseSearchService:
    """Service for finding similar legal cases using TF-IDF."""

    def __init__(
        self,
        vector_store_service=None,
        case_pdf_name: str | None = None,
    ):
        self.vector_store_service = vector_store_service
        self.case_pdf_name = case_pdf_name or settings.CASE_PDF_NAME
        self._index: CaseIndex | None = None
        self._is_initialized = False

    @classmethod
    def from_text(
        cls,
        text: str,
        source: str,
        vector_store_service=None,
    ) -> "CaseSearchService":
        """Build a service with an index parsed directly from text."""
        service = cls(vector_store_service=vector_store_service)
        service._index = CaseIndex.from_text(text, source)
        service._is_initialized = True
        return service

    def initialize(self) -> None:
        """Initialize case search by parsing the case-law PDF."""
        if self._is_initialized:
            return

        pdf_path = settings.PDF_DIR / self.case_pdf_name
        if not pdf_path.exists():
            logger.warning(f"Case PDF not found: {pdf_path}")
            return

        try:
            doc = fitz.open(pdf_path)
            text = "\n".join(page.get_text() for page in doc)
            doc.close()
        except Exception as e:
            raise CaseSearchError(f"Failed to read case PDF: {e}") from e

        try:
            self._index = CaseIndex.from_text(text, self.case_pdf_name)
        except CaseSearchError:
            raise
        except Exception as e:
            raise CaseSearchError(f"Failed to build case index: {e}") from e

        self._is_initialized = True
        logger.info(f"Case search initialized with {len(self._index.cases)} cases")

    def find_similar_cases(
        self,
        query_text: str,
        top_k: int = 5,
    ) -> list[CaseSearchResult]:
        """Find similar cases for a query."""
        if not self._is_initialized:
            self.initialize()

        if self._index is None:
            raise CaseSearchError("Case search is not initialized")

        try:
            matches = self._index.search(query_text, top_k)
            return [self._to_result(record, score) for record, score in matches]
        except CaseSearchError:
            raise
        except Exception as e:
            logger.error(f"Case similarity search failed: {e}")
            raise CaseSearchError(f"Case similarity search failed: {e}") from e

    def _to_result(self, record: CaseRecord, score: float) -> CaseSearchResult:
        metadata = {
            "case_number": record.number,
            "title": record.title,
            "court": record.court,
            "case_reference": record.case_number,
            "date": record.date,
            "category": record.category,
        }
        return CaseSearchResult(
            case_text=record.content,
            source=record.source,
            similarity_score=score,
            metadata=metadata,
        )

    def save_index(self, path: Path) -> None:
        """Save the case index to disk."""
        if self._index is None:
            raise CaseSearchError("Index not built yet")

        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(path, "wb") as f:
                pickle.dump(self._index, f)
            logger.info(f"Saved case search index to {path}")
        except Exception as e:
            logger.error(f"Failed to save case search index: {e}")
            raise CaseSearchError(f"Failed to save index: {e}") from e

    def load_index(self, path: Path) -> None:
        """Load the case index from disk."""
        try:
            with open(path, "rb") as f:
                self._index = pickle.load(f)
            self._is_initialized = True
            logger.info(f"Loaded case search index from {path}")
        except Exception as e:
            logger.error(f"Failed to load case search index: {e}")
            raise CaseSearchError(f"Failed to load index: {e}") from e

    @property
    def is_initialized(self) -> bool:
        return self._is_initialized

    @property
    def case_count(self) -> int:
        return len(self._index.cases) if self._index else 0
