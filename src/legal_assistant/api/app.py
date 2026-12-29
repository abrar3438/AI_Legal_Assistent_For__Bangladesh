"""Main application orchestrator for AI Legal Assistant."""

import logging
from pathlib import Path

from ..config.settings import settings
from ..core.exceptions import ConfigurationError, LegalAssistantError
from ..core.models import (
    CaseSearchResult,
    ChatResponse,
    HealthCheckResult,
    RAGAnswer,
    SummaryResult,
)
from ..services import (
    CaseSearchService,
    LLMService,
    PDFProcessor,
    RAGChainService,
    RateLimiter,
    SummarizationService,
    TextSplitterService,
    VectorStoreService,
    get_embedding_service,
)

logger = logging.getLogger(__name__)


class LegalAssistantApp:
    """Main application class orchestrating all services."""

    def __init__(self):
        self.pdf_processor = PDFProcessor()
        self.text_splitter = TextSplitterService()
        self.embedding_service = get_embedding_service()
        self.vector_store_service = VectorStoreService()
        self.llm_service = LLMService()
        self.rag_chain = RAGChainService(self.llm_service, self.vector_store_service)
        self.rate_limiter = RateLimiter()
        self.summarization_service = SummarizationService(
            self.llm_service, self.text_splitter
        )
        self.case_search_service = CaseSearchService(self.vector_store_service)
        self._initialized = False

    def initialize(self, force_rebuild: bool = False) -> None:
        """Initialize the application and all services."""
        if self._initialized and not force_rebuild:
            logger.info("Application already initialized")
            return

        logger.info("Initializing AI Legal Assistant...")

        # Check if vector store exists
        vector_store_path = settings.VECTOR_STORE_DIR
        index_exists = vector_store_path.exists() and any(vector_store_path.iterdir())

        if index_exists and not force_rebuild:
            logger.info("Loading existing vector store...")
            self.vector_store_service.load()
        else:
            logger.info("Building new vector store from PDFs...")
            self._build_vector_store()

        # Initialize RAG chain
        self.rag_chain.initialize()

        # Initialize case search
        self.case_search_service.initialize()

        self._initialized = True
        logger.info("AI Legal Assistant initialized successfully")

    def _build_vector_store(self) -> None:
        """Build vector store from PDF documents."""
        # Extract text from PDFs
        documents = self.pdf_processor.extract_all_texts()

        if not documents:
            raise ConfigurationError("No valid PDF documents found")

        # Split into chunks
        all_chunks = self.text_splitter.split_documents(documents)

        if not all_chunks:
            raise ConfigurationError("No text chunks created from documents")

        # Create vector store
        self.vector_store_service.create_from_documents(all_chunks)

        # Save vector store
        self.vector_store_service.save()

        logger.info(f"Vector store built with {len(all_chunks)} chunks")

    def chat(self, question: str) -> ChatResponse:
        """Process a chat query (legacy method for backward compatibility)."""
        if not self._initialized:
            self.initialize()

        if not question or not question.strip():
            raise LegalAssistantError("Question cannot be empty")

        if not self.rate_limiter.allow("chat"):
            raise LegalAssistantError("Rate limit exceeded. Please try again shortly.")

        return self.rag_chain.query(question)

    def chat_with_grounding(self, question: str) -> RAGAnswer:
        """Process a chat query with grounding, threshold filtering, and citations."""
        if not self._initialized:
            self.initialize()

        if not question or not question.strip():
            raise LegalAssistantError("Question cannot be empty")

        return self.rag_chain.query_with_grounding(question)

    def summarize_pdf(self, pdf_path: Path) -> SummaryResult:
        """Summarize a PDF document."""
        if not self._initialized:
            self.initialize()

        return self.summarization_service.summarize_pdf(pdf_path)

    def summarize_uploaded_pdf(self, pdf_file_path: str) -> SummaryResult:
        """Summarize an uploaded PDF file."""
        return self.summarize_pdf(Path(pdf_file_path))

    def search_cases(self, query: str, top_k: int = 5) -> list[CaseSearchResult]:
        """Search for similar legal cases."""
        if not self._initialized:
            self.initialize()

        return self.case_search_service.find_similar_cases(query, top_k)

    def clear_chat_history(self) -> None:
        """Clear the chat conversation history."""
        self.rag_chain.clear_history()

    def health_check(self) -> list[HealthCheckResult]:
        """Perform health check on all components."""
        results = []

        # Check PDF directory
        pdf_files = self.pdf_processor.get_pdf_files()
        results.append(HealthCheckResult(
            component="pdf_directory",
            status="healthy" if pdf_files else "degraded",
            message=f"Found {len(pdf_files)} PDF files",
            details={"pdf_count": len(pdf_files)},
        ))

        # Check vector store
        results.append(HealthCheckResult(
            component="vector_store",
            status="healthy" if self.vector_store_service.is_initialized() else "unhealthy",
            message="Vector store initialized" if self.vector_store_service.is_initialized()
            else "Vector store not initialized",
        ))

        # Check embedding service
        try:
            dim = self.embedding_service.get_embedding_dimension()
            results.append(HealthCheckResult(
                component="embedding_service",
                status="healthy",
                message=f"Embedding model loaded (dimension: {dim})",
                details={"dimension": dim},
            ))
        except Exception as e:
            results.append(HealthCheckResult(
                component="embedding_service",
                status="unhealthy",
                message=f"Embedding service error: {e}",
            ))

        # Check LLM service
        try:
            # Quick test
            test_response = self.llm_service.generate_response("Test")
            results.append(HealthCheckResult(
                component="llm_service",
                status="healthy",
                message="LLM service responding",
                details={"test_response_length": len(test_response)},
            ))
        except Exception as e:
            results.append(HealthCheckResult(
                component="llm_service",
                status="unhealthy",
                message=f"LLM service error: {e}",
            ))

        # Check case search
        results.append(HealthCheckResult(
            component="case_search",
            status="healthy" if self.case_search_service.is_initialized else "degraded",
            message=f"Case search ready ({self.case_search_service.case_count} cases)",
            details={"case_count": self.case_search_service.case_count},
        ))

        return results

    def get_stats(self) -> dict:
        """Get application statistics."""
        pdf_files = self.pdf_processor.get_pdf_files()
        return {
            "pdf_count": len(pdf_files),
            "vector_store_initialized": self.vector_store_service.is_initialized(),
            "case_count": self.case_search_service.case_count,
            "chat_history_length": len(self.rag_chain.get_history()),
        }
