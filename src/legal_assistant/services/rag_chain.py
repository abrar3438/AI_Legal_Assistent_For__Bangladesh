"""RAG chain service for conversational retrieval."""

import logging
import re

from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable

from ..config.settings import settings
from ..core.exceptions import ConfigurationError, RetrievalError
from ..core.models import (
    ChatResponse,
    ChunkRef,
    Citation,
    RAGAnswer,
    RetrievalResult,
)
from ..services.hybrid_retriever import HybridRetrieverService
from ..services.llm_service import LLMService
from ..services.query_understanding import QueryUnderstandingService
from ..services.reranker import RerankerService
from ..services.vector_store import VectorStoreService

logger = logging.getLogger(__name__)


class RAGChainService:
    """Service for managing the RAG conversational chain."""

    SYSTEM_PROMPT = """You are a legal expert specializing in Bangladesh law. Answer the question using ONLY the provided context. If unsure, say "I cannot find a definitive answer."

Follow these rules:
1. Be precise and cite relevant sections when possible (format: Act Name, Section X, p. Y)
2. Use bullet points for multi-part answers
3. Keep responses under 150 words
4. Never invent information
5. If a claim cannot be supported by the provided context, explicitly state "not found in provided documents"

Context: {context}
"""

    def __init__(
        self,
        llm_service: LLMService,
        vector_store_service: VectorStoreService,
    ):
        self.llm_service = llm_service
        self.vector_store_service = vector_store_service
        self.hybrid_retriever = HybridRetrieverService(vector_store_service)
        self.reranker = RerankerService()
        self.query_understanding = QueryUnderstandingService()
        self._chain: Runnable | None = None
        self._document_chain: Runnable | None = None
        self._history_aware_retriever = None
        self._document_chain = None
        self._chat_history: list[BaseMessage] = []

    def initialize(self) -> None:
        """Initialize the RAG chain components."""
        if not self.vector_store_service.is_initialized():
            raise ConfigurationError("Vector store not initialized")

        self.hybrid_retriever.initialize()

        retriever = self.vector_store_service.get_retriever()
        llm = self.llm_service.get_llm()

        # Create history-aware retriever
        contextualize_q_prompt = ChatPromptTemplate.from_messages([
            ("system", "Given a chat history and the latest user question, "
             "formulate a standalone question which can be understood without the chat history. "
             "Do NOT answer the question, just reformulate it if needed."),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ])

        self._history_aware_retriever = create_history_aware_retriever(
            llm, retriever, contextualize_q_prompt
        )

        # Create document chain
        qa_prompt = ChatPromptTemplate.from_messages([
            ("system", self.SYSTEM_PROMPT),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ])

        self._document_chain = create_stuff_documents_chain(llm, qa_prompt)

        # Create retrieval chain
        self._chain = create_retrieval_chain(
            self._history_aware_retriever, self._document_chain
        )

        logger.info("RAG chain initialized successfully")

    def query(self, question: str) -> ChatResponse:
        """Query the RAG chain with a question."""
        if self._chain is None:
            self.initialize()
        assert self._chain is not None

        try:
            result = self._chain.invoke({
                "input": question,
                "chat_history": self._chat_history,
            })

            # Update chat history
            self._chat_history.append(HumanMessage(content=question))
            self._chat_history.append(AIMessage(content=result["answer"]))

            # Limit history size
            self._trim_history()

            # Extract source documents with metadata
            source_docs = []
            if "context" in result:
                for doc in result["context"]:
                    source_docs.append(RetrievalResult(
                        content=doc.page_content,
                        metadata=doc.metadata,
                        score=0.0,  # Not available from chain
                    ))

            return ChatResponse(
                answer=result["answer"],
                source_documents=source_docs,
            )

        except Exception as e:
            logger.error(f"RAG query failed: {e}")
            raise RetrievalError(f"RAG query failed: {e}") from e

    def _answer_direct(self, question: str) -> str:
        """Answer small-talk/general queries without retrieval."""
        prompt = (
            "You are a friendly assistant for a Bangladesh legal aid app. "
            "Reply conversationally and briefly (1-3 sentences). "
            f"User: {question}\nAssistant:"
        )
        answer = self.llm_service.generate_response(prompt)
        if not answer or not answer.strip():
            answer = "I'm here to help. Could you tell me a bit more?"
        return answer.strip()

    def query_with_grounding(self, question: str) -> RAGAnswer:
        """
        Query the RAG chain with grounding: threshold filtering, refusal,
        and structured citation output.
        """
        if self.query_understanding.is_casual(question):
            answer = self._answer_direct(question)
            self._chat_history.append(HumanMessage(content=question))
            self._chat_history.append(AIMessage(content=answer))
            self._trim_history()
            return RAGAnswer(answer=answer, citations=[], sources=[], refusal=False)

        if self.hybrid_retriever is None or not self.hybrid_retriever.is_initialized:
            self.initialize()

        try:
            # Condense question with history
            question_for_retrieval = question
            if self._chat_history:
                condense_prompt = (
                    "Given chat history and latest question, formulate a standalone question. "
                    "Do NOT answer.\n\nHistory:\n"
                )
                for m in self._chat_history[-6:]:
                    condense_prompt += f"{m.type}: {m.content}\n"
                condense_prompt += f"\nQuestion: {question}\nStandalone:"
                try:
                    question_for_retrieval = self.llm_service.generate_response(condense_prompt).strip() or question
                except Exception:
                    question_for_retrieval = question

            # Hybrid retrieval
            retrieved = self.hybrid_retriever.retrieve(question_for_retrieval)
            # Rerank
            reranked = self.reranker.rerank(question_for_retrieval, retrieved, settings.RERANKER_TOP_N)

            # Assign scores already set; apply threshold
            raw_sources = reranked
            filtered_sources = self._filter_by_threshold(raw_sources)

            # Update history
            self._chat_history.append(HumanMessage(content=question))

            if len(filtered_sources) < settings.MIN_RELEVANT_CHUNKS:
                logger.info(f"Insufficient relevant chunks ({len(filtered_sources)}), returning refusal")
                self._chat_history.append(AIMessage(content=settings.REFUSAL_MESSAGE))
                self._trim_history()
                return RAGAnswer(
                    answer="",
                    citations=[],
                    sources=[],
                    refusal=True,
                    refusal_message=settings.REFUSAL_MESSAGE,
                )

            # Build context
            context = "\n\n".join(s.content for s in filtered_sources)
            qa_prompt = self.SYSTEM_PROMPT.format(context=context)
            full_prompt = qa_prompt + "\n\nQuestion: " + question
            answer = self.llm_service.generate_response(full_prompt)

            citations = self._extract_citations(filtered_sources)
            chunk_refs = self._create_chunk_refs(filtered_sources)

            if settings.ENABLE_CITATIONS and citations:
                answer = self._verify_citations_in_answer(answer, citations)

            self._chat_history.append(AIMessage(content=answer))
            self._trim_history()

            return RAGAnswer(
                answer=answer,
                citations=citations,
                sources=chunk_refs,
                refusal=False,
            )

        except Exception as e:
            logger.error(f"RAG query with grounding failed: {e}")
            raise RetrievalError(f"RAG query with grounding failed: {e}") from e

    def _filter_by_threshold(self, sources: list[RetrievalResult]) -> list[RetrievalResult]:
        """Filter sources by relevance score threshold."""
        threshold = settings.RETRIEVAL_SCORE_THRESHOLD
        filtered = [s for s in sources if s.score >= threshold]
        logger.debug(f"Threshold filtering: {len(sources)} -> {len(filtered)} (threshold={threshold})")
        return filtered

    def _extract_citations(self, sources: list[RetrievalResult]) -> list[Citation]:
        """Extract legal citations from source documents."""
        citations = []
        seen = set()

        for source in sources:
            metadata = source.metadata
            citation = Citation(
                act_name=metadata.get("act_name"),
                section_number=metadata.get("section_number"),
                page_number=metadata.get("page_number"),
                source_file=metadata.get("filename") or metadata.get("source"),
                chunk_index=metadata.get("chunk_index") or metadata.get("sub_chunk_index"),
            )

            # Deduplicate citations
            citation_key = (citation.act_name, citation.section_number, citation.page_number)
            if citation_key not in seen and any(v is not None for v in citation_key):
                seen.add(citation_key)
                citations.append(citation)

        return citations

    def _create_chunk_refs(self, sources: list[RetrievalResult]) -> list[ChunkRef]:
        """Create ChunkRef objects from sources for UI rendering."""
        chunk_refs = []
        for source in sources:
            citation = Citation(
                act_name=source.metadata.get("act_name"),
                section_number=source.metadata.get("section_number"),
                page_number=source.metadata.get("page_number"),
                source_file=source.metadata.get("filename") or source.metadata.get("source"),
                chunk_index=source.metadata.get("chunk_index") or source.metadata.get("sub_chunk_index"),
            )
            chunk_refs.append(ChunkRef(
                chunk_id=source.chunk_id or "",
                content=source.content,
                metadata=source.metadata,
                score=source.score,
                citation=citation,
            ))
        return chunk_refs

    def _verify_citations_in_answer(self, answer: str, citations: list[Citation]) -> str:
        """
        Verify that the answer contains proper citations.
        If not, append a note about missing citations.
        """
        # Check if answer contains any citation-like patterns
        citation_patterns = [
            r"Section\s+\d+",
            r"Article\s+\d+",
            r"p\.\s*\d+",
            r"page\s+\d+",
        ]

        has_citation = any(
            re.search(pattern, answer, re.IGNORECASE)
            for pattern in citation_patterns
        )

        if not has_citation and citations:
            # Append citation info to answer
            citation_strs = [c.to_string() for c in citations if c.to_string() != "Unknown source"]
            if citation_strs:
                answer += f"\n\nSources: {', '.join(citation_strs[:3])}"

        return answer

    def _trim_history(self) -> None:
        """Trim chat history to prevent token overflow."""
        max_messages = 10
        if len(self._chat_history) > max_messages:
            self._chat_history = self._chat_history[-max_messages:]

    def clear_history(self) -> None:
        """Clear the conversation history."""
        self._chat_history = []
        logger.info("Chat history cleared")

    def get_history(self) -> list[BaseMessage]:
        """Get the current chat history."""
        return self._chat_history.copy()
