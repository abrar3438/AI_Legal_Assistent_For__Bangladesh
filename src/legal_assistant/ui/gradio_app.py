"""Gradio UI for AI Legal Assistant."""

import logging
from typing import Any

import gradio as gr

from ..api.app import LegalAssistantApp
from ..config.settings import settings

logger = logging.getLogger(__name__)


class LegalAssistantUI:
    """Gradio-based UI for the AI Legal Assistant."""

    def __init__(self, app: LegalAssistantApp):
        self.app = app
        self.demo: gr.Blocks | None = None
        self._queued = False

    def build_interface(self) -> gr.Blocks:
        """Build the Gradio interface."""
        with gr.Blocks(
            title="AI Legal Aid System for Bangladesh",
            theme=gr.themes.Soft(),
            css=self._get_custom_css(),
        ) as demo:
            self.demo = demo

            gr.Markdown("# 🏛️ AI-Powered Legal Aid for Bangladesh")
            gr.Markdown(
                "Get legal assistance, document summaries, and find similar cases using AI technology."
            )

            with gr.Tabs():
                # Tab 1: Legal Chatbot
                with gr.TabItem("💬 Legal Chatbot"):
                    self._build_chatbot_tab()

                # Tab 2: PDF Document Summarizer
                with gr.TabItem("📄 Document Summarizer"):
                    self._build_summarizer_tab()

                # Tab 3: Case Similarity Search
                with gr.TabItem("⚖️ Case Similarity Search"):
                    self._build_case_search_tab()

            # Footer
            gr.Markdown("---")
            gr.Markdown(
                "**Note:** This AI system is designed to assist with legal information. "
                "Always consult with qualified legal professionals for official legal advice."
            )

            # Health check button (hidden in footer)
            with gr.Row(visible=False):
                health_btn = gr.Button("Health Check", variant="secondary")
                health_output = gr.JSON(label="System Health")

            health_btn.click(self._health_check, outputs=health_output)

        self.demo = demo
        return demo  # type: ignore[no-any-return]

    def _build_chatbot_tab(self) -> None:
        """Build the legal chatbot tab."""
        gr.Markdown("### Ask any legal question about Bangladesh law")

        chatbot = gr.Chatbot(
            height=500,
            placeholder="Legal AI Assistant will appear here...",
            show_label=False,
            type="messages",
            avatar_images=(
                None,
                "https://cdn.jsdelivr.net/gh/twitter/twemoji@14.0.2/assets/72x72/2696.png",
            ),
        )

        # Citations display area
        citations_display = gr.Markdown(
            value="",
            label="Citations",
            visible=True,
        )

        with gr.Row():
            msg = gr.Textbox(
                placeholder="Type your legal question here... (e.g., 'What is Digital Security Act?')",
                label="Your Question",
                scale=4,
                container=False,
            )
            submit_btn = gr.Button("Send", variant="primary", scale=1)

        clear = gr.Button("Clear Chat", variant="secondary")

        # Event handlers
        def handle_message(message: str, history: list[dict[str, str]]):
            if not message.strip():
                yield history, "", ""
                return

            history = list(history or [])
            history.append({"role": "user", "content": message})
            history.append({"role": "assistant", "content": "Searching..."})
            yield history, "", ""

            try:
                result = self.app.chat_with_grounding(message)

                if result.refusal:
                    answer = result.refusal_message or "I could not find this in the available legal documents."
                    citations_md = ""
                else:
                    answer = result.answer
                    citations_md = self._format_citations(result.citations, result.sources)

                history[-1]["content"] = answer
                yield history, "", citations_md
            except Exception as e:
                logger.error(f"Chat error: {e}")
                history[-1]["content"] = f"Error: {str(e)}"
                yield history, "", ""

        def handle_clear() -> tuple[list[dict[str, str]], str, str]:
            self.app.clear_chat_history()
            return [], "", ""

        msg.submit(handle_message, [msg, chatbot], [chatbot, msg, citations_display])
        submit_btn.click(handle_message, [msg, chatbot], [chatbot, msg, citations_display])
        clear.click(handle_clear, outputs=[chatbot, msg, citations_display])

        # Citations display
        gr.Markdown("#### 📚 Citations")

        # Example questions
        gr.Examples(
            examples=[
                "What is Digital Security Act?",
                "What are penalties mentioned in the act?",
                "How to file a domestic violence complaint?",
                "What are the labor rights in Bangladesh?",
                "Explain the Child Marriage Act 2017",
            ],
            inputs=msg,
            label="Example Questions",
        )

    def _format_citations(self, citations: list, sources: list) -> str:
        """Format citations for display in the UI."""
        if not citations and not sources:
            return ""

        lines = ["**Sources:**"]

        # Add unique citations
        seen = set()
        for citation in citations:
            citation_str = citation.to_string()
            if citation_str and citation_str != "Unknown source" and citation_str not in seen:
                seen.add(citation_str)
                lines.append(f"- {citation_str}")

        # Add source references if no structured citations
        if len(seen) == 0 and sources:
            for _i, source in enumerate(sources[:3]):
                if source.citation and source.citation.to_string() != "Unknown source":
                    cite_str = source.citation.to_string()
                    if cite_str not in seen:
                        seen.add(cite_str)
                        lines.append(f"- {cite_str}")

        if len(lines) == 1:
            return ""

        return "\n".join(lines)

    def _build_summarizer_tab(self) -> None:
        """Build the PDF summarizer tab."""
        gr.Markdown("### Upload a PDF to get an AI-generated summary")

        with gr.Row():
            with gr.Column(scale=1):
                pdf_input = gr.File(
                    label="Upload PDF Document",
                    file_types=[".pdf"],
                    type="filepath",
                )

                summarize_btn = gr.Button("Generate Summary", variant="primary", size="lg")

                gr.Markdown(
                    "**Supported:** PDF files up to 50MB. "
                    "Large documents will be processed in chunks."
                )

            with gr.Column(scale=2):
                summary_output = gr.Textbox(
                    label="Document Summary",
                    lines=20,
                    placeholder="Upload a PDF and click 'Generate Summary' to see the AI-generated summary here...",
                    show_copy_button=True,
                )

        def handle_summarize(pdf_file: str | None) -> str:
            if pdf_file is None:
                return "Please upload a PDF file."

            try:
                result = self.app.summarize_uploaded_pdf(pdf_file)
                return result.summary
            except Exception as e:
                logger.error(f"Summarization error: {e}")
                return f"Error processing PDF: {str(e)}"

        summarize_btn.click(
            handle_summarize,
            inputs=pdf_input,
            outputs=summary_output,
        )

    def _build_case_search_tab(self) -> None:
        """Build the case similarity search tab."""
        gr.Markdown("### Find similar legal cases and precedents")

        with gr.Row():
            with gr.Column(scale=1):
                case_query = gr.Textbox(
                    label="Search Query",
                    placeholder="Enter legal terms or case description (e.g., 'domestic violence case')",
                    lines=4,
                )

                search_btn = gr.Button("Search Similar Cases", variant="primary", size="lg")

                top_k = gr.Slider(
                    minimum=1,
                    maximum=10,
                    value=5,
                    step=1,
                    label="Number of Results",
                )

            with gr.Column(scale=2):
                case_results = gr.Textbox(
                    label="Similar Cases Found",
                    lines=30,
                    placeholder="Enter a search query and click 'Search Similar Cases' to find relevant legal precedents...",
                    show_copy_button=True,
                )

        def handle_case_search(query: str, k: int) -> str:
            if not query.strip():
                return "Please enter a search query."

            try:
                results = self.app.search_cases(query, top_k=int(k))

                if not results:
                    return "No similar cases found."

                output = f"**Similar Cases for: '{query}'** ({len(results)} found)\n\n"

                def meta(key: str) -> str:
                    value = case.metadata.get(key)
                    return str(value) if value else "N/A"

                for i, case in enumerate(results, 1):
                    output += f"### {i}. {meta('title')}\n\n"
                    output += (
                        f"**Similarity:** {case.similarity_score:.1%}  \n"
                        f"**Court:** {meta('court')}  \n"
                        f"**Case:** {meta('case_reference')}  \n"
                        f"**Date:** {meta('date')}  \n"
                        f"**Category:** {meta('category')}\n\n"
                    )
                    text = case.case_text.strip()
                    output += f"{text[:4000]}{'...' if len(text) > 4000 else ''}\n\n"
                    output += f"*Source: {case.source}*\n"
                    output += "-" * 80 + "\n\n"

                return output

            except Exception as e:
                logger.error(f"Case search error: {e}")
                return f"Error searching cases: {str(e)}"

        search_btn.click(
            handle_case_search,
            inputs=[case_query, top_k],
            outputs=case_results,
        )

        # Example queries
        gr.Examples(
            examples=[
                "domestic violence case legal precedent",
                "property dispute inheritance law",
                "contract breach commercial law",
                "cyber crime digital security act",
                "labor rights termination dispute",
            ],
            inputs=case_query,
            label="Example Queries",
        )

    def _health_check(self) -> dict:
        """Perform health check."""
        results = self.app.health_check()
        return {
            "status": "healthy" if all(r.status == "healthy" for r in results) else "degraded",
            "components": [
                {
                    "component": r.component,
                    "status": r.status,
                    "message": r.message,
                    "details": r.details,
                }
                for r in results
            ],
        }

    def _get_custom_css(self) -> str:
        """Get custom CSS for the interface."""
        return """
        .gradio-container {
            max-width: 1200px !important;
        }
        .chatbot .message.user {
            background-color: #e3f2fd !important;
        }
        .chatbot .message.bot {
            background-color: #f5f5f5 !important;
        }
        .markdown {
            line-height: 1.6;
        }
        """

    def launch(self, **kwargs) -> None:
        """Launch the Gradio interface."""
        if self.demo is None:
            self.build_interface()

        if not self._queued:
            self.demo.queue(default_concurrency_limit=2)
            self._queued = True

        # Default launch parameters
        launch_kwargs: dict[str, Any] = {
            "server_name": settings.GRADIO_HOST,
            "server_port": settings.GRADIO_PORT,
            "share": settings.GRADIO_SHARE,
            "debug": settings.GRADIO_DEBUG,
        }

        # Override with provided kwargs
        launch_kwargs.update(kwargs)

        # Handle authentication
        if settings.GRADIO_AUTH:
            username, password = settings.GRADIO_AUTH.split(":", 1)
            launch_kwargs["auth"] = (username, password)

        logger.info(f"Launching Gradio on {launch_kwargs['server_name']}:{launch_kwargs['server_port']}")
        assert self.demo is not None
        self.demo.launch(**launch_kwargs)  # type: ignore[arg-type]
