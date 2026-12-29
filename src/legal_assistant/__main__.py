"""Main entry point for AI Legal Assistant."""

import logging
import sys

from .api.app import LegalAssistantApp
from .config.settings import settings
from .ui.gradio_app import LegalAssistantUI


def setup_logging() -> None:
    """Configure application logging."""
    log_format = settings.LOG_FORMAT
    log_level = getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO)

    # Create logs directory
    settings.LOGS_DIR.mkdir(parents=True, exist_ok=True)

    # Configure root logger
    logging.basicConfig(
        level=log_level,
        format=log_format,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(settings.LOGS_DIR / "app.log", encoding="utf-8"),
        ],
    )

    # Set specific loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("gradio").setLevel(logging.INFO)


def main() -> None:
    """Main application entry point."""
    setup_logging()
    logger = logging.getLogger(__name__)

    logger.info("Starting AI Legal Assistant for Bangladesh")

    # Validate required configuration
    if not settings.GROQ_API_KEY:
        logger.error("GROQ_API_KEY environment variable is required")
        logger.error("Please set GROQ_API_KEY in your .env file or environment")
        sys.exit(1)

    try:
        # Initialize application
        app = LegalAssistantApp()
        app.initialize()

        # Build and launch UI
        ui = LegalAssistantUI(app)
        ui.build_interface()
        ui.launch()

    except KeyboardInterrupt:
        logger.info("Application stopped by user")
    except Exception as e:
        logger.error(f"Application error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
