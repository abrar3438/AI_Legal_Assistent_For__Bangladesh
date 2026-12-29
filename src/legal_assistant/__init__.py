"""AI Legal Assistant for Bangladesh - A RAG-based legal information system."""

__version__ = "1.0.0"
__author__ = "AI Legal Assistant Team"
__description__ = "AI-powered legal aid system for Bangladesh law"

from .api.app import LegalAssistantApp
from .config.settings import settings

__all__ = ["settings", "LegalAssistantApp"]
