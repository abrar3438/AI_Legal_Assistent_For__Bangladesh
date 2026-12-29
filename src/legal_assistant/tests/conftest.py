"""Test configuration and fixtures."""

import os
import sys
from pathlib import Path

import pytest

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# Set test environment variables
os.environ.setdefault("GROQ_API_KEY", "test_key_for_testing")
os.environ.setdefault("LOG_LEVEL", "DEBUG")


@pytest.fixture(scope="session")
def test_settings():
    """Provide test settings."""
    from legal_assistant.config.settings import Settings

    return Settings(
        GROQ_API_KEY="test_key",
        GRADIO_DEBUG=True,
        LOG_LEVEL="DEBUG",
    )
