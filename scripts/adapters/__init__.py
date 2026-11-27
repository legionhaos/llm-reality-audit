"""Protocol adapters for LLM Reality Audit."""

from scripts.adapters.base import BaseAdapter
from scripts.adapters.openai_chat import OpenAIChatAdapter
from scripts.adapters.openai_responses import OpenAIResponsesAdapter
from scripts.adapters.anthropic import AnthropicAdapter
from scripts.adapters.gemini import GeminiAdapter
from scripts.adapters.detector import create_adapter, detect_protocol

__all__ = [
    "BaseAdapter",
    "OpenAIChatAdapter",
    "OpenAIResponsesAdapter",
    "AnthropicAdapter",
    "GeminiAdapter",
    "create_adapter",
    "detect_protocol",
]
