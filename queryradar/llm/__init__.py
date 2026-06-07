from .base import LLMClient, Usage
from .stub import StubLLM
from .openai_client import OpenAIClient
from .gemini_client import GeminiClient

def make_client(provider="stub", model=None):
    """One string picks the backend; agents never change.
    provider in {"stub","openai","gemini"}. Any other is a drop-in: implement
    LLMClient and register it here."""
    p = provider.lower()
    if p == "stub": return StubLLM()
    cls = {"openai": OpenAIClient, "gemini": GeminiClient}.get(p)
    if not cls: raise ValueError(f"unknown provider {provider!r}; choose stub/openai/gemini")
    return cls(model=model or {"openai": "gpt-4o", "gemini": "gemini-2.0-flash"}[p])

__all__ = ["LLMClient","Usage","StubLLM","OpenAIClient","GeminiClient","make_client"]
