"""Provider-agnostic LLM interface. Agents depend on this, never on a vendor."""
from __future__ import annotations
from dataclasses import dataclass

@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

class LLMClient:
    def complete_json(self, system: str, prompt: str, intent: str = "",
                      media: list | None = None) -> tuple[dict, Usage]:
        raise NotImplementedError
