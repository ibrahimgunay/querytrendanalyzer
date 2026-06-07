"""OpenAI client (stdlib urllib only) with chat + embeddings. Reads OPENAI_API_KEY."""
from __future__ import annotations
import json, os, urllib.request, urllib.error
from .base import LLMClient, Usage

class OpenAIClient(LLMClient):
    def __init__(self, model="gpt-4o", api_key=None):
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
    def complete_json(self, system, prompt, intent="", media=None):
        if not self.api_key: raise RuntimeError("OPENAI_API_KEY not set; use StubLLM offline")
        body = {"model": self.model, "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": prompt}]}
        req = urllib.request.Request("https://api.openai.com/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                out = json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"OpenAI API error {e.code}: {e.read().decode()[:200]}")
        u = out.get("usage", {})
        return (json.loads(out["choices"][0]["message"]["content"]),
                Usage(u.get("prompt_tokens", 0), u.get("completion_tokens", 0)))
    def embed(self, texts: list[str]) -> list[list[float]]:
        if not self.api_key: raise RuntimeError("OPENAI_API_KEY not set")
        body = {"model": "text-embedding-3-small", "input": texts}
        req = urllib.request.Request("https://api.openai.com/v1/embeddings",
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=90) as r:
            return [d["embedding"] for d in json.loads(r.read())["data"]]
