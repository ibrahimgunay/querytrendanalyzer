"""Google Gemini client (stdlib urllib only). Reads GOOGLE_API_KEY."""
from __future__ import annotations
import json, os, urllib.request
from .base import LLMClient, Usage

class GeminiClient(LLMClient):
    def __init__(self, model="gemini-2.0-flash", api_key=None):
        self.model = model
        self.api_key = api_key or os.environ.get("GOOGLE_API_KEY", "")
    def complete_json(self, system, prompt, intent="", media=None):
        if not self.api_key: raise RuntimeError("GOOGLE_API_KEY not set; use StubLLM offline")
        url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
               f"{self.model}:generateContent?key={self.api_key}")
        body = {"system_instruction": {"parts": [{"text": system}]},
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"response_mime_type": "application/json"}}
        req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=90) as r:
            out = json.loads(r.read())
        return json.loads(out["candidates"][0]["content"]["parts"][0]["text"]), Usage()
