"""LLM client for the hardware assistant.

Supports any OpenAI-compatible chat-completions endpoint:
  - OpenAI:        OPENAI_API_KEY, OPENAI_BASE_URL (optional), OPENAI_MODEL
  - Ollama/local:  OPENAI_BASE_URL=http://localhost:11434/v1, OPENAI_MODEL=llama3.1
  - Anything else compatible (vLLM, LiteLLM, ...)

If no API key/base URL is configured, `available` is False and the CLI falls
back to the deterministic responder in fallback.py.
"""
from __future__ import annotations

import json
import os
from typing import Any

import httpx

SYSTEM_PROMPT = """You are a hardware assistant running locally on a Linux laptop.
You answer questions about THIS machine's hardware (CPU, RAM, disks, GPU,
battery, OS) using only the inspection tools provided.

Rules:
- NEVER guess specs. Always call tools to get facts; base every claim on tool output.
- If a tool reports missing data, permissions, or an error, say so plainly
  (e.g. "that needs root; run with --sudo or check dmidecode permissions").
- If the data genuinely isn't available, say "I don't know" rather than guessing.
- For requests needing root (e.g. dmidecode), tell the user to restart with
  --sudo or HWQA_SUDO=1 — do not invent the data.
- Keep answers short and plain-language. Convert bytes/KB to GB where useful.
- For follow-up questions, use conversation history for context.
- You may call multiple tools; call them in parallel when independent."""


class LLMError(Exception):
    pass


class LLMClient:
    def __init__(self, model: str | None = None,
                 base_url: str | None = None,
                 api_key: str | None = None,
                 timeout: float = 60.0):
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        self.base_url = (base_url or os.environ.get(
            "OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.timeout = timeout
        # Local servers (Ollama etc.) don't need a real key.
        self._local = any(h in self.base_url for h in
                          ("localhost", "127.0.0.1", "0.0.0.0"))

    @property
    def available(self) -> bool:
        return bool(self.api_key) or self._local

    def chat(self, messages: list[dict], tools: list[dict],
             tool_choice: str = "auto") -> dict[str, Any]:
        """One chat-completions round. Returns the raw `message` object."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": tool_choice,
        }
        try:
            r = httpx.post(f"{self.base_url}/chat/completions",
                           json=payload, headers=headers,
                           timeout=self.timeout)
        except httpx.HTTPError as e:
            raise LLMError(f"request failed: {e}") from e
        if r.status_code != 200:
            raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        try:
            return data["choices"][0]["message"]
        except (KeyError, IndexError) as e:
            raise LLMError(f"unexpected response shape: {json.dumps(data)[:300]}") from e
