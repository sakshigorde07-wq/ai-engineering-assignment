"""Hardware Q&A assistant for Linux laptops.

A local CLI chatbot that answers questions about the machine's hardware by
calling a small set of allow-listed, read-only inspection tools. An LLM
(OpenAI-compatible API or local Ollama) decides which tools to call; a
deterministic fallback keeps the demo working without an API key.
"""
