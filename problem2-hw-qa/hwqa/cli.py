"""CLI chat loop for the hardware assistant.

Usage:
    python -m hwqa.cli            # chat
    python -m hwqa.cli --once "is my SSD NVMe?"
    HWQA_SUDO=1 python -m hwqa.cli   # prefix inspection commands with sudo -n

With an OpenAI-compatible endpoint configured (OPENAI_API_KEY or a local
Ollama at OPENAI_BASE_URL=http://localhost:11434/v1) the LLM drives the
tool-calling loop. Without one, a deterministic fallback answers from the
same tool data.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import hwqa.tools  # noqa: F401  (registers tools)
from .fallback import respond as fallback_respond
from .llm import LLMClient, LLMError, SYSTEM_PROMPT
from .safety import call_tool, tool_schemas

MAX_TOOL_ROUNDS = 6


MAX_TOOL_RESULT_CHARS = 8000
MAX_STRING_FIELD = 500


def _truncate_value(v, depth: int = 0):
    """Recursively cap strings so the result always stays valid JSON."""
    if isinstance(v, str):
        return v if len(v) <= MAX_STRING_FIELD else v[:MAX_STRING_FIELD] + "…"
    if isinstance(v, dict):
        return {k: _truncate_value(x, depth + 1) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_truncate_value(x, depth + 1) for x in v]
    return v


def tool_result_payload(result: dict) -> str:
    """Serialise a tool result for the model. If it exceeds the budget,
    return a *valid* JSON document flagged as truncated — never a raw
    string slice that would be unparseable."""
    s = json.dumps(result)
    if len(s) <= MAX_TOOL_RESULT_CHARS:
        return s
    trimmed = _truncate_value(result)
    s = json.dumps(trimmed)
    if len(s) <= MAX_TOOL_RESULT_CHARS:
        return s
    return json.dumps({"_truncated": True,
                       "note": "result too large; fields capped",
                       "data": trimmed})[:MAX_TOOL_RESULT_CHARS]


def parse_tool_args(raw) -> dict:
    """Tool-call arguments may arrive as a JSON string, an already-parsed
    dict (some local servers), or garbage. Always return a dict."""
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except (json.JSONDecodeError, TypeError):
        return {}


def _maybe_sudo() -> None:
    """--sudo is shorthand for HWQA_SUDO=1 (read by safety.run_cmd)."""
    if "--sudo" in sys.argv:
        os.environ["HWQA_SUDO"] = "1"


def llm_answer(client: LLMClient, question: str,
               history: list[dict]) -> tuple[str, list[str]]:
    """Run the tool-calling loop. Returns (answer, tools_used)."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, *history,
                {"role": "user", "content": question}]
    schemas = tool_schemas()
    used: list[str] = []

    for _ in range(MAX_TOOL_ROUNDS):
        msg = client.chat(messages, schemas)
        messages.append(msg)
        calls = msg.get("tool_calls") or []
        if not calls:
            return (msg.get("content") or "").strip() or "(no answer)", used
        for c in calls:
            fn = c.get("function", {})
            name = fn.get("name", "")
            args = parse_tool_args(fn.get("arguments"))
            result = call_tool(name, args)
            used.append(name)
            messages.append({
                "role": "tool",
                "tool_call_id": c.get("id", name),
                "content": tool_result_payload(result),
            })
    # Out of rounds: force a final answer without tools.
    messages.append({"role": "user",
                     "content": "Answer now using only the tool results above."})
    msg = client.chat(messages, schemas, tool_choice="none")
    return (msg.get("content") or "").strip() or "(no answer)", used


def main() -> int:
    ap = argparse.ArgumentParser(description="Local hardware Q&A assistant")
    ap.add_argument("--once", metavar="QUESTION",
                    help="answer a single question and exit")
    ap.add_argument("--model", default=None, help="override model name")
    ap.add_argument("--base-url", default=None,
                    help="OpenAI-compatible base URL (e.g. Ollama)")
    ap.add_argument("--sudo", action="store_true",
                    help="run inspection commands via sudo -n (for dmidecode)")
    args = ap.parse_args()

    _maybe_sudo()
    client = LLMClient(model=args.model, base_url=args.base_url)
    mode = "LLM" if client.available else "fallback (no LLM configured)"

    if args.once:
        if client.available:
            try:
                ans, used = llm_answer(client, args.once, [])
            except KeyboardInterrupt:
                print("\n[interrupted]", file=sys.stderr)
                return 130
            except LLMError as e:
                print(f"[LLM error: {e} — falling back]", file=sys.stderr)
                ans, used = fallback_respond(args.once)
        else:
            ans, used = fallback_respond(args.once)
        print(ans)
        if used:
            print(f"\n[tools: {', '.join(used)}]", file=sys.stderr)
        return 0

    print("Hardware Q&A — local assistant")
    print(f"mode: {mode} | model: {client.model if client.available else '-'}")
    print("commands: /tools /quit — Ctrl-C to exit\n")
    print("Note: dmidecode data (DIMM slots, max RAM) needs root. "
          "Restart with HWQA_SUDO=1 for full detail.\n")

    history: list[dict] = []
    while True:
        try:
            q = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            return 0
        if not q:
            continue
        if q in ("/quit", "/exit", "exit", "quit"):
            return 0
        if q == "/tools":
            from .safety import TOOLS
            for name, t in TOOLS.items():
                print(f"  {name}: {t.description}")
            continue

        if client.available:
            try:
                ans, used = llm_answer(client, q, history)
            except KeyboardInterrupt:
                print("\n[interrupted — still in fallback-capable mode]")
                ans, used = fallback_respond(q)
            except LLMError as e:
                print(f"[LLM error: {e} — using fallback]", file=sys.stderr)
                ans, used = fallback_respond(q)
            history.append({"role": "user", "content": q})
            history.append({"role": "assistant", "content": ans})
            history = history[-20:]
        else:
            ans, used = fallback_respond(q)
        print(f"hw> {ans}")
        if used:
            print(f"     [tools: {', '.join(used)}]")


if __name__ == "__main__":
    raise SystemExit(main())
