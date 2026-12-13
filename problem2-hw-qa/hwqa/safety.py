"""Safe execution of system-inspection commands.

Every command the assistant can run is defined statically in tools.py as a
fixed argv list. There is no shell, no string interpolation of user input,
and every argv element is either a literal or validated against a strict
pattern before use.
"""
from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from typing import Any, Callable

COMMAND_TIMEOUT = 10


def run_cmd(argv: list[str], timeout: int = COMMAND_TIMEOUT) -> tuple[int, str, str]:
    """Run a fixed argv list with no shell. Returns (rc, stdout, stderr).

    LC_ALL=C keeps tool output (lscpu etc.) in English regardless of the
    user's locale, so parsers don't break on localized labels.
    """
    env = {**os.environ, "LC_ALL": "C"}
    # Least privilege: only dmidecode is ever elevated.
    if os.environ.get("HWQA_SUDO") == "1" and argv[0] == "dmidecode":
        argv = ["sudo", "-n", *argv]
    try:
        p = subprocess.run(
            argv,
            shell=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
        return p.returncode, p.stdout, p.stderr
    except FileNotFoundError:
        return 127, "", f"command not found: {argv[0]}"
    except subprocess.TimeoutExpired:
        return 124, "", f"command timed out: {' '.join(argv)}"


# Anything an LLM (or user) supplies as a "device" argument must match this
# before it is allowed near a command line. Device names (nvme0n1, sda,
# mmcblk0p1, loop0) are alphanumeric — no dots or slashes, so path traversal
# is impossible by construction.
SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def which(name: str) -> bool:
    import shutil

    return shutil.which(name) is not None


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON-schema for arguments
    func: Callable[..., dict[str, Any]]


TOOLS: dict[str, Tool] = {}


def tool(name: str, description: str, parameters: dict[str, Any] | None = None):
    def deco(func):
        TOOLS[name] = Tool(name=name, description=description,
                           parameters=parameters or {"type": "object", "properties": {}},
                           func=func)
        return func

    return deco


def tool_schemas() -> list[dict[str, Any]]:
    """OpenAI-style tool definitions."""
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            },
        }
        for t in TOOLS.values()
    ]


def call_tool(name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    """Dispatch a tool call. Always returns a JSON-serialisable dict."""
    t = TOOLS.get(name)
    if t is None:
        return {"error": f"unknown tool: {name}"}
    try:
        return t.func(**(arguments or {}))
    except TypeError as e:
        return {"error": f"bad arguments for {name}: {e}"}
    except Exception as e:  # never crash the chat loop on a tool failure
        return {"error": f"{name} failed: {e}"}
