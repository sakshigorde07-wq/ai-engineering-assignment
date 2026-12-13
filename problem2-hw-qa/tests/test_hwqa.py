"""Tests for the hardware Q&A assistant. Run: pytest tests/ -v

Tool tests exercise the real (read-only) inspection commands on the machine
they run on — they assert structure, not specific hardware values, so they
pass on any Linux box.
"""
import os
import sys

# No LLM key → deterministic paths only.
os.environ.pop("OPENAI_API_KEY", None)
os.environ.pop("OPENAI_BASE_URL", None)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import hwqa.tools  # noqa: F401,E402  (registers tools)
from hwqa.cli import parse_tool_args, tool_result_payload  # noqa: E402
from hwqa.fallback import _tools_for, respond  # noqa: E402
from hwqa.llm import LLMClient  # noqa: E402
from hwqa.safety import SAFE_NAME, call_tool, run_cmd  # noqa: E402


# ---------------------------------------------------------------- safety

def test_unknown_tool_returns_error_not_exception():
    out = call_tool("rm_rf_everything")
    assert "error" in out


def test_device_arg_validated():
    assert "error" in call_tool("get_disk_info", {"device": "../../etc/passwd"})
    assert "error" in call_tool("get_disk_info", {"device": "a b"})


def test_safe_name_pattern():
    assert SAFE_NAME.match("nvme0n1")
    assert SAFE_NAME.match("sda")
    assert not SAFE_NAME.match("../x")
    assert not SAFE_NAME.match("a;b")
    assert not SAFE_NAME.match("")


def test_all_tools_schema_valid():
    from hwqa.safety import tool_schemas
    for s in tool_schemas():
        assert s["type"] == "function"
        assert s["function"]["name"]
        assert s["function"]["parameters"]["type"] == "object"


# ---------------------------------------------------------------- tools

def test_cpu_info():
    d = call_tool("get_cpu_info")
    assert d.get("logical_cpus", 0) > 0
    assert d.get("model name") or d.get("Model") or d.get("Processor")


def test_memory_info():
    d = call_tool("get_memory_info")
    assert d["installed"]["total_gb"] > 0


def test_disk_info_structure():
    d = call_tool("get_disk_info")
    assert "disks" in d
    if d["disks"]:
        assert any(x in d["disks"][0]["media"] for x in
                   ("nvme", "ssd", "hdd", "unknown"))


def test_os_info():
    d = call_tool("get_os_info")
    assert d.get("name") or d.get("pretty_name")


def test_battery_info_shape():
    d = call_tool("get_battery_info")
    assert "batteries" in d  # empty list on desktops is fine


# ---------------------------------------------------------------- fallback

def test_fallback_ram_question():
    text, used = respond("how much RAM do I have?")
    assert "get_memory_info" in used
    assert "GB" in text


def test_fallback_gpu_question():
    _, used = respond("what GPU do I have?")
    assert "get_gpu_info" in used


def test_fallback_distro_phrasings():
    """Every common way of asking about the Linux distro hits get_os_info."""
    for q in ["what linux distro am I running?",
              "which distribution is this?",
              "what OS version do I have?",
              "am I on ubuntu or fedora?",
              "what kernel am I running?"]:
        tools, kind = _tools_for(q)
        assert "get_os_info" in tools or kind == "os", q


def test_fallback_unrelated_question():
    text, used = respond("what is the meaning of life?")
    assert used == []
    assert "hardware" in text.lower()


def test_llm_client_unavailable_without_key():
    assert LLMClient().available is False


# ---------------------------------------------------------------- cli helpers

def test_parse_tool_args_variants():
    assert parse_tool_args('{"device": "sda"}') == {"device": "sda"}
    assert parse_tool_args({"device": "sda"}) == {"device": "sda"}  # dict passthrough
    assert parse_tool_args("") == {}
    assert parse_tool_args(None) == {}
    assert parse_tool_args("not json") == {}
    assert parse_tool_args('["a"]') == {}  # non-dict JSON → {}


def test_tool_result_payload_always_valid_json():
    import json
    big = {"data": "x" * 50000, "nested": {"s": "y" * 9000}}
    payload = tool_result_payload(big)
    parsed = json.loads(payload)  # must not raise
    assert len(payload) <= 8100
    assert parsed.get("_truncated") or "data" in parsed


def test_run_cmd_locale_is_c():
    rc, out, _ = run_cmd(["printenv", "LC_ALL"])
    assert rc == 0 and out.strip() == "C"


def test_os_info_omits_hostname():
    import socket
    d = call_tool("get_os_info")
    assert socket.gethostname() not in (d.get("kernel") or "")
