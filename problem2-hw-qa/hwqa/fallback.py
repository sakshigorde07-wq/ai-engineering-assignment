"""Deterministic fallback responder.

Used when no LLM endpoint is configured. It maps question keywords to the
relevant inspection tools, runs them, and composes a plain-language answer
from the structured data — the same data the LLM would see. This keeps the
whole pipeline demonstrable offline while still exercising the tool layer.
"""
from __future__ import annotations

import re
from typing import Any

from .safety import call_tool

_RULES: list[tuple[re.Pattern, list[str], str]] = [
    (re.compile(r"\b(ram|memory|mem|how much (ram|memory)|slots?|dimms?|upgrade|add more)\b", re.I),
     ["get_memory_info"], "memory"),
    (re.compile(r"\b(gpu|graphics|vga|nvidia|radeon|video card|vram)\b", re.I),
     ["get_gpu_info"], "gpu"),
    (re.compile(r"\b(ssd|nvme|disk|storage|hdd|drive|hard ?drive|is my .*(ssd|nvme))\b", re.I),
     ["get_disk_info"], "disk"),
    (re.compile(r"\b(cpu|processor|cores?|threads?|laptop chip|ryzen|intel|amd)\b", re.I),
     ["get_cpu_info"], "cpu"),
    (re.compile(r"\b(battery|charge|power|laptop battery|health)\b", re.I),
     ["get_battery_info"], "battery"),
    (re.compile(r"\b(os|operating system|kernel|distro\w*|distribution|"
                r"ubuntu|debian|fedora|arch( linux)?|linux mint|mint|"
                r"what linux|which linux|version of (linux|ubuntu)|"
                r"os version)\b", re.I),
     ["get_os_info"], "os"),
]


def _tools_for(question: str) -> tuple[list[str], str | None]:
    """Follow-ups like 'and the GPU?' still match on keywords; a bare
    'and what about X' falls through to the same keyword scan."""
    for pat, tools, kind in _RULES:
        if pat.search(question):
            return tools, kind
    if re.search(r"\b(screen|display|monitor|resolution|wi-?fi|bluetooth|webcam|"
                 r"camera|speakers?|audio|keyboard|touchpad|usb|fans?|temperature)\b",
                 question, re.I):
        return [], "unsupported"
    # Default: broad snapshot for vague questions.
    if re.search(r"\b(specs?|hardware|system|machine|laptop|computer)\b",
                 question, re.I):
        return ["get_system_summary"], "summary"
    return [], None


def _answer_memory(d: dict) -> str:
    inst = d.get("installed") or {}
    parts = []
    if inst.get("total_gb"):
        parts.append(f"You have about {inst['total_gb']} GB of RAM installed"
                     + (f" ({inst['available_gb']} GB currently available)."
                        if inst.get("available_gb") else "."))
    dimm = d.get("dimm_info") or {}
    if dimm.get("available"):
        pop = dimm.get("populated_dimms") or []
        slots = dimm.get("slot_count")
        if slots:
            parts.append(f"{len(pop)} of {slots} DIMM slots are populated.")
        elif pop:
            parts.append(f"{len(pop)} DIMM module(s) detected.")
        sizes = [p.get("size") for p in pop if p.get("size")]
        speeds = [p.get("speed_mts") for p in pop if p.get("speed_mts")]
        if sizes:
            parts.append("Module sizes: " + ", ".join(sizes) + ".")
        if speeds:
            parts.append(f"Speeds: {min(speeds)}–{max(speeds)} MT/s.")
        if dimm.get("max_capacity"):
            parts.append(f"The board reports a maximum capacity of {dimm['max_capacity']}.")
        else:
            parts.append("Maximum capacity isn't exposed without root "
                         "(dmidecode needs sudo).")
    else:
        parts.append("DIMM slot details need root access (dmidecode); "
                     "installed total is still accurate.")
    return " ".join(parts) or "I couldn't determine memory details."


def _answer_gpu(d: dict) -> str:
    gpus = d.get("gpus") or []
    if not gpus:
        return d.get("note", "No GPU information found.")
    lines = []
    for g in gpus:
        name = g.get("name") or g.get("model") or g.get("raw")
        extra = []
        if g.get("vram"):
            extra.append(f"{g['vram']} VRAM")
        if g.get("driver"):
            extra.append(f"driver {g['driver']}")
        lines.append(f"- {name}" + (f" ({', '.join(extra)})" if extra else ""))
    return "GPUs detected:\n" + "\n".join(lines)


def _answer_disk(d: dict) -> str:
    disks = d.get("disks") or []
    if not disks:
        return "No disks found."
    lines = []
    for disk in disks:
        media = disk.get("media", "unknown")
        kind = {"nvme": "NVMe SSD", "ssd": "SSD", "hdd": "hard disk drive",
                "unknown": "disk"}.get(media, media)
        line = f"- {disk.get('name')}: {disk.get('size')} — {kind}"
        if disk.get("model"):
            line += f" ({disk['model'].strip()})"
        mounts = [p.get("mountpoints") for p in disk.get("partitions", [])
                  if p.get("mountpoints")]
        flat = [m for mp in mounts for m in (mp if isinstance(mp, list) else [mp]) if m]
        if flat:
            line += f", mounted at {', '.join(flat)}"
        lines.append(line)
    return "Storage devices:\n" + "\n".join(lines)


def _answer_cpu(d: dict) -> str:
    name = d.get("model name") or d.get("Model") or d.get("Processor")
    if not name:
        return "I couldn't read CPU info."
    parts = [f"CPU: {name}."]
    if d.get("physical_cores") and d.get("logical_cpus"):
        parts.append(f"{d['physical_cores']} physical cores / "
                     f"{d['logical_cpus']} threads.")
    if d.get("max_mhz"):
        parts.append(f"Max clock {float(d['max_mhz']):.2f} MHz.".replace(".00 MHz", " MHz"))
    if d.get("virtualization"):
        parts.append(f"Virtualization: {d['virtualization']}.")
    return " ".join(parts)


def _answer_battery(d: dict) -> str:
    bats = d.get("batteries") or []
    if not bats:
        return d.get("note", "No battery detected — this looks like a desktop.")
    b = bats[0]
    parts = []
    if b.get("capacity_pct"):
        parts.append(f"Charge: {b['capacity_pct']}% ({b.get('status', 'unknown')}).")
    if b.get("health_pct"):
        parts.append(f"Battery health: ~{b['health_pct']}% of design capacity.")
    if b.get("cycle_count"):
        parts.append(f"Cycle count: {b['cycle_count']}.")
    return " ".join(parts) or "Battery present but details unavailable."


def _answer_os(d: dict) -> str:
    name = d.get("pretty_name") or " ".join(
        x for x in (d.get("name"), d.get("version")) if x)
    text = f"OS: {name}." if name else "OS info unavailable."
    if d.get("kernel"):
        text += f" Kernel: {d['kernel']}."
    return text


def _summary_text(s: dict) -> str:
    parts = [_answer_os(s.get("os") or {})]
    if s.get("cpu_model"):
        parts.append(f"CPU: {s['cpu_model']}.")
    mem = s.get("memory") or {}
    if mem.get("total_gb"):
        parts.append(f"RAM ~{mem['total_gb']} GB total.")
    if s.get("disk_count") is not None:
        parts.append(f"{s['disk_count']} disk device(s).")
    return " ".join(parts)


_ANSWERERS = {"memory": _answer_memory, "gpu": _answer_gpu, "disk": _answer_disk,
              "cpu": _answer_cpu, "battery": _answer_battery, "os": _answer_os}


def respond(question: str) -> tuple[str, list[str]]:
    """Return (answer_text, tool_names_used)."""
    tools, kind = _tools_for(question)
    if kind == "unsupported":
        return "I don't know: I have no inspection tool for that.", []
    if not tools:
        return ("I can answer questions about this machine's hardware — CPU, "
                "RAM, disks/SSD, GPU, battery, OS. What would you like to know?",
                [])
    results = {name: call_tool(name) for name in tools}
    if kind == "summary":
        return _summary_text(results.get("get_system_summary", {})), list(results)
    # RAM answers stand alone — no unused extra tool calls.
    merged = results[tools[0]]
    answer = _ANSWERERS.get(kind, lambda d: str(d))(merged)
    return answer, list(results)
