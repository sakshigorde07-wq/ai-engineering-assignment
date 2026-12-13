"""Allow-listed hardware-inspection tools.

Each tool runs one or more fixed, read-only commands and normalises the raw
output into structured JSON. Missing commands or permission errors are
reported as data, not exceptions, so the model can say "I don't know".
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from .safety import SAFE_NAME, run_cmd, tool, which


# ---------------------------------------------------------------- helpers

def _read(path: str) -> str | None:
    try:
        return Path(path).read_text(errors="replace")
    except OSError:
        return None


def _os_release() -> dict[str, str]:
    out: dict[str, str] = {}
    text = _read("/etc/os-release") or ""
    for line in text.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"')
    return out


def _missing(*cmds: str) -> dict | None:
    missing = [c for c in cmds if not which(c)]
    if missing:
        return {"available": False, "missing_tools": missing,
                "note": "install the listed package(s) for full data"}
    return None


# ---------------------------------------------------------------- CPU

@tool(
    "get_cpu_info",
    "CPU model, architecture, core/thread counts, frequency, virtualization.",
    {"type": "object", "properties": {}},
)
def get_cpu_info() -> dict:
    info: dict = {"source": []}
    cpuinfo = _read("/proc/cpuinfo") or ""
    fields: dict[str, str] = {}
    for line in cpuinfo.splitlines()[:60]:
        if ":" in line:
            k, v = line.split(":", 1)
            fields.setdefault(k.strip(), v.strip())
    for k in ("model name", "Model", "Processor", "cpu family", "model",
              "stepping", "cpu MHz", "bogomips", "flags"):
        if k in fields:
            info[k] = fields[k]
    core_ids = {l.split(":", 1)[1].strip() for l in cpuinfo.splitlines()
                if l.startswith("core id")}
    info["physical_cores"] = len(core_ids) if core_ids else None
    info["logical_cpus"] = os.cpu_count()
    # lscpu adds cache sizes and MHz cleanly when present.
    if which("lscpu"):
        rc, out, _ = run_cmd(["lscpu"])
        if rc == 0:
            info["source"].append("lscpu")
            for key, pat in {
                "l1d_cache": r"L1d cache:\s*(.+)",
                "l2_cache": r"L2 cache:\s*(.+)",
                "l3_cache": r"L3 cache:\s*(.+)",
                "virtualization": r"Virtualization:\s*(.+)",
                "max_mhz": r"CPU max MHz:\s*(.+)",
                "address_sizes": r"Address sizes:\s*(.+)",
            }.items():
                m = re.search(pat, out)
                if m:
                    info[key] = m.group(1).strip()
    return info


# ---------------------------------------------------------------- Memory

def _meminfo_gb() -> dict:
    """Read /proc/meminfo directly — always present on Linux, unlike the
    procps `free` binary which may be missing on minimal distros."""
    meminfo = _read("/proc/meminfo") or ""
    total = re.search(r"MemTotal:\s+(\d+) kB", meminfo)
    avail = re.search(r"MemAvailable:\s+(\d+) kB", meminfo)
    res = {}
    if total:
        res["total_gb"] = round(int(total.group(1)) / 1024 / 1024, 2)
    if avail:
        res["available_gb"] = round(int(avail.group(1)) / 1024 / 1024, 2)
    return res


def _dmidecode_memory() -> dict | None:
    """Best-effort DIMM/slot info via dmidecode (needs root for full data)."""
    if not which("dmidecode"):
        return {"available": False, "note": "dmidecode not installed"}
    rc, out, err = run_cmd(["dmidecode", "-t", "17"], timeout=15)
    if rc != 0:
        return {"available": False,
                "note": f"dmidecode failed (needs root?): {err.strip()[:200]}"}
    slots, populated = [], []
    for block in out.split("Handle ")[1:]:
        size = re.search(r"Size:\s*(.+)", block)
        loc = re.search(r"Locator:\s*(.+)", block)
        speed = re.search(r"Configured Memory Speed:\s*(\d+)", block)
        mtype = re.search(r"Type:\s*(\w+)", block)
        mfr = re.search(r"Manufacturer:\s*(.+)", block)
        part = re.search(r"Part Number:\s*(.+)", block)
        entry = {
            "locator": loc.group(1).strip() if loc else None,
            "size": size.group(1).strip() if size else None,
            "speed_mts": int(speed.group(1)) if speed else None,
            "type": mtype.group(1) if mtype else None,
            "manufacturer": mfr.group(1).strip() if mfr else None,
            "part_number": part.group(1).strip() if part else None,
        }
        if entry["locator"] and "Not Specified" not in str(entry["locator"]):
            slots.append(entry)
        populated.append(entry)
    populated = [p for p in populated if p["size"] and "No Module" not in p["size"]
                 and p["size"] != "0 MB"]
    max_cap = None
    rc2, out2, _ = run_cmd(["dmidecode", "-t", "16"], timeout=15)
    if rc2 == 0:
        m = re.search(r"Maximum Capacity:\s*(.+)", out2)
        if m:
            max_cap = m.group(1).strip()
        mm = re.search(r"Number Of Devices:\s*(\d+)", out2)
        ndev = int(mm.group(1)) if mm else None
    else:
        ndev = len(slots) or None
    return {
        "available": True,
        "populated_dimms": populated,
        "slot_count": ndev,
        "max_capacity": max_cap,
    }


@tool(
    "get_memory_info",
    "Installed RAM (total/available), DIMM slots, per-slot modules, max capacity.",
    {"type": "object", "properties": {}},
)
def get_memory_info() -> dict:
    res = {"installed": _meminfo_gb()}
    res["dimm_info"] = _dmidecode_memory()
    # Fallback: EDAC / sysfs gives populated DIMMs without root.
    if not res["dimm_info"] or res["dimm_info"].get("available") is False:
        dimms = []
        base = Path("/sys/devices/system/edac/mc")
        if base.exists():
            for d in base.glob("mc*/dimm*"):
                size = _read(str(d / "size"))
                if size and size.strip().isdigit() and int(size.strip()) > 0:
                    # EDAC reports this in MB on most drivers, but the unit
                    # is driver-dependent — label it honestly.
                    dimms.append({"size_mb_reported": int(size.strip()),
                                  "size_unit": "driver-dependent (usually MB)",
                                  "dimm_label": d.name})
        if dimms:
            res["dimm_info"] = {"available": True, "source": "sysfs-edac",
                                "populated_dimms": dimms}
    return res


# ---------------------------------------------------------------- Disks

def _walk_lsblk(node: dict, out: list) -> None:
    out.append(node)
    for child in node.get("children") or []:
        _walk_lsblk(child, out)


@tool(
    "get_disk_info",
    "Block devices: disks, partitions, sizes, filesystem, mount points, "
    "rotational vs SSD/NVMe.",
    {"type": "object", "properties": {
        "device": {"type": "string",
                   "description": "optional device name e.g. nvme0n1 or sda"}},
    },
)
def get_disk_info(device: str | None = None) -> dict:
    if device and not SAFE_NAME.match(device):
        return {"error": "invalid device name"}
    if not which("lsblk"):
        return {"available": False, "missing_tools": ["lsblk"]}
    cols = "NAME,PATH,SIZE,TYPE,FSTYPE,MODEL,TRAN,ROTA,MOUNTPOINTS"
    argv = ["lsblk", "-J", "-o", cols]
    if device:
        argv += ["/dev/" + device.lstrip("/")]
    rc, out, err = run_cmd(argv, timeout=15)
    mountpoints_ok = True
    if rc != 0 and "MOUNTPOINTS" in (err + out):
        # util-linux < 2.37 doesn't know the MOUNTPOINTS column — retry
        # without it rather than failing the whole tool.
        mountpoints_ok = False
        argv = ["lsblk", "-J", "-o",
                "NAME,PATH,SIZE,TYPE,FSTYPE,MODEL,TRAN,ROTA"]
        if device:
            argv += ["/dev/" + device.lstrip("/")]
        rc, out, err = run_cmd(argv, timeout=15)
    if rc != 0:
        return {"error": f"lsblk failed: {err.strip()[:200]}"}
    try:
        tree = json.loads(out)
    except json.JSONDecodeError:
        return {"error": "could not parse lsblk output"}
    flat: list[dict] = []
    for dev in tree.get("blockdevices", []):
        _walk_lsblk(dev, flat)
    disks = []
    for d in flat:
        if d.get("type") == "disk" and not d.get("name", "").startswith("zram"):
            tran = (d.get("tran") or "").lower()
            rota = d.get("rota")
            is_nvme = "nvme" in (d.get("name", "") + " " +
                                 (d.get("model") or "")).lower() or tran == "nvme"
            media = "nvme" if is_nvme else ("hdd" if rota == "1" or rota is True
                                            else "ssd" if rota in ("0", False, 0)
                                            else "unknown")
            disks.append({
                "name": d.get("name"),
                "path": d.get("path"),
                "size": d.get("size"),
                "model": d.get("model"),
                "transport": tran or None,
                "media": media,
                "partitions": [
                    {"name": c.get("name"), "size": c.get("size"),
                     "fstype": c.get("fstype"),
                     "mountpoints": (c.get("mountpoints")
                                    if mountpoints_ok else None)}
                    for c in (d.get("children") or [])
                ],
            })
    return {"disks": disks}


# ---------------------------------------------------------------- GPU

@tool(
    "get_gpu_info",
    "GPU(s): vendor, model, VRAM, driver. Uses lspci + nvidia-smi/amdgpu when present.",
    {"type": "object", "properties": {}},
)
def get_gpu_info() -> dict:
    gpus: list[dict] = []
    rc, out, _ = run_cmd(["lspci", "-nn"])
    if rc == 0:
        for line in out.splitlines():
            # Keep only display-class devices: VGA [0300], 3D [0302],
            # display [0380] — not unrelated bridges that mention "Display".
            if re.search(r"\[(0300|0302|0380)\]", line) or \
               re.search(r"VGA compatible|3D controller|Display controller", line, re.I):
                m = re.search(r"(?:VGA compatible controller|3D controller|"
                              r"Display controller)(?:\s*\[[0-9a-f]+\])?:"
                              r"\s*(.+?)\s*\[", line)
                gpus.append({"raw": line.strip(),
                             "model": m.group(1).strip() if m else line.strip()})
    # NVIDIA detail if available.
    if which("nvidia-smi"):
        rc2, out2, _ = run_cmd([
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ])
        if rc2 == 0 and gpus:
            for g, line in zip(gpus, out2.strip().splitlines()):
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 3:
                    g.update({"name": parts[0], "vram": parts[1],
                              "driver": parts[2]})
    if which("rocm-smi"):
        pass  # AMD detail left to lspci + sysfs
    return {"gpus": gpus} if gpus else {"gpus": [], "note": "no GPU found"}


# ---------------------------------------------------------------- OS / system

@tool(
    "get_os_info",
    "Operating system name/version, kernel release.",
    {"type": "object", "properties": {}},
)
def get_os_info() -> dict:
    rel = _os_release()
    # -srm deliberately omits the nodename: `uname -a` would leak the
    # machine's hostname to a cloud LLM, contradicting the privacy story.
    rc, uname, _ = run_cmd(["uname", "-srm"]) if which("uname") else (1, "", "")
    return {
        "name": rel.get("NAME"),
        "version": rel.get("VERSION"),
        "pretty_name": rel.get("PRETTY_NAME"),
        "kernel": uname.strip() or None,
    }


@tool(
    "get_system_summary",
    "Quick combined snapshot: OS, CPU model, RAM, disk count.",
    {"type": "object", "properties": {}},
)
def get_system_summary() -> dict:
    return {
        "os": get_os_info(),
        "cpu_model": (get_cpu_info().get("model name")
                      or get_cpu_info().get("Model")),
        "memory": _meminfo_gb(),
        "disk_count": len(get_disk_info().get("disks", [])),
    }


# ---------------------------------------------------------------- Battery / power

@tool(
    "get_battery_info",
    "Battery charge level, status, health if exposed via sysfs.",
    {"type": "object", "properties": {}},
)
def get_battery_info() -> dict:
    base = Path("/sys/class/power_supply")
    out = []
    if not base.exists():
        return {"batteries": [], "note": "no power_supply sysfs (desktop?)"}
    for bat in base.iterdir():
        t = _read(str(bat / "type"))
        if not t or t.strip() != "Battery":
            continue
        entry = {"name": bat.name}
        for key, fname in {
            "status": "status", "capacity_pct": "capacity",
            # Two charging-counter families exist: energy_* (µWh) and
            # charge_* (µAh). Read both; health uses whichever is present.
            "energy_now_uh": "energy_now", "energy_full_uh": "energy_full",
            "energy_full_design_uh": "energy_full_design",
            "charge_now_uh": "charge_now", "charge_full_uh": "charge_full",
            "charge_full_design_uh": "charge_full_design",
            "cycle_count": "cycle_count",
            "voltage_now_uv": "voltage_now",
        }.items():
            v = _read(str(bat / fname))
            if v is not None:
                entry[key] = v.strip()
        for prefix in ("energy", "charge"):
            full_k, design_k = f"{prefix}_full_uh", f"{prefix}_full_design_uh"
            if entry.get(full_k) and entry.get(design_k):
                try:
                    full, design = int(entry[full_k]), int(entry[design_k])
                    if design:
                        entry["health_pct"] = round(100 * full / design, 1)
                        break
                except ValueError:
                    pass
        out.append(entry)
    return {"batteries": out} if out else {"batteries": [],
                                          "note": "no battery detected"}
