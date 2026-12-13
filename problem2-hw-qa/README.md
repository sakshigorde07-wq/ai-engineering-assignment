# Problem 2 — Hardware Q&A Assistant for Linux

A local CLI chatbot that answers questions about *this* machine's hardware in
plain language. The LLM never guesses specs — it calls an allow-listed set of
read-only inspection tools and answers only from their structured output.

## Quick start

```bash
cd problem2-hw-qa
pip install -r requirements.txt

# No API key needed — deterministic fallback answers from real tool data:
python -m hwqa
# or single-shot:
python -m hwqa --once "is my SSD NVMe?"
```

With an LLM (much better follow-up handling):

```bash
export OPENAI_API_KEY=sk-...                      # or any compatible key
# or run fully local with Ollama:
export OPENAI_BASE_URL=http://localhost:11434/v1 OPENAI_MODEL=llama3.1
python -m hwqa
```

For full detail (DIMM slots, max RAM capacity via dmidecode):

```bash
python -m hwqa --sudo        # or: HWQA_SUDO=1 python -m hwqa
                             # wraps dmidecode in `sudo -n`; run `sudo -v` first
```

## Architecture

```
you> ──► cli.py ──► llm.py (chat loop, max 6 tool rounds)
                     │  tool_calls
                     ▼
              safety.py  ── name → fixed argv, shell=False, timeouts
                     │
                     ▼
              tools.py   ── run lscpu/free/lsblk/lspci/dmidecode//sys...
                     │  normalise → structured JSON
                     ▼
              llm.py    ── final plain-language answer grounded in tool data
```

- `hwqa/tools.py` — the tool registry. Each tool is a fixed set of read-only
  commands (`lscpu`, `free`, `lsblk -J`, `lspci`, `dmidecode -t 17/16`,
  `/sys/class/power_supply`, `/proc/cpuinfo`, `/proc/meminfo`, `uname`).
  Output is parsed into JSON: disk media classified NVMe/SSD/HDD via
  rotational flag + transport, DIMM slots/populated modules/max capacity,
  battery health from energy_full vs energy_full_design, etc.
- `hwqa/safety.py` — the security boundary. No shell, no string-built
  commands; the only user/LLM-influenced value (a device name) must match
  `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$`. Unknown tools and bad args return errors, never
  exceptions. `HWQA_SUDO=1` re-wraps argv in `sudo -n` (non-interactive).
- `hwqa/llm.py` — OpenAI-compatible client (works with OpenAI, Ollama, vLLM,
  LiteLLM). System prompt forbids guessing and demands "I don't know".
- `hwqa/fallback.py` — deterministic keyword→tool router used when no LLM is
  configured, so the whole pipeline still runs and is demoable offline.
- `hwqa/cli.py` — REPL with `/tools`, `/quit`, conversation history for
  follow-ups ("and what about the GPU?").

## Design decisions (the things the interviewer asked about)

**Safety.** Tools are *code*, not prompts: the LLM can only invoke names from
a static registry; arguments are schema-validated and regex-checked before
reaching `subprocess` (which always runs `shell=False` with a timeout).
Device-name arguments must match `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` — no dots
or slashes, so path traversal is impossible by construction. There is no
code path from user text to a shell command.

**Permissions.** `dmidecode` needs root. Enable it with `--sudo` or
`HWQA_SUDO=1`, which wraps only `dmidecode` in `sudo -n`
(non-interactive — never prompts). The tool catches failures and returns
`{"available": false, "note": "needs root"}` so the model reports it
honestly instead of hallucinating. Without sudo it degrades gracefully.
Everything else works unprivileged via `/proc`, `/sys`, `lsblk`, `lspci`,
`free`.

**Accuracy.** The system prompt grounds answers in tool JSON only, and tool
results are passed back verbatim (truncated to 8 KB). Missing commands
(`nvidia-smi`, `dmidecode`) and parse failures surface as `error`/`note`
fields the model is instructed to relay. The fallback path formats the same
structured data, so answers are identical in spirit with or without an LLM.

**Portability.** Every probe degrades independently: missing binaries →
`missing_tools`, missing sysfs → empty lists with notes, non-Linux → the OS
tool still answers from `uname`. Parsers prefer `/proc`/`/sys` (stable
kernel interfaces) over distro-specific tools.

**Privacy.** Everything runs locally; the only network call is the optional
LLM endpoint, which you point wherever you like — including `localhost`
(Ollama), in which case no data leaves the machine at all.

## Example session

```
you> how much RAM do I have and can I add more?
hw> You have about 14.78 GB of RAM installed (10.23 GB currently available).
    4 DIMM module(s) detected. Maximum capacity isn't exposed without root
    (dmidecode needs sudo).          [tools: get_memory_info, get_cpu_info]

you> and what about the GPU?
hw> GPUs detected:
    - Intel Corporation Raptor Lake-P [UHD Graphics]   [tools: get_gpu_info]
```

## Tests

```bash
pip install -r requirements-dev.txt   # just pytest
pytest tests/ -v                      # 18 tests: safety boundaries, tool
                                      # output structure, fallback routing
                                      # (incl. every Linux-distro phrasing)
```
