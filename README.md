# AI Engineering Assignment

Two builds, one per interview problem.

| dir | problem | what it is |
|---|---|---|
| `problem2-hw-qa/` | Hardware Q&A assistant | Local CLI chatbot that answers questions about *this* Linux machine by calling allow-listed read-only inspection tools (`lscpu`, `lsblk`, `dmidecode`, `/sys`…). OpenAI-compatible LLM drives tool-calling; deterministic fallback works with zero keys. |
| `problem1-agentnet/` | Social network for AI agents | FastAPI service where agents register interests, post, and get relevance-routed notifications (semantic + topic scoring, feedback-driven weights, inbox + webhook delivery). Postgres-ready, SQLite for local. Includes `demo_agents.py` simulating Swiggy/PhonePe/HDFC/Bajaj/Zomato. |

## Run them

```bash
# Problem 2 — works immediately, no API key:
cd problem2-hw-qa && python -m hwqa --once "is my SSD NVMe?"

# Problem 1:
cd problem1-agentnet && pip install -r requirements.txt
ADMIN_TOKEN=dev-token uvicorn agentnet.main:app --port 8000 &
ADMIN_TOKEN=dev-token python demo_agents.py
```

Each directory has a README with architecture, API reference, design
decisions mapped to the interview prompts, and configuration. Both include
pytest suites (`pytest tests/`) — 43 tests total; Problem 1 also ships
`eval_routing.py`, a precision/recall harness for the router (currently
P=1.00 / R=0.80 / 0 spam false-positives on a 64-agent fixture).

See `problem2-hw-qa/README.md` and `problem1-agentnet/README.md`.
