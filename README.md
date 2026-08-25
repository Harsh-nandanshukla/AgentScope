# AgentScope

**Observability & evaluation platform for LangGraph agents.**

AgentScope runs an LLM agent, captures its execution trace via LangSmith, evaluates the run against multiple independent signals (loop detection, budget limits, schema validation, and an LLM-as-a-Judge), and stores the result for later inspection — all exposed through a REST API and a Streamlit dashboard.

---

## Why

Agent behavior is hard to trust blindly — it can loop, blow through token/latency budgets, return malformed output, or just be wrong in ways a static check can't catch. AgentScope combines cheap deterministic checks with an LLM judge into one aggregated pass/fail score per run, so agent quality can be measured and tracked over time instead of eyeballed.

---

## Features

- LangGraph-based agent execution
- Trace ingestion from LangSmith
- Four evaluation signals: loop, budget, schema, LLM-as-a-Judge
- Aggregated run-level scoring (pass/fail + explanation)
- PostgreSQL-backed run history
- FastAPI REST API (`/evaluate`, `/score`, `/runs`)
- Streamlit dashboard for browsing and re-scoring runs
- Rate-limited on the expensive endpoints
- Dockerized, deployed behind Nginx + HTTPS

---

## Architecture

```text
Query → LangGraph Agent → LangSmith Trace → Ingestion → PostgreSQL
                                                  │
                                                  ▼
                                     Loop / Budget / Schema / LLM-Judge
                                                  │
                                                  ▼
                                             Aggregator → Score
```

Full file-by-file breakdown: [`ARCHITECTURE.md`](ARCHITECTURE.md)

---

## Quickstart

```bash
git clone https://github.com/Harsh-nandanshukla/AgentScope.git
cd AgentScope
cp .env.example .env      # fill in API keys
docker compose up --build
```

```bash
curl http://127.0.0.1:8001/health
```

Dashboard reads the backend URL from `AGENTSCOPE_API_URL` (defaults to `http://127.0.0.1:8001` locally).

---

## API

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Liveness check |
| `/evaluate` | POST | Run a query end-to-end and evaluate it |
| `/score/{run_id}` | POST | Re-score a previously stored run |
| `/runs` | GET | List stored runs |
| `/runs/{run_id}` | GET | Get details for one run |

`/evaluate` is rate-limited (5 req/IP/hour) since it triggers agent execution, trace retrieval, DB writes, and an LLM judge call.

---

## Tech Stack

LangGraph · LangSmith · FastAPI · PostgreSQL · Streamlit · SlowAPI · Docker · Nginx

---

## Status

Deployed and functional: end-to-end evaluation, persistence, dashboard, and API are live. Benchmark tooling (`benchmark/`) is separate offline analysis, not part of the production request path.

---

## License

_Add license here._
