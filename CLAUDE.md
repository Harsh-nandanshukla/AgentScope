# Project: AgentScope

Observability & Evaluation Platform for LangGraph Agents

## What this is
A tool that tests LangGraph agents — not another agent. It replays traces,
flags failure modes (loops, hallucinated tool calls, budget/latency
violations), and scores runs using a two-tier design: fast rule-based
checks first, with an LLM-judge as fallback for ambiguous cases.

## Architecture
```
LangGraph Agent (single agent, phase 1)
      |
      v
  LangSmith (tracing)
      |
      v
Self-hosted Postgres on Oracle VM (runs, steps tables)
      |
      v
Evaluation Engine (rule-based detectors + GPT-4o-mini judge)
      |
      v
FastAPI (scoring API) --- Streamlit (dashboard, self-hosted)
```

## Deployment (Oracle Cloud VM)
Single Oracle Always Free VM (Ampere A1, ARM64) hosts this project
alongside llm_gaurd and (optionally) HarshGPT via Docker Compose:
```
Oracle VM
├── nginx (reverse proxy, path/subdomain routing, Let's Encrypt HTTPS)
├── postgres (single instance, separate DB per project:
│             agentscope_db, llm_gaurd_db, harshgpt_db)
├── redis (shared or per-project)
├── agentscope-api (FastAPI)
├── agentscope-dashboard (Streamlit)
├── llm_gaurd (separate containers)
└── harshgpt (separate containers, if self-hosted; Qdrant Cloud stays
              external — not connected to AgentScope, see DECISIONS.md)
```
Note: Ampere is ARM64, not x86 — confirm any ML-dependency Docker images
(e.g. torch-based) have ARM-compatible builds before assuming they'll
run unmodified.

### Capacity budget
- Oracle Always Free Ampere A1 limit (as of mid-2026): **2 OCPU / 12GB
  RAM total** across all A1 instances in the tenancy (Oracle halved this
  from the earlier 4 OCPU/24GB in June 2026 — don't assume the larger
  figure if referencing older docs/guides).
- llm_gaurd measured idle RAM: **1.43GB** (Toxic-BERT + Presidio load
  real model weights into memory, unlike HarshGPT/AgentScope which
  only call the OpenAI API — this is why llm_gaurd is the heaviest of
  the three).
- AgentScope and HarshGPT are expected to be much lighter at idle
  (no local models), but not yet measured — measure with `docker stats`
  under load, not just idle, before assuming all three run concurrently
  with comfortable headroom.
- Oracle's idle-reclamation behavior is inconsistently documented —
  keep containers doing real work (not sitting fully idle for
  extended periods) to reduce reclaim risk.

## Tech stack
- Agent: LangGraph, single agent for phase 1 (multi-agent
  Supervisor/Research/Verifier/Writer is a stretch goal, NOT phase 1 — see
  DECISIONS.md)
- Tools: Tavily Search, Wikipedia, Calculator, add_note/read_notes
  (stateful scratchpad tool — deliberately used to induce realistic loop
  bugs). No retriever tool — considered and rejected, see DECISIONS.md.
- Tracing: LangSmith (pull traces via `langsmith.Client().list_runs()`,
  NOT custom LangGraph checkpointing)
- Database: Self-hosted Postgres on Oracle Cloud VM (own database within
  a shared instance, alongside llm_gaurd and HarshGPT's databases)
- Backend: FastAPI, self-hosted on Oracle Cloud VM (Docker Compose,
  behind nginx reverse proxy)
- Dashboard: Streamlit, self-hosted on the same VM
- LLM Judge: GPT-4o-mini

## Database schema (Postgres)
```sql
runs (
  run_id UUID PRIMARY KEY,
  agent_name TEXT,
  status TEXT,
  total_tokens INT,
  total_latency_ms INT,
  start_time TIMESTAMP
)

steps (
  step_id UUID PRIMARY KEY,
  run_id UUID REFERENCES runs(run_id),
  parent_step_id UUID NULL,        -- for future multi-agent nesting
  node_name TEXT,
  tool_name TEXT,
  tool_args JSONB,
  output TEXT,
  tokens INT,
  latency_ms INT,
  step_index INT
)
```

## Failure modes this harness detects
| Failure mode | Detection method |
|---|---|
| Loop | Hash (tool_name, tool_args) per step; flag near-duplicate repeats |
| Retry | Same as loop, narrower threshold |
| Hallucinated tool call (structural) | Args don't match tool's declared JSON schema — rule-based |
| Hallucinated tool call (contextual) | Schema-valid but wrong for context — GPT-4o-mini judge |
| Budget violation | Cumulative token/latency vs. configurable cap — rule-based |
| Tool selection / reasoning quality | GPT-4o-mini judge |
| Faithfulness | GPT-4o-mini judge, compares final answer to Tavily/Wikipedia search results used during the run |

## Conventions
- Every detector needs both a rule-based check AND a judge fallback where
  ambiguity exists.
- Every new tool added to the test agent must map to a specific failure
  mode it's meant to induce. No decorative tools.
- Secrets (OPENAI_API_KEY, LANGCHAIN_API_KEY, DATABASE_URL) live in a
  `.env` file on the VM (not committed to git) and are loaded via
  Docker Compose's `env_file` — never hardcoded.
- No retriever/vector-store tool in this project — considered and
  rejected, see DECISIONS.md. Do not re-propose wiring in Qdrant/
  HarshGPT as a tool.

## Primary metrics deliverable (Phase 9)
Rule-based-only detection vs. rule-based + LLM-judge detection: P/R/F1/
FPR for each configuration, plus the cost/latency overhead the judge
adds per run. This is the core ablation to build and report. Not a
retriever before/after — that idea was considered and rejected.

## Secret Handling
- Do not read, print, or modify the contents of `.env` unless I explicitly ask.
- Use `.env.example` as the source of configuration names and required variables.
- Assume all required environment variables exist during implementation.
- If a value is required for debugging or verification, ask me before reading `.env`.
- Never hardcode secrets or API keys into source code, tests, documentation, or commit history.

## Read these too
- PROGRESS.md — what's actually built and tested so far
- TASKS.md — current backlog, phase by phase
- DECISIONS.md — scope freeze, what's explicitly out for now
