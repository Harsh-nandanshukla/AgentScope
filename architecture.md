# AgentScope — Architecture

## Directory Structure

```
AgentScope/
│
├── agent/
│   ├── config.py
│   ├── graph.py
│   ├── nodes.py
│   ├── prompts.py
│   ├── state.py
│   └── tools.py
│
├── api/
│   ├── main.py
│   ├── rate_limit.py
│   ├── schemas.py
│   └── routes/
│       ├── evaluate.py
│       ├── ingest.py
│       ├── runs.py
│       └── score.py
│
├── benchmark/
│   ├── evaluate_metrics.py
│   ├── relabel_ground_truth.py
│   └── results/
│
├── dashboard/
│   ├── api_client.py
│   └── app.py
│
├── detectors/
│   ├── aggregator.py
│   ├── budget_detector.py
│   ├── llm_judge.py
│   ├── loop_detector.py
│   └── schema_detector.py
│
├── database.py
├── ingest.py
├── models.py
└── main.py
```

## Component Responsibilities

| File | Responsibility |
|---|---|
| `agent/graph.py` | Defines the LangGraph agent workflow |
| `agent/nodes.py` | Implements agent graph nodes |
| `agent/state.py` | Defines agent execution state |
| `agent/prompts.py` | Agent prompt definitions |
| `agent/tools.py` | Tools used by the agent |
| `agent/config.py` | Agent/runtime configuration |
| `api/main.py` | FastAPI application entrypoint and router/middleware registration |
| `api/schemas.py` | Pydantic API request/response schemas |
| `api/rate_limit.py` | Shared SlowAPI limiter |
| `api/routes/evaluate.py` | End-to-end query execution, trace ingestion, persistence, and scoring |
| `api/routes/score.py` | Existing-run scoring endpoint |
| `api/routes/runs.py` | Run history and run-detail endpoints |
| `api/routes/ingest.py` | Trace-ingestion API route |
| `detectors/loop_detector.py` | Loop/repetition detection |
| `detectors/budget_detector.py` | Token/latency budget detection |
| `detectors/schema_detector.py` | Schema validation/gating |
| `detectors/llm_judge.py` | LLM-based evaluation |
| `detectors/aggregator.py` | Run-level signal aggregation |
| `ingest.py` | LangSmith trace retrieval, transformation, and persistence |
| `database.py` | Database connectivity/session infrastructure |
| `models.py` | PostgreSQL persistence models |
| `dashboard/app.py` | Streamlit user interface |
| `dashboard/api_client.py` | Dashboard HTTP client for the FastAPI backend |
| `benchmark/evaluate_metrics.py` | Benchmark metric computation |
| `benchmark/relabel_ground_truth.py` | Ground-truth relabeling utilities |
| `benchmark/results/` | Stored benchmark outputs |
| `main.py` | Agent execution/CLI entrypoint |
