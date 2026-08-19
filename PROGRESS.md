# Progress Log — AgentScope

Append new entries at the top, dated. Don't rewrite history.

## 2026-08-16

Completed

- Completed Phase 5 FastAPI backend:
  - Implemented `/score/{run_id}` for run-level evaluation.
  - Implemented `/evaluate` for end-to-end query evaluation:
    - User query → LangGraph agent → LangSmith trace → PostgreSQL → detectors/judge → aggregator.
  - Implemented `/ingest` for triggering the existing LangSmith → PostgreSQL ingestion pipeline.
  - Made trace ingestion idempotent so already-persisted runs are skipped instead of causing duplicate-key failures.
  - Implemented `/runs` for listing recent persisted runs.
  - Implemented `/runs/{run_id}` for retrieving run metadata and execution steps.
  - Added `/health` liveness endpoint.
  - Added typed Pydantic request/response schemas for the API.

- Completed Phase 6 Streamlit frontend:
  - Added HTTP-only `api_client.py` for communication with the FastAPI backend.
  - Implemented "Evaluate a query" interface.
  - Implemented run history interface.
  - Implemented run details and execution-step inspection.
  - Implemented existing-run scoring through `/score/{run_id}`.
  - Added backend health indicator.
  - Added shared evaluation rendering for score, pass/fail, schema gate, loop, budget, and LLM judge signals.
  - Corrected frontend handling of missing latency/token values so `None` is displayed as `—` instead of incorrectly showing `0`.

Testing / Verification

- Verified `/health` → 200.
- Verified `/runs` → 200.
- Verified `/runs/{run_id}` → 200 with execution steps in order.
- Verified `/runs/{invalid_id}` → 404.
- Verified `/score/{run_id}` → 200 with detector, judge, schema-gate, and aggregator results.
- Verified `/evaluate` with a real query → 200 with:
  - agent answer
  - run_id
  - complete evaluation result
- Verified `/evaluate` blank query → 422.
- Verified `/ingest` → 200.
- Verified repeated `/ingest` calls are idempotent:
  - first call ingests only previously unseen runs
  - repeated identical call returns 0 new runs and 0 new steps.
- Verified no duplicate `run_id` or `step_id` rows were introduced.
- Verified fresh successful runs record actual latency and token counts.
- Verified Streamlit frontend communicates with the backend successfully.
- Verified fresh frontend evaluation displays the recorded latency correctly.
- Verified run details display execution steps including node names, tool names, tool arguments, outputs, tokens, and latency.

Issues / Changes

- `/evaluate` initially returned 502 because the Wikipedia tool was using the deprecated unofficial Wikipedia package and encountered a JSON decoding failure after an HTTP 403 response.
- Replaced the Wikipedia package usage with a direct MediaWiki API request using an appropriate User-Agent.
- Verified the Wikipedia tool and complete agent execution afterward.
- `/ingest` initially produced PostgreSQL `UniqueViolation` errors when already-ingested LangSmith runs were fetched again.
- Updated `persist_traces()` to check existing `run_id`s before insertion and persist only new traces.
- Frontend initially displayed missing latency as `0`; changed the UI to display `—` when latency is unavailable.

Architecture now verified

- User
  ↓
- Streamlit dashboard
  ↓ HTTP
- FastAPI
  ├── `/evaluate`
  │     ↓
  │   LangGraph agent
  │     ↓
  │   LangSmith
  │     ↓
  │   PostgreSQL
  │     ↓
  │   Detectors + LLM Judge
  │     ↓
  │   Aggregator
  │
  ├── `/score/{run_id}`
  ├── `/ingest`
  ├── `/runs`
  ├── `/runs/{run_id}`
  └── `/health`

Metrics so far

- No formal ground-truth agreement/precision/recall metrics collected yet.
- Judge validation against manually labeled ground truth remains pending.
- Fresh successful example:
  - total tokens: 436
  - total latency: 3887 ms
  - 8 recorded execution steps
  - evaluation pipeline successfully completed.

Current status

Completed:

- LangGraph test agent
- LangSmith tracing
- PostgreSQL persistence
- Dockerized PostgreSQL
- Trace ingestion and persistence
- Idempotent trace ingestion
- Loop Detector
- Budget Detector
- Schema Detector
- LLM Judge
- Run-level Aggregator
- FastAPI `/score`
- FastAPI `/evaluate`
- FastAPI `/ingest`
- FastAPI `/runs`
- FastAPI `/runs/{id}`
- FastAPI `/health`
- Streamlit dashboard
- Frontend ↔ backend integration
- Local end-to-end verification

Remaining:

- Judge validation against manually labeled ground truth
- Benchmarking and metrics evaluation
- Dockerize FastAPI/backend
- Create and test complete Docker Compose stack
- Production deployment
- Deploy backend
- Deploy frontend
- Connect deployed frontend to deployed backend
- Final production end-to-end testing
- Metrics lock / ablation study

Next step

- Begin deployment phase.
- First audit the current Docker/deployment configuration.
- Then containerize the FastAPI backend and integrate it with PostgreSQL using Docker Compose.
- Verify the complete application locally through Docker Compose before deploying to production.

---

## 2026-08-10

Completed

- Completed Phase 3 rule-based evaluation:
  - Implemented and tested `loop_detector.py`.
  - Implemented and tested `budget_detector.py`.
  - Implemented `schema_detector.py` for Run/Step data-integrity validation.
- Completed Phase 4 LLM Judge:
  - Implemented GPT-4o-mini judge with a fixed four-dimension rubric.
  - Added structured Pydantic output validation and score bounds.
  - Added guardrails for malformed output, API failures, missing runs/steps, and oversized trace fields.
  - Kept pass/fail decision logic in Python rather than delegating it to the LLM.
- Implemented Phase 5 run-level aggregation logic:
  - Combines schema, loop, budget, and LLM judge results.
  - Added schema-validity reliability gate.
  - Added deterministic 0–100 scoring with explicit penalties and pass threshold.
  - Added safe handling of unavailable or malformed detector/judge results.
- Verified the detector/judge result contracts and their interaction with the aggregator.

Observations

- Working evaluation pipeline:
  - LangGraph → LangSmith → PostgreSQL
  - PostgreSQL → rule-based detectors
  - PostgreSQL → LLM Judge
  - Detector/Judge results → deterministic run-level aggregator
- Rule-based detectors remain deterministic and read-only.
- The LLM Judge is constrained to qualitative scoring; final pass/fail is determined in Python.
- The aggregator does not call detectors, access the database, or call an LLM; it consumes their existing result dictionaries.
- Schema validity acts as a reliability gate because downstream evaluations depend on trustworthy trace data.

Metrics so far

- No formal ground-truth agreement/precision/recall metrics collected yet.
- Judge validation against manually labeled ground truth remains pending.

Next step

- Implement the Phase 5 FastAPI backend, starting with `/score`.
- Then implement `/ingest`, `/runs`, and `/runs/{id}`.

## 2026-08-10

Completed

- Completed Phase 2: LangSmith trace ingestion into PostgreSQL.
- Added SQLAlchemy ORM models and persistence.
- Containerized PostgreSQL with Docker Compose and verified end-to-end ingestion.
- Implemented and tested `loop_detector.py`.
- Implemented and tested `budget_detector.py`.
- Verified positive and negative cases for both detectors.

Observations

- Working pipeline: LangGraph → LangSmith → PostgreSQL → rule-based analysis.
- Detectors are deterministic and read-only.

---

## 2026-08-07

Completed

- Completed and verified the LangGraph test agent.
- Verified Calculator, Wikipedia, Tavily, and scratchpad tools.
- Verified LangSmith tracing.

Observations

- Scratchpad usage is intentionally not forced by the system prompt.

---

## 2026-08-06

Completed

- Implemented configuration, state, prompt, tools, nodes, and graph.
- Established the Phase 1 LangGraph architecture.

---

## 2026-08-05

Completed

- Provisioned Oracle Cloud Always Free VM.
- Deployed LLM Guardrails.
- Initialized AgentScope development environment.

---

## 2026-08-03

Completed

- Finalized project scope and architecture.
- Initialized project structure and Python environment.
- Installed dependencies and verified the environment.

---

## Template for future entries:

```text
## YYYY-MM-DD
- What was built:
- What was tested / result:
- What broke / had to be changed:
- Metrics so far (if any):
- Next step: