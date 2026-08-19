# Tasks — AgentScope

## Phase 0 — Setup
- [x] Provision Oracle Cloud Always Free VM
- [x] Install Docker + Docker Compose on the VM
- [x] Set up .env on the VM (OPENAI_API_KEY, LANGCHAIN_API_KEY,
      LANGCHAIN_PROJECT, DATABASE_URL)
- [ ] Add Postgres service to `docker-compose.yml`, create
      `agentscope_db` (alongside llm_gaurd_db/harshgpt_db on the same
      Postgres instance)
- [ ] Create `runs` and `steps` tables (see schema in CLAUDE.md)

## Phase 1 — Test agent (single agent, deliberately flawed)
- [ ] Build single LangGraph agent with tools: Tavily, Wikipedia,
      Calculator, add_note/read_notes
- [ ] Enable LangSmith tracing on the agent
- [ ] Deliberately induce a loop bug via broken memory-check logic
      (agent doesn't call read_notes() before re-searching)
- [ ] Deliberately induce a hallucinated tool call (bad Calculator input
      handling, or ambiguous prompt leading to wrong tool args)
- [ ] Run enough sessions to generate a labeled set: clean runs vs.
      induced-failure runs (target: 100+ labeled runs)

## Phase 2 — Ingestion
- [ ] Write `ingest.py`: LangSmith `list_runs()` → flatten into
      runs/steps tables
- [ ] Verify nested child_runs are captured correctly

## Phase 3 — Detectors (rule-based)
- [ ] Loop detector (hash tool_name + tool_args, flag near-dupes)
- [ ] Budget/latency violation detector
- [ ] Schema-validity checker (hallucinated tool call, structural)

## Phase 4 — LLM Judge
- [ ] Rubric design (JSON schema: tool selection, reasoning quality,
      final answer quality, trajectory score)
- [ ] GPT-4o-mini judge implementation
- [ ] Validate judge against manually-labeled ground truth (agreement
      rate, precision/recall)

## Phase 5 — Scoring & API
- [ ] FastAPI endpoints: `/ingest`, `/score`, `/runs`, `/runs/{id}`
- [ ] Aggregate run-level pass/fail + score

## Phase 6 — Dashboard
- [ ] Streamlit app: timeline, cost, latency, tool usage, judge score,
      flags

## Phase 7 — Benchmark script
- [ ] `benchmark.py`: load 50-100 labeled tasks, run agent, collect
      metrics, produce report
- [ ] NOT framed as CI/CD — "automated benchmarking" only (see
      DECISIONS.md)

## Phase 8 — Deployment
- [ ] nginx reverse proxy config on the Oracle VM (path/subdomain
      routing across agentscope, llm_gaurd, harshgpt)
- [ ] Let's Encrypt HTTPS setup
- [ ] FastAPI + Streamlit containers running via Docker Compose on the
      VM, pointed at the self-hosted Postgres instance
- [ ] Measure RAM usage under load (`docker stats`) with all three
      projects running concurrently — confirm it fits within the 2
      OCPU/12GB Always Free limit (see CLAUDE.md capacity budget)
- [ ] Confirm ARM64 compatibility for all Docker images before deploying

## Phase 9 — Metrics lock
- [ ] **Primary ablation: rule-based-only vs. rule-based + LLM-judge**
      detection. Report P/R/F1/FPR for each configuration separately,
      plus the cost/latency overhead the judge adds per run.
- [ ] Loop-detection P/R/F1 (rule-based component)
- [ ] Hallucinated tool-call detection F1 (structural, rule-based
      component)
- [ ] LLM-judge agreement rate vs. human label (judge component)
- [ ] False positive rate on clean runs (both configurations)
- [ ] Write up honest false-negative/edge-case analysis

## Stretch (do not start before Phase 9 is done)
- [ ] Multi-agent (Supervisor + Research + Verifier + Writer)
- [ ] MCP-based tool call support
