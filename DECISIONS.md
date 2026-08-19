# Decisions & Scope Freeze — AgentScope

Read this before suggesting any architecture change or new dependency.
If something isn't on the ✅ list, don't add it without asking first.

## In scope (✅)
- LangGraph, single agent for phase 1
- LangSmith for tracing (SDK pull, not custom checkpointing)
- Self-hosted Postgres (on the Oracle VM, own database within a shared
  instance alongside llm_gaurd and HarshGPT)
- FastAPI backend
- Streamlit dashboard
- Rule-based detectors (loop, retry, budget, schema validity)
- GPT-4o-mini as LLM judge
- benchmark.py — a plain Python script, run manually
- Deployment: single Oracle Cloud Always Free VM (Ampere A1, ARM64),
  Docker Compose, nginx reverse proxy — self-hosting FastAPI, Postgres,
  Streamlit, and Redis (if used) alongside llm_gaurd and HarshGPT on the
  same machine. Not Render, not Neon, not Streamlit Community Cloud —
  that plan was replaced.

## Explicitly out of scope for now (❌)
- **GitHub Actions / CI-CD integration** — not learned yet. benchmark.py
  stays a manual script (`python benchmark.py`) until this changes.
  Do NOT frame this project as "CI/CD" anywhere — say "automated
  benchmarking" instead. This is a resume-honesty requirement, not a
  style preference.
- **MCP** — not learned yet, not needed unless the test agent's tools
  become MCP-based. Possible v2 differentiator, not now.
- **OpenTelemetry** — reference point for understanding trace schemas
  generally, not something to integrate.
- **Arxiv tool** — redundant with Tavily/Wikipedia for this project's
  needs, adds an API to maintain without adding a new failure mode to
  detect.
- **Multi-agent architecture (Supervisor/Research/Verifier/Writer)** —
  real scope increase (routing logic, sub-agent state handoff, nested
  traces). Not phase 1. Only pick this up after Phase 9 (metrics lock)
  is complete and the single-agent version already has locked results.
- **Vector/long-term memory as a 4th failure mode** — not required;
  rejected along with the retriever tool below (same reasoning).
- **HarshGPT retriever as a tool — considered and REJECTED, not
  deferred.** AgentScope evaluates agents generally; it shouldn't be
  coupled to one person's document set (resume/reports). A retriever
  over personal documents isn't a representative query pattern for a
  general-purpose agent-eval framework — nobody asks a general agent
  "what is Harsh's CGPA" except Harsh. If RAG evaluation is ever added,
  it must be a separate future project against a real, representative
  document benchmark — not a bolt-on to this one. Do not re-propose
  wiring in the HarshGPT/Qdrant retriever.
- **Generic multi-backend `RetrieverTool` interface (Qdrant/Pinecone/
  Weaviate/Chroma/FAISS) and broader tool-plugin system (SQL/GitHub/
  Slack/Custom API) — considered, NOT built now.** Directionally
  reasonable long-term idea but an untested abstraction (never run
  against more than one backend) proves nothing and adds unverified
  claims. Named as a future direction only, not a build target.
- **Memory/state inside the harness itself** — the harness's state IS
  Postgres (runs/steps tables). Do not add a vector store, conversation
  memory, or any "agent-like" memory to the harness itself — it's a
  scoring tool, not an agent. This is scope creep with no resume value.

## Key rule
Every tool added to the test agent must map to a specific failure mode
it exists to induce (loop, hallucinated call, budget violation, or
faithfulness). No decorative tools.

## Metrics deliverable (Phase 9)
Primary comparison: rule-based-only detection vs. rule-based + LLM-judge
detection (P/R/F1/FPR for each, plus cost/latency overhead of adding the
judge). This is the ablation to build and report — not a retriever
before/after, not a multi-agent comparison.
