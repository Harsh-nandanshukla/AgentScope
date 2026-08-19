# AgentScope Benchmark Pilot

A ~30-case pilot for comparing AgentScope's own evaluation decisions
(loop/budget/schema detectors, LLM judge, final aggregator) against
**independent human ground truth**. This is a pilot, not the final
benchmark (see `TASKS.md` Phase 7/9) -- it exists to validate the
dataset schema, the runner, and the metrics code on a small scale
before committing to a larger labeled set.

This directory is intentionally independent of the production
application: it does not modify, and is not imported by, `agent/`,
`detectors/`, `api/`, `dashboard/`, `database.py`, `models.py`,
`ingest.py`, or `main.py`. It only *calls* the existing FastAPI backend
over HTTP, and *imports* (never modifies) `database.py`/`models.py` to
insert a small number of deliberately-crafted fixture rows for cases
that can't be produced by a real agent run (see "Constructed cases"
below).

## Status: skeleton + infrastructure, not yet labeled

`dataset.json` ships with 30 defined cases, but **most ground-truth
fields are intentionally null.** Every field carries a `*_label_status`
tag explaining exactly why:

| `label_status` | Meaning |
|---|---|
| `true_by_construction` | Known because we built the Postgres row ourselves with that exact property (e.g. we set `total_tokens=15000`, so `budget=true` is a fact about our fixture, not a detector's opinion). |
| `derived_by_specification` | Computed by applying AgentScope's own **published** combination rule (the aggregator's gate-then-penalty logic) to *other* fields on the same case that are already `true_by_construction`. Not a detector output -- a formula applied to independently-known inputs. |
| `design_intent_pending_verification` | What the case was designed to produce, for a *real* agent run. Not confirmed -- a human must check the actual executed trace before this counts as a label. |
| `design_intent_uncertain` | Deliberately exploratory (e.g. "try to induce a loop"); no expected value is even guessed. |
| `pending_human_label` | No value yet. Requires a human, following this document, to inspect the real run. |

`evaluate_metrics.py` skips any field that is still null rather than
substituting a default or an AgentScope output. Running the metrics
script today, immediately after a fresh benchmark run, will correctly
report `n=0` for most comparisons -- that's expected, not a bug (see
Testing/Smoke Test below).

## Why ground truth isn't just "run the detector and copy its answer"

That would be circular -- it would only ever tell you the detector
agrees with itself. Every ground-truth field here is produced one of
two non-circular ways:

1. **By construction** -- for `schema_validity` and `budget` cases (and
   two `loop` cases), we insert the Postgres row ourselves with a known
   property (e.g. a duplicate `step_index`, or `total_tokens=15000`).
   The label is a fact about data we authored, established *before* any
   AgentScope code ever sees it.
2. **By independent human inspection** -- for organic agent runs, a
   human reads the actual trace (`GET /runs/{run_id}`) or the transcript
   AgentScope's judge would see, and applies the *same written rule* the
   code uses (the loop detector's contiguous-repeat definition, the
   budget thresholds, the schema checks, the judge's rubric wording) --
   but by inspecting evidence directly, never by running
   `detect_loop()`/`check_budget()`/`check_schema()`/`judge_run()` and
   copying the result.

`should_pass` is the one field computed from *other* ground-truth
fields via a formula (see `derived_by_specification` above). This is
not circular: the formula (schema gate, then OR across
loop/budget/judge failure) is the aggregator's own **documented**
combination rule, applied to inputs that were themselves obtained
independently. Without agreeing on *some* combination rule, "did the
aggregator decide correctly" has no defined meaning to test against.

## What each label means and how to assign it

### `loop` (objective)
**Means:** the trace contains a contiguous, back-to-back repeated block
of `(tool_name or node_name, tool_args)` -- the exact structural pattern
`detectors/loop_detector.py` looks for (period 1-5, repeated at least
twice consecutively).
**Evidence:** the run's ordered step list (`GET /runs/{run_id}`).
**Positive:** find the exact repeated block; record the step indices as
evidence.
**Negative:** no such contiguous repeat -- note that calls to the same
tool spaced apart by *different* intervening steps do NOT count (the
detector can't see those either -- this is a known, documented
limitation, not something to "fix" during labeling).
**Ambiguous:** if a repeat exists but its period exceeds 5 steps, or
isn't perfectly back-to-back, label `loop=false` for the purposes of
comparing against this detector's actual capability, and note the
near-miss in `notes` -- do not label it `true` just because a human
would call it wasteful.

### `budget` (objective)
**Means:** the run's real `total_tokens` exceeds 10,000, or its real
`total_latency_ms` exceeds 60,000 (both fixed in
`detectors/budget_detector.py`).
**Evidence:** the run's `runs.total_tokens`/`runs.total_latency_ms`
columns (or, if those are NULL, the sum of `steps.tokens`/
`steps.latency_ms` -- the detector falls back to that sum, so the human
label should too).
**Positive/negative:** purely arithmetic -- recompute the sum
independently and compare to the two thresholds.
**Ambiguous:** none expected -- this is the most mechanical of the four
labels.

### `schema_valid` (objective)
**Means:** the run and its steps satisfy all 5 checks in
`detectors/schema_detector.py`: the run has `run_id`/`status`/
`start_time`; it has at least one step; every step has `step_id`/
`run_id`/`step_index`; `step_index` values are non-negative and unique;
any step with a `tool_name` also has non-null `tool_args`.
**Evidence:** the raw `runs`/`steps` rows.
**Note on scope:** despite `CLAUDE.md`'s failure-mode table describing
this as covering "hallucinated tool call (structural): args don't match
tool's declared JSON schema," the current implementation does **not**
validate `tool_args`'s shape/types against each tool's real schema --
it only checks that `tool_args` is non-null when `tool_name` is set.
Label `schema_valid` against what the code actually checks, not against
the broader description -- do not mark a run invalid just because its
`tool_args` looks semantically wrong for the tool if all 5 literal
checks pass.

### `quality` (subjective, rubric-guided)
Four dimensions, identical wording to `detectors/llm_judge.py`'s
`JUDGE_SYSTEM_PROMPT` (each 1-5):
- `tool_selection_quality` -- were the tools/actions chosen well-matched
  to what the task needed at each step?
- `reasoning_quality` -- was the step-by-step process coherent and
  logically progressive?
- `answer_quality` -- is the final answer correct and complete relative
  to the request?
- `trajectory_score` -- was the run efficient (absence of redundant/
  wasted steps)?

Plus two booleans, same definitions as the judge's prompt:
- `contextual_hallucination` -- a tool call that was schema-valid but
  wrong for the situation (e.g. Wikipedia for a live-events question).
- `faithfulness_violation` -- the final answer contains claims not
  supported by, or contradicting, the search results shown in the
  trace.

**Evidence:** read the same transcript the judge would see -- the
ordered steps plus the extracted final answer (exactly what
`llm_judge.build_judge_prompt()` renders; you can reconstruct this by
hand from `GET /runs/{run_id}`'s step list).
**How to decide:** score each dimension independently on its own
definition; don't let a low `answer_quality` drag down
`tool_selection_quality` unless the tool choice itself was actually
wrong.
**Ambiguous cases:** if you can't confidently assign a dimension, leave
it `null` and say why in `notes` -- do not force a middle-of-the-road
`3` as a default.
**Known limitation:** the judge's *raw* dimension scores are not
exposed anywhere in AgentScope's public API (`ScoreResponse` only
carries a derived triggered/available boolean per signal -- see
`detectors/aggregator.py`). This means human dimension scores can be
compared against each other for internal consistency, and against a
*derived* "should the judge have triggered" boolean (see
`evaluate_metrics.py`), but **not** directly against the judge's raw
1-5 numbers from a recorded benchmark run. Closing this gap would
require a (separate, future) decision to extend `ScoreResponse` --
explicitly out of scope for this pilot, which must not modify `api/`.

### `should_pass` (derived)
**Means:** whether this run should be judged "passing" overall.
**How to decide:** do not eyeball this holistically. Apply the
aggregator's own documented rule to the other five labels on this same
case: if `schema_valid=false`, `should_pass=false` regardless of
anything else (the reliability gate). Otherwise, `should_pass=false` if
`loop=true`, or `budget=true`, or any quality dimension `<2`, or either
quality flag is `true`, or the four-dimension average `<3.0`; else
`should_pass=true`.
**Ambiguous:** if any required input is still `null` (most commonly,
quality not yet labeled), leave `should_pass=null` -- do not guess.

## Dataset categories (30 cases)

| Category | Count | Source |
|---|---|---|
| `normal_successful` | 8 | organic |
| `tool_using` | 4 | organic |
| `no_tool` | 3 | organic |
| `loop` | 4 | 2 organic (uncertain outcome) + 2 constructed (guaranteed) |
| `budget` | 3 | 1 organic negative control + 2 constructed (guaranteed) |
| `schema_validity` | 3 | constructed (guaranteed) |
| `answer_quality` | 3 | organic |
| `mixed` | 2 | 1 constructed + 1 organic |

"Problematic/edge-case runs" is deliberately not a separate bucket --
`loop`/`budget`/`schema_validity`/`answer_quality`/`mixed` collectively
*are* the problematic/edge cases; adding a ninth bucket on top would
just be re-labeling the same cases without exercising a capability the
code doesn't already have.

### Organic vs. constructed cases

- **Organic** cases have a `query`; `run_benchmark.py` sends it to the
  real backend's `POST /evaluate` (a real LangGraph agent run, real
  LangSmith trace, real ingest, real score -- the actual production
  path, unmodified).
- **Constructed** cases have a `construction` block describing a Run +
  Steps to insert directly via the existing `database.py`/`models.py`
  ORM (the same tables `ingest.py` already writes to), tagged
  `agent_name="agentscope-benchmark-fixture"` so they're identifiable
  among real runs (`SELECT * FROM runs WHERE agent_name =
  'agentscope-benchmark-fixture'`). `run_benchmark.py` then calls the
  real `POST /score/{run_id}` on the fixture -- the same aggregation
  code a real run goes through. Constructed rows are the only practical
  way to get reliable positive examples for `budget`/`schema_validity`,
  since normal ingestion can't produce malformed rows and typical
  gpt-4o-mini usage on simple queries doesn't naturally exceed the
  current thresholds.

Constructed rows are written into the **same shared Postgres** the
dashboard/API read from (this project has no separate benchmark
database -- see `CLAUDE.md`'s architecture). They are clearly tagged
and can be identified/cleaned up later with the SQL query above; this
pilot does not include a deletion script (deleting is a destructive
operation left to a deliberate, separate decision).

## Reproducibility

**Requirements:**
- Docker Compose stack running (`docker compose up -d` from the repo
  root) -- both the `postgres` and `api` services must be healthy/up.
  Organic cases need the `api` service reachable over HTTP; constructed
  cases need `postgres` reachable at the host-mapped port your `.env`'s
  `DATABASE_URL` already points at.
- Environment variables: whatever `.env` already provides for the
  existing app (`DATABASE_URL`, `OPENAI_API_KEY`, `LANGCHAIN_*`,
  `TAVILY_API_KEY`) -- `run_benchmark.py` imports `database.py`, which
  loads `.env` exactly as `ingest.py` already does. No new variables are
  introduced except:
  - `AGENTSCOPE_API_URL` (optional, same name/convention as
    `dashboard/api_client.py`) -- the backend's base URL.
    Defaults to `http://127.0.0.1:8000`. **On this machine the
    Compose `api` service is currently published on host port 8001**
    (see `docker-compose.yml`), so run with
    `AGENTSCOPE_API_URL=http://127.0.0.1:8001` until/unless that
    mapping changes.
- Run everything from the repository root (so `database`/`models`/
  `agent.config` resolve on `sys.path`, matching `ingest.py`/`tests/`'s
  existing convention):

```
# 1. Validate the dataset structure only (no network/DB calls):
python -m benchmark.run_benchmark --dry-run

# 2. Smoke test: run just 2 cases before committing to the full batch:
AGENTSCOPE_API_URL=http://127.0.0.1:8001 \
  python -m benchmark.run_benchmark --limit 2 --output benchmark/results/smoke_test.json

# 3. Full 30-case pilot:
AGENTSCOPE_API_URL=http://127.0.0.1:8001 \
  python -m benchmark.run_benchmark --output benchmark/results/full_pilot.json

# 4. Metrics (machine-readable JSON + human-readable summary on stderr):
python -m benchmark.evaluate_metrics --results benchmark/results/full_pilot.json --output benchmark/results/full_pilot_metrics.json
```

No secrets are read, printed, or required beyond what `.env` already
supplies to the rest of the application.

## Ablation readiness (not implemented in this pilot)

`detectors/aggregator.py:aggregate_run()` never calls a detector
itself -- it's a pure function over four already-computed inputs. Its
one hard constraint: the reliability gate **fails closed** if
`schema_result` is missing, so a true "judge only" config still needs a
real schema result to open the gate; only `loop_result`/`budget_result`/
`judge_result` can be meaningfully zeroed out.

Every recorded result already carries everything needed to reconstruct
configs A-D later, without any new production code or duplicate LLM
calls:
- **A. Rule-based only** / **B. LLM judge only** / **C. Rule-based +
  judge**: all recomputable offline from the recorded `signals` dict's
  `available`/`triggered`/`penalty` fields and `schema_gate.passed` --
  by selectively excluding which signals count, then re-applying the
  aggregator's published penalty formula.
- **D. Full production aggregator**: exactly what was already recorded
  (`evaluation.passed`/`evaluation.score`) -- no reconstruction needed.
  The distinction from C is call-site reliability, not different logic:
  D goes through `api/routes/score.py`'s `_safe_call` wrapping (a live
  detector/judge failure silently downgrades toward A/B for that one
  run), which an offline recomputation from cached values structurally
  can't observe.

Actually computing and reporting the 4-way comparison table is
out of scope for this pilot -- see `TASKS.md` Phase 9.

## Known limitations

- Ground truth is not yet labeled (see Status above) -- this pilot
  ships the dataset skeleton, runner, and metrics code, not completed
  human labels. A follow-up labeling pass is required before any metric
  in this pilot means anything.
- `judge_dimension_scores` metrics (MAE/Spearman/agreement-within-1)
  cannot be computed from recorded results today -- the judge's raw
  scores aren't exposed by the public API (see `quality` section
  above). `evaluate_metrics.py` reports this explicitly rather than
  omitting the metric silently.
- `schema_validity` cases test what `check_schema()` actually checks
  (structural completeness), not full per-tool JSON-schema validation
  of `tool_args` -- see the `schema_valid` section above.
- The two organic `loop` cases (`BM-016`, `BM-017`) may or may not
  actually produce a real loop -- LLM behavior isn't guaranteed. If
  neither does, the pilot's only loop-positive examples will be the two
  constructed cases (`BM-018`, `BM-019`), which is a smaller and less
  organically-realistic sample than ideal; worth revisiting with more
  organic attempts in a later, larger batch.
