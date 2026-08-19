"""Streamlit dashboard for AgentScope.

Phase 6 scope only: a minimal, demo-friendly UI over the existing
FastAPI backend (api/main.py) -- the backend is the only interface this
app talks to (see api_client.py). No Postgres, LangSmith, detector, or
judge access happens here, and no evaluation/scoring logic is
reimplemented -- every score shown is exactly what /evaluate or
/score/{run_id} returned.

Run with: streamlit run dashboard/app.py
Point it at a non-default backend with: AGENTSCOPE_API_URL=http://host:port
"""

from __future__ import annotations

from typing import Any

import requests
import streamlit as st

import api_client
from api_client import ApiError

st.set_page_config(page_title="AgentScope", layout="wide")

OUTPUT_PREVIEW_CHARS = 800


# --------------------------------------------------------------------------
# Shared rendering helpers
# --------------------------------------------------------------------------


def render_evaluation(evaluation: dict[str, Any]) -> None:
    """Render one ScoreResponse (api/schemas.py) -- shared by the two places
    evaluation results appear (a fresh /evaluate call and /score/{run_id})
    so the display logic exists exactly once.
    """
    score_col, verdict_col = st.columns([1, 1])
    with score_col:
        st.metric("Score", f"{evaluation['score']} / 100")
    with verdict_col:
        if evaluation["passed"]:
            st.success("PASSED")
        else:
            st.error("FAILED")

    st.write(f"**Reason:** {evaluation['reason']}")

    st.markdown("**Schema gate**")
    gate = evaluation["schema_gate"]
    (st.success if gate["passed"] else st.error)(gate["reason"])

    signal_labels = {
        "loop": "Loop signal",
        "budget": "Budget signal",
        "judge": "LLM judge signal",
    }
    signal_cols = st.columns(len(signal_labels))
    for col, (key, label) in zip(signal_cols, signal_labels.items()):
        with col:
            st.markdown(f"**{label}**")
            signal = evaluation["signals"].get(key)
            if signal is None or not signal["available"]:
                st.info("Unavailable")
            elif signal["triggered"]:
                st.warning(f"Triggered (-{signal['penalty']})")
            else:
                st.success("OK")
            if signal is not None:
                st.caption(signal["reason"])

    if evaluation["warnings"]:
        st.markdown("**Warnings**")
        for warning in evaluation["warnings"]:
            st.warning(warning)


def _truncate(text: str | None, limit: int = OUTPUT_PREVIEW_CHARS) -> str:
    if text is None:
        return ""
    return text if len(text) <= limit else text[:limit] + f"... ({len(text) - limit} more chars)"


def render_steps(steps: list[dict[str, Any]]) -> None:
    """Render one run's steps in execution order, in demo-readable form."""
    if not steps:
        st.info("This run has no recorded steps.")
        return

    for step in steps:
        label = f"Step {step['step_index']}: {step['node_name'] or '(unnamed node)'}"
        if step["tool_name"]:
            label += f"  —  tool: `{step['tool_name']}`"
        with st.expander(label):
            meta_cols = st.columns(3)
            meta_cols[0].caption(f"Tokens: {step['tokens'] if step['tokens'] is not None else '—'}")
            meta_cols[1].caption(
                f"Latency: {step['latency_ms']}ms" if step["latency_ms"] is not None else "Latency: —"
            )
            meta_cols[2].caption(f"Step ID: {step['step_id']}")

            if step["tool_args"]:
                st.markdown("**Args**")
                st.json(step["tool_args"], expanded=False)

            if step["output"]:
                st.markdown("**Output**")
                st.code(_truncate(step["output"]), language=None)


# --------------------------------------------------------------------------
# Sidebar: health indicator
# --------------------------------------------------------------------------

with st.sidebar:
    st.title("AgentScope")
    st.caption(f"Backend: {api_client.API_BASE_URL}")

    if st.button("Check backend health", use_container_width=True):
        st.session_state["health_checked"] = True

    if "health_checked" not in st.session_state:
        st.session_state["health_checked"] = True  # check once on first load

    if st.session_state["health_checked"]:
        try:
            health = api_client.get_health()
            st.success(f"Backend reachable ({health.get('status', 'ok')})")
        except ApiError as exc:
            st.error(f"Backend returned an error: {exc}")
        except requests.exceptions.RequestException as exc:
            st.error(f"Backend unreachable: {exc}")


# --------------------------------------------------------------------------
# Tabs
# --------------------------------------------------------------------------

tab_evaluate, tab_history, tab_details = st.tabs(
    ["Evaluate a query", "Run history", "Run details & scoring"]
)


# --- Tab 1: main evaluation screen ----------------------------------------

with tab_evaluate:
    st.header("Evaluate a new query")
    query = st.text_area(
        "User query", placeholder="e.g. What is the birth date of Alan Turing?", height=100
    )

    if st.button("Evaluate", type="primary"):
        if not query.strip():
            st.warning("Enter a query first.")
        else:
            try:
                with st.spinner("Running the agent and evaluating the resulting trace..."):
                    result = api_client.post_evaluate(query)
            except ApiError as exc:
                st.error(f"Evaluation failed: {exc}")
            except Exception as exc:  # noqa: BLE001 -- network errors, timeouts, etc.
                st.error(f"Could not reach the backend: {exc}")
            else:
                st.subheader("Agent answer")
                st.write(result["answer"])
                st.caption(f"run_id: {result['run_id']}")
                st.divider()
                st.subheader("Evaluation")
                render_evaluation(result["evaluation"])


# --- Tab 2: run history -----------------------------------------------------

with tab_history:
    st.header("Recent runs")

    if st.button("Refresh run list"):
        st.session_state.pop("runs_cache", None)

    if "runs_cache" not in st.session_state:
        try:
            st.session_state["runs_cache"] = api_client.get_runs()
        except ApiError as exc:
            st.error(f"Could not load runs: {exc}")
            st.session_state["runs_cache"] = []
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not reach the backend: {exc}")
            st.session_state["runs_cache"] = []

    runs = st.session_state["runs_cache"]

    if not runs:
        st.info("No runs to show yet.")
    else:
        st.dataframe(
            [
                {
                    "run_id": run["run_id"],
                    "status": run["status"],
                    "start_time": run["start_time"],
                    "total_tokens": run["total_tokens"],
                    "total_latency_ms": run["total_latency_ms"],
                }
                for run in runs
            ],
            use_container_width=True,
            hide_index=True,
        )

        run_ids = [run["run_id"] for run in runs]
        selected = st.selectbox("Select a run to inspect", run_ids, key="history_run_select")
        if st.button("View selected run"):
            st.session_state["selected_run_id"] = selected
            st.info("Switch to the 'Run details & scoring' tab to view it.")


# --- Tab 3: run details + evaluation of an existing run ---------------------

with tab_details:
    st.header("Run details")

    run_id_input = st.text_input(
        "Run ID", value=st.session_state.get("selected_run_id", ""), key="details_run_id"
    )

    if run_id_input:
        try:
            with st.spinner("Loading run..."):
                run = api_client.get_run(run_id_input)
        except ApiError as exc:
            st.error(f"Could not load run {run_id_input}: {exc}")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not reach the backend: {exc}")
        else:
            tokens = run["total_tokens"]
            latency = run["total_latency_ms"]
            meta_cols = st.columns(4)
            meta_cols[0].metric("Status", run["status"] or "—")
            meta_cols[1].metric("Total tokens", tokens if tokens is not None else "—")
            meta_cols[2].metric(
                "Total latency (ms)",
                latency if latency is not None else "—",
            )
            meta_cols[3].metric("Steps", len(run["steps"]))
            st.caption(f"Started: {run['start_time']}")

            st.subheader("Execution steps")
            render_steps(run["steps"])

            st.divider()
            st.subheader("Evaluate this run")
            if st.button("Run detectors + judge on this run", type="primary"):
                try:
                    with st.spinner("Scoring run..."):
                        evaluation = api_client.post_score(run_id_input)
                except ApiError as exc:
                    st.error(f"Scoring failed: {exc}")
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Could not reach the backend: {exc}")
                else:
                    render_evaluation(evaluation)
    else:
        st.info("Enter a run ID above, or pick one from the 'Run history' tab.")
