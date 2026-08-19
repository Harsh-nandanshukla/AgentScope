"""The /score endpoint for AgentScope.

Phase 5 scope only: orchestrate the three rule-based detectors
(loop_detector, budget_detector, schema_detector) and the LLM judge
(llm_judge) for one run, then hand their result dictionaries -- unchanged
-- to detectors.aggregator.aggregate_run() for the actual scoring
decision. No scoring logic lives here; this module's only job is to call
each component safely and route failures into the shapes those
components/aggregate_run() already know how to handle.

Route handlers are plain `def`, not `async def`: every call below
(SQLAlchemy sessions, the OpenAI judge call) is blocking, sync I/O, so
FastAPI runs them in its threadpool rather than on the event loop.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any, Callable

from fastapi import APIRouter, HTTPException

from detectors.aggregator import aggregate_run
from detectors.budget_detector import check_budget
from detectors.llm_judge import judge_run
from detectors.loop_detector import detect_loop
from detectors.schema_detector import check_schema

from api.schemas import ScoreResponse

logger = logging.getLogger(__name__)

router = APIRouter()


def _safe_call(
    func: Callable[[uuid.UUID], dict[str, Any]], run_id: uuid.UUID, component_name: str
) -> dict[str, Any] | None:
    """Call a detector/judge component, never letting its failure crash the request.

    On success, returns its result dict unchanged. On any exception,
    logs it and returns None -- the documented "unavailable" input that
    aggregate_run() already knows how to handle for every one of its
    four parameters, so a single component failing doesn't invent a
    result or prevent scoring from the components that did succeed.
    """
    try:
        return func(run_id)
    except Exception:
        logger.exception("%s failed for run_id=%s", component_name, run_id)
        return None


@router.post("/score/{run_id}", response_model=ScoreResponse)
def score_run(run_id: uuid.UUID) -> dict[str, Any]:
    """Score one run by combining the rule-based detectors and the LLM judge.

    Invalid `run_id` values (not a valid UUID) never reach this
    function -- FastAPI/Pydantic reject them with a 422 response before
    the path operation is called, since `run_id` is typed as `uuid.UUID`.

    Run existence is checked via budget_detector.check_budget(), the
    only one of the four components whose documented contract raises
    (`ValueError`) specifically when no run exists for `run_id` (see
    budget_detector.load_run's docstring). That's treated as
    authoritative and turned into a 404 -- without spending a judge
    call on a run_id that can't possibly resolve to anything. Every
    other exception, from any component, is caught by `_safe_call` and
    turned into `None` rather than a fabricated result or a request
    failure; schema_detector already reports a missing run within its
    own result (`schema_valid=False`), which aggregate_run()'s
    reliability gate then fails the run on.
    """
    try:
        budget_result = check_budget(run_id)
    except ValueError:
        raise HTTPException(status_code=404, detail=f"No run found with run_id={run_id}")
    except Exception:
        logger.exception("budget_detector failed for run_id=%s", run_id)
        budget_result = None

    loop_result = _safe_call(detect_loop, run_id, "loop_detector")
    schema_result = _safe_call(check_schema, run_id, "schema_detector")
    judge_result = _safe_call(judge_run, run_id, "llm_judge")

    return aggregate_run(
        loop_result=loop_result,
        budget_result=budget_result,
        schema_result=schema_result,
        judge_result=judge_result,
        run_id=run_id,
    )
