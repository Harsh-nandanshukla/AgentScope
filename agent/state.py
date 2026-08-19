"""Graph state schema for the AgentScope test agent.


"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """State threaded through every node in the LangGraph graph.

    Attributes:
        messages: Full conversation history (human, AI, tool messages).
            Merged via `add_messages` so nodes can return just the new
            message(s) instead of the whole history.
        notes: Scratchpad entries written by `add_note` and read by
            `read_notes`. Merged via `operator.add` so nodes can return
            just the new note(s) to append.
    """

    messages: Annotated[list[AnyMessage], add_messages]
    notes: Annotated[list[str], operator.add]
