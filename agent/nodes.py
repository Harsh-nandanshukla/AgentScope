

from __future__ import annotations

from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import ToolNode

from agent.config import settings
from agent.prompts import SYSTEM_PROMPT
from agent.state import AgentState
from agent.tools import TOOLS

llm = ChatOpenAI(model=settings.agent_model, api_key=settings.openai_api_key)
llm_with_tools = llm.bind_tools(TOOLS)


def agent_node(state: AgentState) -> dict:
    """Invoke the LLM on the current conversation and return its reply.

    The system prompt is prepended for this call only, not persisted into
    `state["messages"]`, so prompts.py stays the single source of truth
    instead of being duplicated into every stored transcript.
    """
    response = llm_with_tools.invoke(
        [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
    )
    return {"messages": [response]}


tool_node = ToolNode(TOOLS)
