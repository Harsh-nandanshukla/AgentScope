
from __future__ import annotations

from langgraph.graph import END, StateGraph
from langgraph.prebuilt import tools_condition

from agent.nodes import agent_node, tool_node
from agent.state import AgentState

graph_builder = StateGraph(AgentState)

graph_builder.add_node("agent", agent_node)
graph_builder.add_node("tools", tool_node)

graph_builder.set_entry_point("agent")

graph_builder.add_conditional_edges(
    "agent",
    tools_condition,
    {"tools": "tools", END: END},
)
graph_builder.add_edge("tools", "agent")

app = graph_builder.compile()
