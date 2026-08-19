"""Command-line entrypoint for the AgentScope test agent.

Phase 1 scope only: an interactive loop that sends a user query through
the compiled graph (agent/graph.py) and prints the assistant's final
reply. No persistence, benchmarking, or evaluation logic here.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from agent.graph import app
from agent.state import AgentState

EXIT_COMMANDS = {"exit", "quit"}


def run_query(query: str, config: RunnableConfig | None = None) -> str:
    """Run a single user query through the compiled graph.

    Args:
        query: The user's message.
        config: Optional LangChain run config, e.g. {"run_id": ...} to pin
            the resulting LangSmith trace's root run ID for a caller that
            needs to look the trace up afterward (see the FastAPI
            /evaluate endpoint). Defaults to None, matching prior
            behavior for the CLI.

    Returns:
        The assistant's final response text.
    """
    initial_state: AgentState = {"messages": [HumanMessage(content=query)], "notes": []}
    final_state = app.invoke(initial_state, config=config)
    return _extract_final_response(final_state)


def _extract_final_response(state: AgentState) -> str:
    """Return the last plain-text AI reply from a graph's final state."""
    for message in reversed(state["messages"]):
        if isinstance(message, AIMessage) and not message.tool_calls:
            return str(message.content)
    return "(no response generated)"


def main() -> None:
    """Run an interactive CLI loop, reading queries until exit/quit."""
    print("AgentScope test agent. Type 'exit' or 'quit' to stop.")

    while True:
        try:
            query = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not query:
            continue
        if query.lower() in EXIT_COMMANDS:
            break

        try:
            response = run_query(query)
        except Exception as exc:  # noqa: BLE001  (top-level CLI error boundary)
            print(f"Error: {exc}")
            continue

        print(response)


if __name__ == "__main__":
    main()
