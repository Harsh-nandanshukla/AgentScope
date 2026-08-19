
from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from agent.graph import app
from agent.state import AgentState

EXIT_COMMANDS = {"exit", "quit"}


def run_query(query: str, config: RunnableConfig | None = None) -> str:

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
