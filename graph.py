from __future__ import annotations

import json
from typing import Any, Dict, List, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import END, StateGraph

from chains import build_responder_chain, build_reviser_chain
from tools import get_search_tool

# Load environment variables for OpenAI and Tavily keys
load_dotenv()


class AgentState(TypedDict):
    messages: List[BaseMessage]
    search_queries: List[str]
    search_results: List[str]
    revision_number: int


def call_responder(state: AgentState) -> AgentState:
    responder_chain, _ = build_responder_chain()
    result = responder_chain.invoke({"messages": state["messages"]})
    payload = _extract_tool_payload(result)

    answer = payload.get("answer")
    reflection = payload.get("reflection", {})
    search_queries = payload.get("search_queries", [])

    summary = (
        f"Answer draft:\n{answer}\n\n"
        f"Reflection (missing): {reflection.get('missing')}\n"
        f"Reflection (superfluous): {reflection.get('superfluous')}\n"
        f"Search queries: {search_queries}"
    )
    updated_messages = [*state["messages"], AIMessage(content=summary)]

    return {
        "messages": updated_messages,
        "search_queries": list(search_queries),
        "search_results": state.get("search_results", []),
        "revision_number": state.get("revision_number", 0),
    }


def call_search_tool(state: AgentState) -> AgentState:
    tool = get_search_tool(max_results=3)
    results: List[str] = []
    for query in state.get("search_queries", []):
        tool_result = tool.invoke({"query": query})
        results.append(json.dumps(tool_result, indent=2))

    updated_messages = [
        *state["messages"],
        AIMessage(content=f"Search results gathered for queries: {state.get('search_queries', [])}"),
    ]

    return {
        "messages": updated_messages,
        "search_queries": state.get("search_queries", []),
        "search_results": results,
        "revision_number": state.get("revision_number", 0),
    }


def call_reviser(state: AgentState) -> AgentState:
    reviser_chain, _ = build_reviser_chain()
    search_results_str = "\n\n".join(state.get("search_results", [])) or "No search results."
    result = reviser_chain.invoke(
        {
            "messages": state["messages"],
            "search_results": search_results_str,
        }
    )
    payload = _extract_tool_payload(result)

    revised_answer = payload.get("answer")
    references = payload.get("references", [])
    reflection = payload.get("reflection", {})

    revision_summary = (
        f"Revised answer:\n{revised_answer}\n\n"
        f"Reflection (missing): {reflection.get('missing')}\n"
        f"Reflection (superfluous): {reflection.get('superfluous')}\n"
        f"References: {references}"
    )

    updated_messages = [*state["messages"], AIMessage(content=revision_summary)]

    return {
        "messages": updated_messages,
        "search_queries": state.get("search_queries", []),
        "search_results": state.get("search_results", []),
        "revision_number": state.get("revision_number", 0) + 1,
    }


def decide_to_finish(state: AgentState) -> bool:
    # Stop after one revision pass to mirror the tutorial's loop.
    return state.get("revision_number", 0) >= 1


def _extract_tool_payload(result: Any) -> Dict[str, Any]:
    """Normalize tool-call parser output to a dict of arguments."""
    tool_result = result
    if isinstance(tool_result, list) and tool_result:
        tool_result = tool_result[0]
    if hasattr(tool_result, "args"):
        try:
            return dict(tool_result.args)  # type: ignore[arg-type]
        except Exception:
            pass
    if isinstance(tool_result, dict):
        return (
            tool_result.get("arguments")
            or tool_result.get("args")
            or tool_result
        )
    return {"raw": tool_result}


def build_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("responder", call_responder)
    workflow.add_node("search", call_search_tool)
    workflow.add_node("reviser", call_reviser)

    workflow.set_entry_point("responder")
    workflow.add_edge("responder", "search")
    workflow.add_edge("search", "reviser")
    workflow.add_conditional_edges("reviser", decide_to_finish, {True: END, False: "search"})

    return workflow.compile()


def main():
    app = build_graph()
    initial_state: AgentState = {
        "messages": [HumanMessage(content="Write about the application of LLMs in Mechanical Engineering.")],
        "search_queries": [],
        "search_results": [],
        "revision_number": 0,
    }

    for step, state in enumerate(app.stream(initial_state)):
        print(f"\n--- Step {step} ---")
        if isinstance(state, dict) and "messages" in state:
            last_message = state["messages"][-1]
            print(getattr(last_message, "content", last_message))
        else:
            print(state)


if __name__ == "__main__":
    main()
