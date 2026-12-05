from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """Shared state for the 5-iteration LangGraph agent loop."""

    messages: Annotated[list[AnyMessage], add_messages]
    iteration_count: int
    log: list[dict[str, Any]]
