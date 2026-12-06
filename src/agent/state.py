from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """State passed between the LLM node and Safe Tool node in LangGraph."""

    messages: Annotated[list[BaseMessage], add_messages]
    iteration_count: int
    log: list[dict[str, Any]]
