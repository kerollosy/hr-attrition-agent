import json
import uuid
from typing import Any, Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from src.agent.logger import IterationLogger, build_log_entry
from src.agent.state import AgentState
from src.config import MAX_ITERATIONS, build_chat_model
from src.tools.graph_tool import query_role_support_tool
from src.tools.ml_tool import predict_attrition_tool
from src.tools.vector_tool import search_hr_policies_tool

TOOLS = [
    predict_attrition_tool,
    query_role_support_tool,
    search_hr_policies_tool,
]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}

SYSTEM_PROMPT = """You are an HR Decision-Support Assistant. Use your 3 tools to answer questions accurately:
- predict_attrition_tool: predicts quit risk from 8 required employee attributes (call once per scenario for what-if comparisons).
- query_role_support_tool: fetches eligible benefits, trainings, and governing policies from Neo4j.
- search_hr_policies_tool: searches HR policy docs (POL-01 to POL-06) in ChromaDB.

Rules:
- Ground every number, benefit, training, and policy citation strictly in tool JSON outputs.
- If required inputs are missing, ask a clarifying question (0 tool calls) instead of guessing.
- Stop early once you have enough data; on tool errors, follow the error hint.
- Include the tool's educational-use disclaimer whenever reporting attrition predictions."""


def _preview_text(content: Any, limit: int = 160) -> str:
    text = content if isinstance(content, str) else str(content)
    compact = " ".join(text.split())
    return compact[:limit] + ("..." if len(compact) > limit else "")


def _compact_tool_payload(result: dict[str, Any], tool_name: str) -> dict[str, Any]:
    """Trim redundant metadata and verbose passages from successful tool outputs to save LLM tokens."""
    if result.get("status") != "ok":
        return result

    if tool_name == "query_role_support_tool":
        compact = {k: v for k, v in result.items() if k != "tool"}
        compact["benefits"] = [
            {
                "id": b.get("id"),
                "name": b.get("name"),
                "description": _preview_text(b.get("description", ""), 140),
                "policy_id": b.get("policy_id"),
            }
            for b in result.get("benefits", [])
        ]
        compact["trainings"] = [
            {
                "id": t.get("id"),
                "name": t.get("name"),
                "format": t.get("format"),
                "duration": t.get("duration"),
                "policy_id": t.get("policy_id"),
            }
            for t in result.get("trainings", [])
        ]
        compact["related_policies"] = [
            {"policy_id": p.get("policy_id"), "title": p.get("title")}
            for p in result.get("related_policies", [])
        ]
        return compact

    if tool_name == "search_hr_policies_tool":
        return {
            "status": "ok",
            "query": result.get("query"),
            "results": [
                {
                    "policy_id": r.get("policy_id"),
                    "doc_title": r.get("doc_title"),
                    "section": r.get("section"),
                    "relevance_score": r.get("relevance_score"),
                    "passage": _preview_text(r.get("passage", ""), 420),
                }
                for r in result.get("results", [])
            ],
        }

    return {k: v for k, v in result.items() if k != "tool"}


def _trim_prior_turn_tool_history(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Keep current-turn tool traces intact while stripping bulky raw tool outputs from older turns."""
    last_human_idx = -1
    for idx, msg in enumerate(messages):
        if isinstance(msg, HumanMessage):
            last_human_idx = idx

    if last_human_idx <= 0:
        return messages

    trimmed: list[BaseMessage] = []
    for msg in messages[:last_human_idx]:
        if isinstance(msg, ToolMessage):
            continue
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None) and not msg.content:
            continue
        trimmed.append(msg)
    trimmed.extend(messages[last_human_idx:])
    return trimmed


def _normalize_tool_result(raw_result: Any, tool_name: str) -> dict[str, Any]:
    if isinstance(raw_result, dict):
        return raw_result
    if isinstance(raw_result, str):
        try:
            parsed = json.loads(raw_result)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
        return {"status": "ok", "tool": tool_name, "result": raw_result}
    return {"status": "ok", "tool": tool_name, "result": raw_result}


def build_agent_graph(
    llm=None,
    max_iterations: int = MAX_ITERATIONS,
    logger: IterationLogger | None = None,
    session_id: str | None = None,
):
    """Build and compile the LangGraph StateGraph for the HR Attrition Assistant."""
    base_llm = llm if llm is not None else build_chat_model()
    llm_with_tools = base_llm.bind_tools(TOOLS)
    active_logger = logger if logger is not None else IterationLogger()
    active_session_id = session_id or str(uuid.uuid4())[:8]

    def llm_node(state: AgentState) -> dict[str, Any]:
        next_iteration = state.get("iteration_count", 0) + 1
        messages = _trim_prior_turn_tool_history(list(state.get("messages", [])))
        prompt_messages: list[BaseMessage] = [SystemMessage(content=SYSTEM_PROMPT), *messages]

        if next_iteration >= max_iterations:
            prompt_messages.append(
                SystemMessage(
                    content=(
                        f"You have reached iteration {next_iteration} of {max_iterations}. "
                        "Do not call any more tools. Provide your final grounded response "
                        "using only the tool outputs gathered so far."
                    )
                )
            )
            response = base_llm.invoke(prompt_messages)
            if getattr(response, "tool_calls", None):
                fallback_text = (
                    response.content
                    if isinstance(response.content, str) and response.content.strip()
                    else (
                        "Reached the maximum iteration safety limit (5) before completing "
                        "additional tool calls. Please review the findings gathered so far "
                        "or narrow your request."
                    )
                )
                response = AIMessage(content=fallback_text)
        else:
            response = llm_with_tools.invoke(prompt_messages)

        tool_calls = getattr(response, "tool_calls", None) or []
        if tool_calls:
            event = "tool_request"
            summary = f"Requested tools: {[tc.get('name') for tc in tool_calls]}"
        elif next_iteration >= max_iterations:
            event = "limit_reached"
            summary = _preview_text(response.content)
        else:
            event = "final_response"
            summary = _preview_text(response.content)

        entry = build_log_entry(
            session_id=active_session_id,
            iteration=next_iteration,
            node="llm_node",
            event=event,
            summary=summary,
        )
        persisted = active_logger.log_event(entry)

        return {
            "messages": [response],
            "iteration_count": next_iteration,
            "log": [*state.get("log", []), persisted],
        }

    def safe_tool_node(state: AgentState) -> dict[str, Any]:
        current_iteration = state.get("iteration_count", 0)
        last_message = state["messages"][-1]
        tool_calls = getattr(last_message, "tool_calls", None) or []

        tool_messages: list[ToolMessage] = []
        new_logs = list(state.get("log", []))

        for tc in tool_calls:
            tool_name = tc.get("name", "unknown_tool")
            tool_args = tc.get("args") or {}
            tool_call_id = tc.get("id") or str(uuid.uuid4())

            tool_fn = TOOLS_BY_NAME.get(tool_name)
            if tool_fn is None:
                result_dict: dict[str, Any] = {
                    "status": "error",
                    "tool": tool_name,
                    "error_type": "unknown_tool",
                    "message": f"Unknown tool '{tool_name}'.",
                    "hint": f"Use one of: {', '.join(TOOLS_BY_NAME)}.",
                }
            else:
                try:
                    raw_result = tool_fn.invoke(tool_args)
                    result_dict = _normalize_tool_result(raw_result, tool_name)
                except Exception as exc:
                    result_dict = {
                        "status": "error",
                        "tool": tool_name,
                        "error_type": "tool_execution_failed",
                        "message": f"Unexpected exception while running {tool_name}.",
                        "hint": "Internal problem. Do not ask the user for input; explain that the tool encountered an error.",
                        "details": str(exc),
                    }

            compact_payload = _compact_tool_payload(result_dict, tool_name)
            tool_messages.append(
                ToolMessage(
                    content=json.dumps(compact_payload, ensure_ascii=False, separators=(",", ":")),
                    tool_call_id=tool_call_id,
                    name=tool_name,
                )
            )

            entry = build_log_entry(
                session_id=active_session_id,
                iteration=current_iteration,
                node="safe_tool_node",
                event="tool_result",
                tool_name=tool_name,
                tool_args=tool_args if isinstance(tool_args, dict) else {"raw": tool_args},
                tool_status=result_dict.get("status"),
                error_type=result_dict.get("error_type"),
                summary=_preview_text(result_dict.get("message") or result_dict.get("status")),
            )
            new_logs.append(active_logger.log_event(entry))

        return {
            "messages": tool_messages,
            "log": new_logs,
        }

    def route_after_llm(state: AgentState) -> Literal["safe_tool_node", "__end__"]:
        last_message = state["messages"][-1]
        has_tool_calls = bool(getattr(last_message, "tool_calls", None))
        if has_tool_calls and state.get("iteration_count", 0) < max_iterations:
            return "safe_tool_node"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("llm_node", llm_node)
    graph.add_node("safe_tool_node", safe_tool_node)
    graph.add_edge(START, "llm_node")
    graph.add_conditional_edges(
        "llm_node",
        route_after_llm,
        {"safe_tool_node": "safe_tool_node", END: END},
    )
    graph.add_edge("safe_tool_node", "llm_node")

    return graph.compile()


def run_agent_turn(
    compiled_graph,
    user_message: str,
    state: AgentState | None = None,
) -> tuple[AgentState, str]:
    """Execute one user turn through the compiled LangGraph agent."""
    prior_messages = list(state.get("messages", [])) if state else []
    prior_logs = list(state.get("log", [])) if state else []

    input_state: AgentState = {
        "messages": [*prior_messages, HumanMessage(content=user_message)],
        "iteration_count": 0,
        "log": prior_logs,
    }
    result_state = compiled_graph.invoke(input_state)
    final_message = result_state["messages"][-1]
    answer_text = (
        final_message.content
        if isinstance(final_message.content, str)
        else json.dumps(final_message.content, ensure_ascii=False)
    )
    return result_state, answer_text
