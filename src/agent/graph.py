import json
import time
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from src.agent.logger import log_agent_run, utc_now_iso
from src.agent.state import AgentState
from src.config import DEFAULT_AGENT_LOG_PATH, MAX_AGENT_ITERATIONS, build_chat_model
from src.tools.graph_tool import query_role_support_tool
from src.tools.ml_tool import predict_attrition_tool
from src.tools.vector_tool import search_hr_policies_tool

TOOLS = [predict_attrition_tool, search_hr_policies_tool, query_role_support_tool]
TOOL_MAP = {t.name: t for t in TOOLS}

SYSTEM_PROMPT = (
    "You are an Employee Attrition HR Support Assistant.\n"
    "Rules:\n"
    "1. Ground every number, risk tier, benefit, training, and policy strictly in JSON tool outputs; never guess.\n"
    "2. Stop early: call only the needed tool(s) (ChromaDB for policies, Neo4j for role benefits/trainings, ML for attrition risk).\n"
    "3. Clarify missing inputs: predict_attrition_tool requires all 8 fields (OverTime, JobRole, Department, "
    "JobSatisfaction, WorkLifeBalance, MonthlyIncome, YearsAtCompany, YearsSinceLastPromotion). Ask if any are missing.\n"
    "4. Handle tool errors (status='error') using details/hint without fabricating data.\n"
    "5. Cite Policy/Benefit/Training IDs (e.g. POL-02, BEN-01, TRN-02) and include an educational decision-support disclaimer."
)


def _compact_for_llm(payload: dict[str, Any], tool_name: str) -> dict[str, Any]:
    """Strip redundant metadata from successful tool outputs before placing them in ToolMessage."""
    if payload.get("status") != "ok":
        return payload

    if tool_name == "search_hr_policies_tool":
        return {
            "status": "ok",
            "query": payload.get("query"),
            "results": [
                {
                    "policy_id": r.get("policy_id"),
                    "score": r.get("relevance_score"),
                    "passage": r.get("passage"),
                }
                for r in payload.get("results", [])
            ],
        }

    if tool_name == "query_role_support_tool":
        compact = {
            k: v
            for k, v in payload.items()
            if k not in {"tool", "benefits", "trainings", "related_policies"}
        }
        compact["benefits"] = [
            {
                "id": b.get("id"),
                "name": b.get("name"),
                "description": b.get("description"),
                "policy_id": b.get("policy_id"),
            }
            for b in payload.get("benefits", [])
        ]
        compact["trainings"] = [
            {
                "id": t.get("id"),
                "name": t.get("name"),
                "format": t.get("format"),
                "duration": t.get("duration"),
                "policy_id": t.get("policy_id"),
            }
            for t in payload.get("trainings", [])
        ]
        compact["related_policies"] = [
            {
                "policy_id": p.get("policy_id"),
                "title": p.get("title"),
            }
            for p in payload.get("related_policies", [])
        ]
        return compact

    return {k: v for k, v in payload.items() if k != "tool"}


def _trim_prior_turn_tool_history(
    messages: list[AnyMessage],
    max_prior_messages: int = 6,
) -> list[AnyMessage]:
    """Keep current-turn tool traces intact while stripping prior-turn tool messages and dangling tool_calls."""
    last_human_idx = -1
    for idx, msg in enumerate(messages):
        if isinstance(msg, HumanMessage):
            last_human_idx = idx

    if last_human_idx <= 0:
        return messages

    trimmed: list[AnyMessage] = []
    for msg in messages[:last_human_idx]:
        if isinstance(msg, ToolMessage):
            continue
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            has_text = (
                bool(msg.content.strip())
                if isinstance(msg.content, str)
                else bool(msg.content)
            )
            if has_text:
                trimmed.append(AIMessage(content=msg.content))
            continue
        trimmed.append(msg)

    if max_prior_messages > 0 and len(trimmed) > max_prior_messages:
        trimmed = trimmed[-max_prior_messages:]

    trimmed.extend(messages[last_human_idx:])
    return trimmed


def _build_final_synthesis_prompt(
    prompt: list[AnyMessage],
    max_iterations: int,
) -> list[AnyMessage]:
    """Convert conversation + tool outputs into a tool-free prompt for final synthesis on iteration N."""
    clean_messages: list[AnyMessage] = []
    tool_summaries: list[str] = []

    for msg in prompt:
        if isinstance(msg, ToolMessage):
            tool_name = msg.name or "tool"
            content = msg.content if isinstance(msg.content, str) else json.dumps(msg.content, ensure_ascii=False)
            tool_summaries.append(f"- {tool_name}: {content}")
            continue
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            has_text = (
                bool(msg.content.strip())
                if isinstance(msg.content, str)
                else bool(msg.content)
            )
            if has_text:
                clean_messages.append(AIMessage(content=msg.content))
            continue
        clean_messages.append(msg)

    tool_block = "\n".join(tool_summaries) if tool_summaries else "(no tool outputs collected)"
    clean_messages.append(
        HumanMessage(
            content=(
                f"Tool outputs gathered so far:\n{tool_block}\n\n"
                f"You have reached iteration {max_iterations} of {max_iterations} (the final step). "
                "Do NOT call any tools. Using ONLY the tool outputs above, provide your final "
                "grounded response summarizing: (1) what you found so far, and (2) what is still "
                "unresolved or could not be checked."
            )
        )
    )
    return clean_messages


def _build_limit_fallback(log_entries: list[dict[str, Any]], requested: list[str], max_iterations: int) -> str:
    completed = [
        f"{entry['tool_name']} ({entry.get('tool_status', 'unknown')})"
        for entry in log_entries
        if entry.get("node") == "safe_tool_node"
    ]
    found_part = ", ".join(completed) if completed else "none"
    unresolved_part = ", ".join(requested) if requested else "additional tool verification"
    return (
        f"Reached the {max_iterations}-iteration safety limit. "
        f"Completed tools so far: {found_part}. "
        f"Still unresolved: {unresolved_part}. Please refine or split your request."
    )


def build_agent_graph(llm=None, max_iterations: int = MAX_AGENT_ITERATIONS):
    """Build and compile the 5-iteration LangGraph workflow."""
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1.")

    base_llm = llm if llm is not None else build_chat_model()
    llm_with_tools = base_llm.bind_tools(TOOLS)

    def llm_node(state: AgentState) -> dict[str, Any]:
        next_iter = state.get("iteration_count", 0) + 1
        history = _trim_prior_turn_tool_history(list(state.get("messages", [])))
        prompt = (
            history
            if history and isinstance(history[0], SystemMessage)
            else [SystemMessage(content=SYSTEM_PROMPT), *history]
        )

        if next_iter >= max_iterations:
            final_prompt = _build_final_synthesis_prompt(prompt, max_iterations)
            action = "limit_reached"
            requested: list[str] = []
            try:
                response = base_llm.invoke(final_prompt)
                tool_calls = list(getattr(response, "tool_calls", None) or [])
                requested = [str(tc.get("name", "")) for tc in tool_calls]
                if tool_calls:
                    has_text = (
                        bool(response.content.strip())
                        if isinstance(response.content, str)
                        else bool(response.content)
                    )
                    fallback_text = (
                        response.content
                        if has_text
                        else _build_limit_fallback(state.get("log", []), requested, max_iterations)
                    )
                    response = AIMessage(content=fallback_text)
            except Exception:
                response = AIMessage(
                    content=_build_limit_fallback(state.get("log", []), requested, max_iterations)
                )
        else:
            response = llm_with_tools.invoke(prompt)
            tool_calls = list(getattr(response, "tool_calls", None) or [])
            requested = [str(tc.get("name", "")) for tc in tool_calls]
            action = "call_tools" if tool_calls else "final_answer"

        entry = {
            "timestamp": utc_now_iso(),
            "iteration": next_iter,
            "node": "llm_node",
            "action": action,
            "requested_tools": requested,
            "preview": str(response.content)[:200],
        }
        return {
            "messages": [response],
            "iteration_count": next_iter,
            "log": [*state.get("log", []), entry],
        }

    def safe_tool_node(state: AgentState) -> dict[str, Any]:
        last_msg = state["messages"][-1]
        tool_calls = list(getattr(last_msg, "tool_calls", None) or [])
        iteration = state.get("iteration_count", 0)
        tool_messages: list[ToolMessage] = []
        updated_log = list(state.get("log", []))

        for idx, tc in enumerate(tool_calls):
            name = str(tc.get("name", ""))
            args = tc.get("args") or {}
            call_id = str(tc.get("id") or f"call_{iteration}_{idx}")
            t0 = time.perf_counter()

            tool_obj = TOOL_MAP.get(name)
            if tool_obj is None:
                payload: dict[str, Any] = {
                    "status": "error",
                    "tool": name,
                    "error_type": "unknown_tool",
                    "message": f"Unknown tool '{name}'.",
                }
            else:
                try:
                    out = tool_obj.invoke(args)
                    payload = out if isinstance(out, dict) else {"status": "ok", "tool": name, "result": out}
                except Exception as exc:
                    payload = {
                        "status": "error",
                        "tool": name,
                        "error_type": "tool_execution_error",
                        "message": str(exc),
                    }

            compact_payload = _compact_for_llm(payload, name)
            tool_messages.append(
                ToolMessage(
                    content=json.dumps(
                        compact_payload,
                        ensure_ascii=False,
                        separators=(",", ":"),
                        default=str,
                    ),
                    tool_call_id=call_id,
                    name=name,
                )
            )
            updated_log.append(
                {
                    "timestamp": utc_now_iso(),
                    "iteration": iteration,
                    "node": "safe_tool_node",
                    "action": "tool_execution",
                    "tool_name": name,
                    "tool_args": args,
                    "tool_status": payload.get("status", "unknown"),
                    "error_type": payload.get("error_type"),
                    "tool_output": payload,
                    "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
                }
            )

        return {"messages": tool_messages, "log": updated_log}

    def route_after_llm(state: AgentState) -> Literal["safe_tool_node", "end"]:
        last_msg = state["messages"][-1]
        if getattr(last_msg, "tool_calls", None) and state.get("iteration_count", 0) < max_iterations:
            return "safe_tool_node"
        return "end"

    workflow = StateGraph(AgentState)
    workflow.add_node("llm_node", llm_node)
    workflow.add_node("safe_tool_node", safe_tool_node)
    workflow.add_edge(START, "llm_node")
    workflow.add_conditional_edges(
        "llm_node",
        route_after_llm,
        {"safe_tool_node": "safe_tool_node", "end": END},
    )
    workflow.add_edge("safe_tool_node", "llm_node")
    return workflow.compile()


def run_agent_query(
    user_query: str,
    *,
    llm=None,
    compiled_graph=None,
    history: list[AnyMessage] | None = None,
    max_iterations: int = MAX_AGENT_ITERATIONS,
    log_path: Path | str | None = DEFAULT_AGENT_LOG_PATH,
) -> dict[str, Any]:
    """Run one HR query through the LangGraph agent and log iterations to JSONL."""
    cleaned = user_query.strip()
    if not cleaned:
        raise ValueError("user_query must be non-empty.")

    graph = compiled_graph or build_agent_graph(llm=llm, max_iterations=max_iterations)
    result = graph.invoke(
        {
            "messages": [*(history or []), HumanMessage(content=cleaned)],
            "iteration_count": 0,
            "log": [],
        }
    )

    answer = next(
        (str(m.content).strip() for m in reversed(result["messages"]) if isinstance(m, AIMessage)),
        "",
    )
    steps = result.get("log", [])
    tools_called = [e["tool_name"] for e in steps if e.get("node") == "safe_tool_node"]
    iterations = int(result.get("iteration_count", 0))

    run_id = (
        log_agent_run(
            user_query=cleaned,
            iteration_count=iterations,
            steps=steps,
            final_answer=answer,
            tools_called=tools_called,
            log_path=log_path,
        )
        if log_path is not None
        else None
    )

    return {
        "run_id": run_id,
        "answer": answer,
        "iteration_count": iterations,
        "tools_called": tools_called,
        "log": steps,
        "messages": result["messages"],
    }
