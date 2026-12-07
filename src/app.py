import sys
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.agent.graph import build_agent_graph, run_agent_query
from src.config import (
    CHROMA_DIR,
    DEFAULT_AGENT_LOG_PATH,
    MAX_AGENT_ITERATIONS,
    MODEL_PATH,
    get_llm_config,
)

DISCLAIMER = (
    "Educational HR decision-support only. Predictions and policy summaries must not be used "
    "to make real employment, compensation, or termination decisions."
)

DEMO_PROMPTS: list[tuple[str, str]] = [
    (
        "1. Overtime Policy (ChromaDB)",
        "What is our company policy on overtime limits, mandatory cooldowns, and burnout prevention?",
    ),
    (
        "2. Role Support (Neo4j)",
        "Which benefits and training opportunities is a Research Scientist eligible for?",
    ),
    (
        "3. Missing Info (0 Tools)",
        "Is this Sales employee going to leave the company?",
    ),
    (
        "4. Full 3-Tool Synergy",
        (
            "Assess attrition risk for a Sales Executive in Sales earning $3,100/month, "
            "2 years at company, 2 years since last promotion, OverTime=Yes, JobSatisfaction=1, "
            "WorkLifeBalance=1. Recommend eligible support programs and cite relevant HR policies."
        ),
    ),
    (
        "5. What-If Follow-Up",
        (
            "For that same Sales Executive, how much would their attrition risk change if we "
            "stopped their overtime (OverTime=No) and improved JobSatisfaction to 3?"
        ),
    ),
    (
        "6. Validation Error Recovery",
        (
            "Predict attrition risk for a Sales Executive in Sales earning $3,500/month, "
            "2 years at company, 5 years since last promotion, OverTime=Yes, "
            "JobSatisfaction=2, WorkLifeBalance=2."
        ),
    ),
]


def check_local_artifacts() -> dict[str, bool]:
    """Check whether required local ML and ChromaDB artifacts exist on disk."""
    return {
        "ml_model": MODEL_PATH.exists(),
        "chroma_db": CHROMA_DIR.exists(),
    }


def _render_trace_expander(st: Any, steps: list[dict[str, Any]]) -> None:
    tool_steps = [s for s in steps if s.get("node") == "safe_tool_node"]
    with st.expander("Agent Trace & Tool JSON", expanded=False):
        if not steps:
            st.caption("No steps recorded.")
            return
        for step in steps:
            if step.get("node") == "llm_node":
                st.markdown(
                    f"- **Iter {step.get('iteration')} (`llm_node`)**: `{step.get('action')}`"
                    + (
                        f" → {', '.join(step.get('requested_tools') or [])}"
                        if step.get("requested_tools")
                        else ""
                    )
                )
        for idx, step in enumerate(tool_steps, start=1):
            st.markdown(
                f"**Tool #{idx}: `{step.get('tool_name')}`** "
                f"(`{step.get('tool_status')}`, `{step.get('duration_ms')}ms`)"
            )
            st.json({"args": step.get("tool_args"), "output": step.get("tool_output")})


def render_app() -> None:
    import streamlit as st

    st.set_page_config(
        page_title="HR Attrition Assistant",
        page_icon="🧭",
        layout="wide",
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "lc_history" not in st.session_state:
        st.session_state.lc_history = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None

    with st.sidebar:
        st.title("HR Attrition Assistant")
        st.caption("LangGraph · ML · Neo4j · ChromaDB")

        try:
            cfg = get_llm_config()
            st.success(f"LLM: `{cfg.provider}` / `{cfg.model}`")
            llm_ready = True
        except Exception as exc:
            st.error(f"LLM config error: {exc}")
            llm_ready = False

        artifacts = check_local_artifacts()
        col1, col2 = st.columns(2)
        col1.metric("ML Model", "Ready" if artifacts["ml_model"] else "Missing")
        col2.metric("ChromaDB", "Ready" if artifacts["chroma_db"] else "Missing")

        enable_logging = st.checkbox("Log runs to JSONL", value=True)
        if st.button("Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.lc_history = []
            st.session_state.pending_prompt = None
            st.rerun()

        st.divider()
        st.subheader("Demo Prompts")
        for label, prompt_text in DEMO_PROMPTS:
            if st.button(label, key=f"demo_{label}", use_container_width=True):
                st.session_state.pending_prompt = prompt_text

        st.divider()
        st.info(DISCLAIMER)

    st.title("Employee Attrition HR Support Assistant")
    st.caption(
        f"Dynamic {MAX_AGENT_ITERATIONS}-iteration LangGraph workflow grounded in ML predictions, "
        "Neo4j role relationships, and ChromaDB HR policies."
    )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                tools = msg.get("tools_called") or []
                tools_label = ", ".join(tools) if tools else "none"
                st.caption(
                    f"Iterations: {msg.get('iteration_count', 0)}/{MAX_AGENT_ITERATIONS} · Tools: {tools_label}"
                )
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("steps"):
                _render_trace_expander(st, msg["steps"])

    typed_prompt = st.chat_input("Ask an HR policy, role support, or attrition risk question...")
    active_prompt = typed_prompt or st.session_state.pending_prompt
    st.session_state.pending_prompt = None

    if not active_prompt:
        return

    st.session_state.messages.append({"role": "user", "content": active_prompt})
    with st.chat_message("user"):
        st.markdown(active_prompt)

    with st.chat_message("assistant"):
        if not llm_ready:
            st.error("Configure a valid LLM_API_KEY in .env before sending messages.")
            return

        log_path = DEFAULT_AGENT_LOG_PATH if enable_logging else None
        try:
            graph = build_agent_graph()
            with st.status("Running LangGraph agent...", expanded=True) as status_box:
                def on_step(entry: dict[str, Any]) -> None:
                    node = entry.get("node")
                    iteration = entry.get("iteration", "?")
                    if node == "llm_node" and entry.get("action") == "call_tools":
                        req = ", ".join(entry.get("requested_tools") or [])
                        status_box.write(f"Iter {iteration}: LLM selected `{req}`")
                    elif node == "safe_tool_node":
                        st_text = entry.get("tool_status", "unknown")
                        status_box.write(
                            f"Iter {iteration}: `{entry.get('tool_name')}` → `{st_text}` "
                            f"({entry.get('duration_ms', 0)}ms)"
                        )
                    elif node == "llm_node" and entry.get("action") == "limit_reached":
                        status_box.write(f"Iter {iteration}: Reached safety cap — synthesizing findings")

                res = run_agent_query(
                    active_prompt,
                    compiled_graph=graph,
                    history=st.session_state.lc_history,
                    log_path=log_path,
                    on_step=on_step,
                )
                status_box.update(
                    label=f"Completed in {res['iteration_count']}/{MAX_AGENT_ITERATIONS} iterations",
                    state="complete",
                    expanded=False,
                )

            tools = res.get("tools_called") or []
            tools_label = ", ".join(tools) if tools else "none"
            st.caption(
                f"Iterations: {res['iteration_count']}/{MAX_AGENT_ITERATIONS} · Tools: {tools_label}"
            )
            st.markdown(res["answer"])
            _render_trace_expander(st, res.get("log", []))

            st.session_state.lc_history = res["messages"]
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": res["answer"],
                    "iteration_count": res["iteration_count"],
                    "tools_called": tools,
                    "steps": res.get("log", []),
                }
            )
        except Exception as exc:
            st.error(f"Agent error: {exc}")


if __name__ == "__main__":
    render_app()
