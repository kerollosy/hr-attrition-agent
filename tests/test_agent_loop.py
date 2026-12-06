import json
from typing import Any

import pytest
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from src.agent import graph as agent_graph
from src.agent.demo_llm import DemoHRChatModel
from src.agent.graph import build_agent_graph, run_agent_turn
from src.agent.logger import IterationLogger
from src.cli import main as cli_main
from src.graph.seed_neo4j import get_neo4j_config


class ScriptedChatModel(BaseChatModel):
    """Test helper chat model returning predetermined AIMessage responses."""

    responses: list[AIMessage]
    call_index: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted-test-llm"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        idx = min(self.call_index, len(self.responses) - 1)
        self.call_index += 1
        return ChatResult(generations=[ChatGeneration(message=self.responses[idx])])


@pytest.fixture
def live_neo4j_available():
    try:
        uri, user, password, database = get_neo4j_config()
    except ValueError as exc:
        pytest.skip(f"Neo4j credentials not configured: {exc}")

    from neo4j import GraphDatabase

    driver = GraphDatabase.driver(uri, auth=(user, password))
    try:
        driver.verify_connectivity()
        with driver.session(database=database) as session:
            count = session.run("MATCH (d:Department) RETURN count(d) AS c").single()["c"]
            if count == 0:
                pytest.skip("Neo4j is running but not seeded yet.")
    except Exception as exc:
        pytest.skip(f"Live Neo4j instance is unreachable: {exc}")
    finally:
        driver.close()


def _tool_names_called(state: dict[str, Any]) -> list[str]:
    return [msg.name for msg in state["messages"] if isinstance(msg, ToolMessage)]


def test_early_stop_one_tool_policy_search(tmp_path):
    log_file = tmp_path / "test_runs.jsonl"
    compiled = build_agent_graph(llm=DemoHRChatModel(), logger=IterationLogger(log_file))

    state, answer = run_agent_turn(
        compiled,
        "What is our company policy on overtime limits and burnout prevention?",
    )

    assert state["iteration_count"] == 2
    assert _tool_names_called(state) == ["search_hr_policies_tool"]
    assert "POL-02" in answer
    assert log_file.exists()
    lines = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines) >= 3


def test_missing_information_zero_tool_calls(tmp_path):
    compiled = build_agent_graph(
        llm=DemoHRChatModel(),
        logger=IterationLogger(tmp_path / "test_runs.jsonl"),
    )

    state, answer = run_agent_turn(
        compiled,
        "Is this Sales employee going to leave the company?",
    )

    assert state["iteration_count"] == 1
    assert _tool_names_called(state) == []
    assert "8 required fields" in answer


def test_graph_lookup_only_live_neo4j(live_neo4j_available, tmp_path):
    compiled = build_agent_graph(
        llm=DemoHRChatModel(),
        logger=IterationLogger(tmp_path / "test_runs.jsonl"),
    )

    state, answer = run_agent_turn(
        compiled,
        "Which training opportunities and benefits are available for a Research Scientist?",
    )

    assert state["iteration_count"] == 2
    assert _tool_names_called(state) == ["query_role_support_tool"]
    assert "BEN-02" in answer
    assert "TRN-03" in answer


def test_full_multitool_synergy_live_neo4j(live_neo4j_available, tmp_path):
    compiled = build_agent_graph(
        llm=DemoHRChatModel(),
        logger=IterationLogger(tmp_path / "test_runs.jsonl"),
    )

    state, answer = run_agent_turn(
        compiled,
        (
            "Assess attrition risk for a Sales Executive in Sales earning $3,100/month, "
            "2 years at company, 2 years since last promotion, OverTime=Yes, "
            "JobSatisfaction=1, WorkLifeBalance=1. Recommend eligible support programs "
            "and cite relevant HR policies."
        ),
    )

    assert state["iteration_count"] == 4
    assert _tool_names_called(state) == [
        "predict_attrition_tool",
        "query_role_support_tool",
        "search_hr_policies_tool",
    ]
    assert "Attrition Risk Assessment" in answer
    assert "BEN-01" in answer
    assert "POL-02" in answer


def test_what_if_comparison_calls_ml_twice(tmp_path):
    compiled = build_agent_graph(
        llm=DemoHRChatModel(),
        logger=IterationLogger(tmp_path / "test_runs.jsonl"),
    )

    state, answer = run_agent_turn(
        compiled,
        (
            "What-if comparison for a Sales Executive in Sales earning $3,100/month, "
            "2 years at company, 2 years since last promotion, OverTime=Yes, "
            "JobSatisfaction=1, WorkLifeBalance=1 if we stopped overtime and improved "
            "job satisfaction to 3?"
        ),
    )

    assert state["iteration_count"] == 3
    assert _tool_names_called(state) == [
        "predict_attrition_tool",
        "predict_attrition_tool",
    ]
    assert "What-If Attrition Comparison" in answer
    assert "Baseline:" in answer
    assert "Improved:" in answer


def test_safe_tool_node_handles_unknown_and_crashing_tools(tmp_path, monkeypatch):
    def boom(_args):
        raise RuntimeError("Simulated tool crash")

    fake_tool = type("FakeTool", (), {"name": "predict_attrition_tool", "invoke": staticmethod(boom)})()
    monkeypatch.setitem(agent_graph.TOOLS_BY_NAME, "predict_attrition_tool", fake_tool)

    scripted = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "nonexistent_tool", "args": {}, "id": "tc_1"},
                    {"name": "predict_attrition_tool", "args": {}, "id": "tc_2"},
                ],
            ),
            AIMessage(content="Handled both tool errors cleanly."),
        ]
    )
    compiled = build_agent_graph(
        llm=scripted,
        logger=IterationLogger(tmp_path / "test_runs.jsonl"),
    )

    state, answer = run_agent_turn(compiled, "Trigger tool errors")

    tool_msgs = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 2
    first_err = json.loads(tool_msgs[0].content)
    second_err = json.loads(tool_msgs[1].content)
    assert first_err["error_type"] == "unknown_tool"
    assert second_err["error_type"] == "tool_execution_failed"
    assert "Simulated tool crash" in second_err["details"]
    assert answer == "Handled both tool errors cleanly."


def test_five_iteration_safety_cap_stops_loop(tmp_path):
    looping_model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_hr_policies_tool",
                        "args": {"query": "overtime policy", "top_k": 1},
                        "id": f"tc_{i}",
                    }
                ],
            )
            for i in range(10)
        ]
    )
    compiled = build_agent_graph(
        llm=looping_model,
        max_iterations=5,
        logger=IterationLogger(tmp_path / "test_runs.jsonl"),
    )

    state, answer = run_agent_turn(compiled, "Keep looping")

    assert state["iteration_count"] == 5
    assert len(_tool_names_called(state)) == 4
    assert "maximum iteration safety limit" in answer.lower()


def test_cli_demo_single_prompt(tmp_path, capsys):
    log_file = tmp_path / "cli_runs.jsonl"
    rc = cli_main(
        [
            "--demo",
            "--log-file",
            str(log_file),
            "--prompt",
            "What is our company policy on overtime limits?",
        ]
    )
    captured = capsys.readouterr()

    assert rc == 0
    assert "POL-02" in captured.out
    assert log_file.exists()
