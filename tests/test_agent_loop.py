import json
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from src.agent.graph import run_agent_query
from src.agent.logger import read_jsonl_logs
from src.config import HF_BASE_URL, get_llm_config
from src.tools import graph_tool


class FakeLLM:
    def __init__(self, responses: list[AIMessage]):
        self.responses = responses
        self.calls = 0

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        idx = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        return self.responses[idx]


@pytest.fixture
def mock_neo4j(monkeypatch):
    record = {
        "job_role": "Sales Executive",
        "work_mode": "Full Hybrid",
        "level_band": "Mid-Senior",
        "departments": ["Sales"],
        "benefits": [{"id": "BEN-01", "name": "Full Hybrid", "category": "Flexible Work", "description": "...", "policy_id": "POL-01"}],
        "trainings": [{"id": "TRN-02", "name": "Sales Mastery", "format": "Workshop", "duration": "8 weeks", "description": "...", "policy_id": "POL-04"}],
        "related_policies": [{"policy_id": "POL-01", "title": "Flexible Work", "category": "HR Policy", "source_file": "pol01_flexible_work.md"}],
    }
    session = MagicMock()
    session.run.return_value.single.return_value = record
    driver = MagicMock()
    driver.session.return_value.__enter__.return_value = session
    monkeypatch.setattr(graph_tool, "_get_driver", lambda: driver)
    yield
    graph_tool.close_driver()


def test_early_stop_chroma_only(tmp_path):
    log_file = tmp_path / "runs.jsonl"
    llm = FakeLLM([
        AIMessage(content="", tool_calls=[{"id": "1", "name": "search_hr_policies_tool", "args": {"query": "overtime limits", "top_k": 2}}]),
        AIMessage(content="Per POL-02, overtime is capped at 10 hours/week."),
    ])
    res = run_agent_query("Overtime policy?", llm=llm, log_path=log_file)
    assert res["iteration_count"] == 2
    assert res["tools_called"] == ["search_hr_policies_tool"]
    assert "POL-02" in res["answer"]
    assert read_jsonl_logs(log_file)[-1]["record_type"] == "run_summary"


def test_graph_lookup_only(mock_neo4j, tmp_path):
    llm = FakeLLM([
        AIMessage(content="", tool_calls=[{"id": "1", "name": "query_role_support_tool", "args": {"job_role": "Sales Executive", "department": "Sales"}}]),
        AIMessage(content="Eligible for BEN-01 and TRN-02."),
    ])
    res = run_agent_query("Benefits for Sales Executive?", llm=llm, log_path=tmp_path / "g.jsonl")
    assert res["iteration_count"] == 2
    assert res["tools_called"] == ["query_role_support_tool"]


def test_clarifying_question_zero_tools(tmp_path):
    llm = FakeLLM([AIMessage(content="Please share JobRole, OverTime, MonthlyIncome, and tenure details.")])
    res = run_agent_query("Will this Sales employee leave?", llm=llm, log_path=tmp_path / "c.jsonl")
    assert res["iteration_count"] == 1
    assert res["tools_called"] == []


def test_full_three_tool_chain_and_what_if(mock_neo4j, tmp_path):
    profile = {
        "OverTime": "Yes", "JobRole": "Sales Executive", "Department": "Sales",
        "JobSatisfaction": 1, "WorkLifeBalance": 1, "MonthlyIncome": 3100,
        "YearsAtCompany": 2, "YearsSinceLastPromotion": 2,
    }
    llm = FakeLLM([
        AIMessage(content="", tool_calls=[{"id": "1", "name": "predict_attrition_tool", "args": profile}]),
        AIMessage(content="", tool_calls=[{"id": "2", "name": "query_role_support_tool", "args": {"job_role": "Sales Executive", "department": "Sales"}}]),
        AIMessage(content="", tool_calls=[{"id": "3", "name": "search_hr_policies_tool", "args": {"query": "overtime burnout", "top_k": 2}}]),
        AIMessage(content="High risk; recommend BEN-01, TRN-02, POL-02."),
    ])
    res = run_agent_query("Assess risk and retention plan.", llm=llm, log_path=tmp_path / "m.jsonl")
    assert res["iteration_count"] == 4
    assert res["tools_called"] == ["predict_attrition_tool", "query_role_support_tool", "search_hr_policies_tool"]

    what_if_llm = FakeLLM([
        AIMessage(content="", tool_calls=[
            {"id": "a", "name": "predict_attrition_tool", "args": profile},
            {"id": "b", "name": "predict_attrition_tool", "args": {**profile, "OverTime": "No", "JobSatisfaction": 3}},
        ]),
        AIMessage(content="Risk drops without overtime."),
    ])
    wif = run_agent_query("What if OverTime=No and JobSatisfaction=3?", llm=what_if_llm, log_path=tmp_path / "w.jsonl")
    tool_msgs = [json.loads(m.content) for m in wif["messages"] if isinstance(m, ToolMessage)]
    assert tool_msgs[1]["attrition_probability"] < tool_msgs[0]["attrition_probability"]


def test_safe_tool_node_errors_and_five_iteration_cap(monkeypatch, tmp_path):
    from src.agent import graph as graph_module

    broken = MagicMock()
    broken.invoke.side_effect = RuntimeError("boom")
    monkeypatch.setitem(graph_module.TOOL_MAP, "search_hr_policies_tool", broken)

    err_llm = FakeLLM([
        AIMessage(content="", tool_calls=[
            {"id": "1", "name": "predict_attrition_tool", "args": {"Department": "Sales"}},
            {"id": "2", "name": "missing_tool", "args": {}},
            {"id": "3", "name": "search_hr_policies_tool", "args": {"query": "overtime"}},
        ]),
        AIMessage(content="Handled errors."),
    ])
    err_res = run_agent_query("Test errors", llm=err_llm, log_path=tmp_path / "e.jsonl")
    payloads = [json.loads(m.content) for m in err_res["messages"] if isinstance(m, ToolMessage)]
    assert [p["error_type"] for p in payloads] == ["validation_error", "unknown_tool", "tool_execution_error"]

    loop_llm = FakeLLM([
        AIMessage(content="", tool_calls=[{"id": f"x{i}", "name": "predict_attrition_tool", "args": {"Department": "Sales"}}])
        for i in range(6)
    ])
    cap_res = run_agent_query("Loop forever", llm=loop_llm, log_path=tmp_path / "cap.jsonl")
    assert cap_res["iteration_count"] == 5
    assert len(cap_res["tools_called"]) == 4
    assert "safety limit" in cap_res["answer"]


def test_huggingface_config(monkeypatch):
    for var in ("LLM_API_KEY", "HF_TOKEN", "HUGGINGFACEHUB_API_TOKEN", "LLM_MODEL", "LLM_BASE_URL"):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv("LLM_API_KEY", "your_api_key_here")
    with pytest.raises(RuntimeError, match="Missing HuggingFace API key"):
        get_llm_config(load_env=False)

    monkeypatch.delenv("LLM_API_KEY")
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    cfg = get_llm_config(load_env=False)
    assert cfg["api_key"] == "hf_test_token"
    assert cfg["base_url"] == HF_BASE_URL
