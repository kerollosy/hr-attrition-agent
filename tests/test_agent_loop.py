import json
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from src import app, cli
from src.agent import graph as graph_module
from src.agent.graph import (
    _build_final_synthesis_prompt,
    _trim_prior_turn_tool_history,
    run_agent_query,
)
from src.agent.logger import read_jsonl_logs
from src.config import GROQ_BASE_URL, HF_BASE_URL, OLLAMA_BASE_URL, get_llm_config
from src.graph.seed_neo4j import get_neo4j_config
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
        "benefits": [
            {
                "id": "BEN-01",
                "name": "Full Hybrid",
                "category": "Flexible Work",
                "description": "...",
                "policy_id": "POL-01",
            }
        ],
        "trainings": [
            {
                "id": "TRN-02",
                "name": "Sales Mastery",
                "format": "Workshop",
                "duration": "8 weeks",
                "description": "...",
                "policy_id": "POL-04",
            }
        ],
        "related_policies": [
            {
                "policy_id": "POL-01",
                "title": "Flexible Work",
                "category": "HR Policy",
                "source_file": "pol01_flexible_work.md",
            }
        ],
    }
    session = MagicMock()
    session.run.return_value.single.return_value = record
    driver = MagicMock()
    driver.session.return_value.__enter__.return_value = session
    monkeypatch.setattr(graph_tool, "_get_driver", lambda: driver)
    yield
    graph_tool.close_driver()


@pytest.fixture
def live_neo4j_ready():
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


def test_early_stop_chroma_only(tmp_path):
    log_file = tmp_path / "runs.jsonl"
    llm = FakeLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "1",
                        "name": "search_hr_policies_tool",
                        "args": {"query": "overtime limits", "top_k": 2},
                    }
                ],
            ),
            AIMessage(content="Per POL-02, overtime is capped at 10 hours/week."),
        ]
    )
    res = run_agent_query("Overtime policy?", llm=llm, log_path=log_file)
    assert res["iteration_count"] == 2
    assert res["tools_called"] == ["search_hr_policies_tool"]
    assert "POL-02" in res["answer"]

    records = read_jsonl_logs(log_file)
    tool_steps = [r for r in records if r.get("node") == "safe_tool_node"]
    assert len(tool_steps) == 1
    assert tool_steps[0]["tool_args"] == {"query": "overtime limits", "top_k": 2}
    assert tool_steps[0]["tool_output"]["status"] == "ok"
    assert tool_steps[0]["tool_output"]["results"][0]["policy_id"] == "POL-02"
    assert records[-1]["record_type"] == "run_summary"


def test_graph_lookup_only(mock_neo4j, tmp_path):
    llm = FakeLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "1",
                        "name": "query_role_support_tool",
                        "args": {"job_role": "Sales Executive", "department": "Sales"},
                    }
                ],
            ),
            AIMessage(content="Eligible for BEN-01 and TRN-02."),
        ]
    )
    res = run_agent_query("Benefits for Sales Executive?", llm=llm, log_path=tmp_path / "g.jsonl")
    assert res["iteration_count"] == 2
    assert res["tools_called"] == ["query_role_support_tool"]


def test_clarifying_question_zero_tools(tmp_path):
    llm = FakeLLM(
        [AIMessage(content="Please share JobRole, OverTime, MonthlyIncome, and tenure details.")]
    )
    res = run_agent_query("Will this Sales employee leave?", llm=llm, log_path=tmp_path / "c.jsonl")
    assert res["iteration_count"] == 1
    assert res["tools_called"] == []


def test_full_three_tool_chain_and_what_if(mock_neo4j, tmp_path):
    profile = {
        "OverTime": "Yes",
        "JobRole": "Sales Executive",
        "Department": "Sales",
        "JobSatisfaction": 1,
        "WorkLifeBalance": 1,
        "MonthlyIncome": 3100,
        "YearsAtCompany": 2,
        "YearsSinceLastPromotion": 2,
    }
    llm = FakeLLM(
        [
            AIMessage(
                content="",
                tool_calls=[{"id": "1", "name": "predict_attrition_tool", "args": profile}],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "2",
                        "name": "query_role_support_tool",
                        "args": {"job_role": "Sales Executive", "department": "Sales"},
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "3",
                        "name": "search_hr_policies_tool",
                        "args": {"query": "overtime burnout", "top_k": 2},
                    }
                ],
            ),
            AIMessage(content="High risk; recommend BEN-01, TRN-02, POL-02."),
        ]
    )
    res = run_agent_query("Assess risk and retention plan.", llm=llm, log_path=tmp_path / "m.jsonl")
    assert res["iteration_count"] == 4
    assert res["tools_called"] == [
        "predict_attrition_tool",
        "query_role_support_tool",
        "search_hr_policies_tool",
    ]

    what_if_llm = FakeLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "a", "name": "predict_attrition_tool", "args": profile},
                    {
                        "id": "b",
                        "name": "predict_attrition_tool",
                        "args": {**profile, "OverTime": "No", "JobSatisfaction": 3},
                    },
                ],
            ),
            AIMessage(content="Risk drops without overtime."),
        ]
    )
    wif = run_agent_query(
        "What if OverTime=No and JobSatisfaction=3?",
        llm=what_if_llm,
        log_path=tmp_path / "w.jsonl",
    )
    tool_msgs = [json.loads(m.content) for m in wif["messages"] if isinstance(m, ToolMessage)]
    assert tool_msgs[1]["attrition_probability"] < tool_msgs[0]["attrition_probability"]


def test_safe_tool_node_errors(monkeypatch, tmp_path):
    broken = MagicMock()
    broken.invoke.side_effect = RuntimeError("boom")
    monkeypatch.setitem(graph_module.TOOL_MAP, "search_hr_policies_tool", broken)

    err_llm = FakeLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "1", "name": "predict_attrition_tool", "args": {"Department": "Sales"}},
                    {"id": "2", "name": "missing_tool", "args": {}},
                    {
                        "id": "3",
                        "name": "search_hr_policies_tool",
                        "args": {"query": "overtime"},
                    },
                ],
            ),
            AIMessage(content="Handled errors."),
        ]
    )
    log_file = tmp_path / "e.jsonl"
    err_res = run_agent_query("Test errors", llm=err_llm, log_path=log_file)
    payloads = [json.loads(m.content) for m in err_res["messages"] if isinstance(m, ToolMessage)]
    assert [p["error_type"] for p in payloads] == [
        "validation_error",
        "unknown_tool",
        "tool_execution_error",
    ]

    tool_steps = [r for r in read_jsonl_logs(log_file) if r.get("node") == "safe_tool_node"]
    assert [s["tool_output"]["error_type"] for s in tool_steps] == [
        "validation_error",
        "unknown_tool",
        "tool_execution_error",
    ]


def test_five_iteration_cap_synthesizes_final_answer(tmp_path):
    # Case 1: LLM respects the iteration-5 final-synthesis prompt (no tool_calls on iter 5)
    synth_llm = FakeLLM(
        [
            *[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": f"s{i}",
                            "name": "search_hr_policies_tool",
                            "args": {"query": "overtime policy", "top_k": 1},
                        }
                    ],
                )
                for i in range(4)
            ],
            AIMessage(content="Found POL-02 overtime caps; compensation band check still unresolved."),
        ]
    )
    synth_res = run_agent_query(
        "Synthesize at cap",
        llm=synth_llm,
        log_path=tmp_path / "synth.jsonl",
    )
    assert synth_res["iteration_count"] == 5
    assert len(synth_res["tools_called"]) == 4
    assert "Found POL-02" in synth_res["answer"]
    assert synth_res["log"][-1]["action"] == "limit_reached"

    # Case 2: Stubborn LLM still emits tool_calls on iteration 5 -> grounded fallback
    loop_llm = FakeLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": f"x{i}",
                        "name": "predict_attrition_tool",
                        "args": {"Department": "Sales"},
                    }
                ],
            )
            for i in range(6)
        ]
    )
    cap_res = run_agent_query("Loop forever", llm=loop_llm, log_path=tmp_path / "cap.jsonl")
    assert cap_res["iteration_count"] == 5
    assert len(cap_res["tools_called"]) == 4
    assert "safety limit" in cap_res["answer"].lower()
    assert "Completed tools so far:" in cap_res["answer"]
    assert "Still unresolved:" in cap_res["answer"]


def test_multi_turn_history_trims_dangling_tool_calls():
    history = [
        HumanMessage(content="Turn 1"),
        AIMessage(
            content="Let me check.",
            tool_calls=[{"id": "tc_1", "name": "search_hr_policies_tool", "args": {"query": "x"}}],
        ),
        ToolMessage(content='{"status":"ok"}', tool_call_id="tc_1", name="search_hr_policies_tool"),
        AIMessage(content="Turn 1 answer."),
        HumanMessage(content="Turn 2"),
        AIMessage(
            content="",
            tool_calls=[{"id": "tc_2", "name": "predict_attrition_tool", "args": {}}],
        ),
        ToolMessage(content='{"status":"error"}', tool_call_id="tc_2", name="predict_attrition_tool"),
    ]

    trimmed = _trim_prior_turn_tool_history(history)
    assert isinstance(trimmed[0], HumanMessage) and trimmed[0].content == "Turn 1"
    assert isinstance(trimmed[1], AIMessage) and trimmed[1].content == "Let me check."
    assert not getattr(trimmed[1], "tool_calls", None)
    assert isinstance(trimmed[2], AIMessage) and trimmed[2].content == "Turn 1 answer."
    # Current turn (from Turn 2 onward) retains tool calls & tool messages
    assert isinstance(trimmed[3], HumanMessage) and trimmed[3].content == "Turn 2"
    assert isinstance(trimmed[4], AIMessage) and len(trimmed[4].tool_calls) == 1
    assert isinstance(trimmed[5], ToolMessage) and trimmed[5].tool_call_id == "tc_2"

    # Prior-turn cap preserves the most recent turns within max_prior_messages
    capped = _trim_prior_turn_tool_history(
        [
            HumanMessage(content="Old 1"),
            AIMessage(content="Old 1 ans"),
            HumanMessage(content="Old 2"),
            AIMessage(content="Old 2 ans"),
            HumanMessage(content="Recent"),
            AIMessage(content="Recent ans"),
            HumanMessage(content="Current"),
        ],
        max_prior_messages=2,
    )
    assert [m.content for m in capped] == ["Recent", "Recent ans", "Current"]


def test_final_synthesis_prompt_strips_tool_messages():
    prompt = [
        SystemMessage(content="System prompt"),
        HumanMessage(content="Compare roles"),
        AIMessage(
            content="Checking...",
            tool_calls=[{"id": "tc_1", "name": "query_role_support_tool", "args": {"job_role": "Manager"}}],
        ),
        ToolMessage(
            content='{"status":"ok","job_role":"Manager","work_mode":"Full Hybrid","benefits":[{"id":"BEN-01","name":"Full Hybrid"}],"trainings":[{"id":"TRN-01","name":"Leadership Track"}]}',
            tool_call_id="tc_1",
            name="query_role_support_tool",
        ),
    ]

    final_prompt = _build_final_synthesis_prompt(prompt, max_iterations=5)
    assert len(final_prompt) == 2
    assert isinstance(final_prompt[0], SystemMessage)
    assert isinstance(final_prompt[1], HumanMessage)
    assert not any(isinstance(m, ToolMessage) for m in final_prompt)
    assert not any(isinstance(m, AIMessage) and getattr(m, "tool_calls", None) for m in final_prompt)
    assert "Compare roles" in final_prompt[-1].content
    assert "query_role_support_tool" in final_prompt[-1].content
    assert "BEN-01 (Full Hybrid)" in final_prompt[-1].content
    assert "TRN-01 (Leadership Track)" in final_prompt[-1].content
    assert "Do NOT call any tools" in final_prompt[-1].content


def test_iteration_five_provider_error_falls_back_gracefully(mock_neo4j, tmp_path):
    class ErrorOnIterFiveLLM:
        def __init__(self):
            self.calls = 0

        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            self.calls += 1
            if self.calls == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "e1",
                            "name": "query_role_support_tool",
                            "args": {"job_role": "Sales Executive", "department": "Sales"},
                        }
                    ],
                )
            if self.calls >= 5:
                raise RuntimeError("Error code: 400 - Tool choice is none, but model called a tool")
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": f"e{self.calls}",
                        "name": "search_hr_policies_tool",
                        "args": {"query": "overtime policy", "top_k": 1},
                    }
                ],
            )

    res = run_agent_query(
        "Keep running until provider rejects iter 5",
        llm=ErrorOnIterFiveLLM(),
        log_path=tmp_path / "iter5_err.jsonl",
    )
    assert res["iteration_count"] == 5
    assert len(res["tools_called"]) == 4
    assert res["log"][-1]["action"] == "limit_reached"
    assert "Tool choice is none" in res["log"][-1]["fallback_reason"]
    assert "Findings gathered so far:" in res["answer"]
    assert "Sales Executive" in res["answer"]
    assert "BEN-01 (Full Hybrid)" in res["answer"]
    assert "POL-02" in res["answer"]
    assert "Completed tools so far:" in res["answer"]
    assert "Still unresolved:" in res["answer"]


def test_multi_provider_llm_config(monkeypatch):
    env_vars = (
        "LLM_API_KEY",
        "LLM_PROVIDER",
        "LLM_MODEL",
        "LLM_BASE_URL",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GROQ_API_KEY",
        "HF_TOKEN",
        "HUGGINGFACEHUB_API_TOKEN",
    )
    for var in env_vars:
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv("LLM_API_KEY", "your_api_key_here")
    with pytest.raises(RuntimeError, match="Missing valid LLM API key"):
        get_llm_config(load_env=False)

    # OpenAI via sk- prefix
    monkeypatch.setenv("LLM_API_KEY", "sk-test-openai")
    cfg = get_llm_config(load_env=False)
    assert cfg.provider == "openai" and cfg.model == "gpt-4o-mini" and cfg.base_url is None

    # Gemini via AIza prefix
    monkeypatch.setenv("LLM_API_KEY", "AIza-test-gemini")
    cfg = get_llm_config(load_env=False)
    assert cfg.provider == "gemini" and cfg.model == "gemini-2.5-flash"

    # Groq via gsk_ prefix
    monkeypatch.setenv("LLM_API_KEY", "gsk_test_groq")
    cfg = get_llm_config(load_env=False)
    assert cfg.provider == "groq" and cfg.base_url == GROQ_BASE_URL

    # HuggingFace via HF_TOKEN
    monkeypatch.delenv("LLM_API_KEY")
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    cfg = get_llm_config(load_env=False)
    assert cfg.provider == "huggingface" and cfg.base_url == HF_BASE_URL

    # Ollama without API key
    monkeypatch.delenv("HF_TOKEN")
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    cfg = get_llm_config(load_env=False)
    assert cfg.provider == "ollama" and cfg.base_url == OLLAMA_BASE_URL and cfg.api_key == "ollama"


def test_cli_single_query(monkeypatch, capsys):
    fake_llm = FakeLLM([AIMessage(content="Per POL-02, overtime is capped at 10 hours/week.")])
    monkeypatch.setattr(
        cli,
        "get_llm_config",
        lambda: get_llm_config_stub(),
    )
    monkeypatch.setattr(
        cli,
        "build_agent_graph",
        lambda: graph_module.build_agent_graph(llm=fake_llm),
    )

    rc = cli.main(["-q", "Overtime limits?", "--no-log"])
    captured = capsys.readouterr()

    assert rc == 0
    assert "POL-02" in captured.out


def test_cli_single_query_with_trace(monkeypatch, capsys):
    fake_llm = FakeLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "t1",
                        "name": "search_hr_policies_tool",
                        "args": {"query": "overtime policy", "top_k": 1},
                    }
                ],
            ),
            AIMessage(content="Per POL-02, overtime is capped at 10 hours/week."),
        ]
    )
    monkeypatch.setattr(cli, "get_llm_config", lambda: get_llm_config_stub())
    monkeypatch.setattr(cli, "build_agent_graph", lambda: graph_module.build_agent_graph(llm=fake_llm))

    rc = cli.main(["-q", "Overtime limits?", "--no-log", "--trace"])
    captured = capsys.readouterr()

    assert rc == 0
    assert "search_hr_policies_tool" in captured.out
    assert "POL-02" in captured.out


def test_run_agent_query_on_step_streams_events(tmp_path):
    events: list[dict] = []
    llm = FakeLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "s1",
                        "name": "search_hr_policies_tool",
                        "args": {"query": "overtime limits", "top_k": 1},
                    }
                ],
            ),
            AIMessage(content="Per POL-02, overtime is capped."),
        ]
    )

    res = run_agent_query(
        "Overtime policy?",
        llm=llm,
        log_path=tmp_path / "stream.jsonl",
        on_step=events.append,
    )

    assert res["iteration_count"] == 2
    assert [(e["node"], e["action"]) for e in events] == [
        ("llm_node", "call_tools"),
        ("safe_tool_node", "tool_execution"),
        ("llm_node", "final_answer"),
    ]


def test_streamlit_app_helpers_import_cleanly():
    assert len(app.DEMO_PROMPTS) == 6
    assert all(label and prompt for label, prompt in app.DEMO_PROMPTS)
    artifacts = app.check_local_artifacts()
    assert set(artifacts.keys()) == {"ml_model", "chroma_db"}
    assert all(isinstance(v, bool) for v in artifacts.values())


def get_llm_config_stub():
    from src.config import LLMConfig

    return LLMConfig(provider="openai", model="gpt-4o-mini", api_key="sk-test")


def test_live_neo4j_three_tool_synergy(live_neo4j_ready, tmp_path):
    profile = {
        "OverTime": "Yes",
        "JobRole": "Sales Executive",
        "Department": "Sales",
        "JobSatisfaction": 1,
        "WorkLifeBalance": 1,
        "MonthlyIncome": 3100,
        "YearsAtCompany": 2,
        "YearsSinceLastPromotion": 2,
    }
    llm = FakeLLM(
        [
            AIMessage(
                content="",
                tool_calls=[{"id": "1", "name": "predict_attrition_tool", "args": profile}],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "2",
                        "name": "query_role_support_tool",
                        "args": {"job_role": "Sales Executive", "department": "Sales"},
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "3",
                        "name": "search_hr_policies_tool",
                        "args": {"query": "overtime burnout limits", "top_k": 2},
                    }
                ],
            ),
            AIMessage(content="Grounded summary: BEN-01, TRN-02, POL-02."),
        ]
    )

    log_file = tmp_path / "live_synergy.jsonl"
    res = run_agent_query("Assess Sales Executive retention plan.", llm=llm, log_path=log_file)
    assert res["iteration_count"] == 4
    assert res["tools_called"] == [
        "predict_attrition_tool",
        "query_role_support_tool",
        "search_hr_policies_tool",
    ]
    tool_msgs = [json.loads(m.content) for m in res["messages"] if isinstance(m, ToolMessage)]
    assert tool_msgs[0]["status"] == "ok"
    assert "BEN-01" in {b["id"] for b in tool_msgs[1]["benefits"]}
    assert tool_msgs[2]["results"][0]["policy_id"] == "POL-02"
