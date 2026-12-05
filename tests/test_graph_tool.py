from pathlib import Path
from unittest.mock import MagicMock

import pytest
from neo4j.exceptions import ServiceUnavailable

from src.graph.seed_neo4j import get_neo4j_config, parse_cypher_statements
from src.tools import graph_tool
from src.tools.graph_tool import query_role_support_raw, query_role_support_tool


@pytest.fixture(autouse=True)
def reset_driver_cache():
    graph_tool.close_driver()
    yield
    graph_tool.close_driver()


@pytest.fixture
def live_neo4j_ready():
    """Ensure local Neo4j is reachable for live integration tests."""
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


# ---------------------------------------------------------------------------
# Offline unit tests (always run)
# ---------------------------------------------------------------------------


def test_parse_cypher_statements_reads_seed_file():
    seed_text = Path("neo4j/seed.cypher").read_text(encoding="utf-8")
    statements = parse_cypher_statements(seed_text)

    assert len(statements) >= 8
    joined = "\n".join(statements)
    assert "CREATE CONSTRAINT" in joined
    assert "MERGE" in joined
    for dept in ("Sales", "Research & Development", "Human Resources"):
        assert dept in joined
    for role in (
        "Sales Executive",
        "Sales Representative",
        "Research Scientist",
        "Laboratory Technician",
        "Healthcare Representative",
        "Manufacturing Director",
        "Research Director",
        "Human Resources",
        "Manager",
    ):
        assert role in joined
    for idx in range(1, 7):
        assert f"POL-0{idx}" in joined


@pytest.mark.parametrize(
    ("job_role", "department"),
    [
        (None, None),
        ("", ""),
        ("   ", None),
        ("Software Engineer", "Sales"),
        ("Sales Executive", "Marketing"),
    ],
)
def test_invalid_inputs_return_validation_error(job_role, department):
    out = query_role_support_raw(job_role=job_role, department=department)
    assert out["status"] == "error"
    assert out["tool"] == "query_role_support_tool"
    assert out["error_type"] == "validation_error"
    assert out["details"]


def test_missing_credentials_returns_graph_db_unavailable(monkeypatch):
    monkeypatch.setattr(graph_tool, "_DRIVER", None)
    monkeypatch.setattr(graph_tool, "load_dotenv", lambda *args, **kwargs: False)
    for var in ("NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD", "NEO4J_DATABASE"):
        monkeypatch.delenv(var, raising=False)

    out = query_role_support_raw(job_role="Sales Executive", department="Sales")
    assert out["status"] == "error"
    assert out["tool"] == "query_role_support_tool"
    assert out["error_type"] == "graph_db_unavailable"


def test_service_unavailable_returns_clean_error(monkeypatch):
    def fake_get_driver():
        raise ServiceUnavailable("Connection refused")

    monkeypatch.setattr(graph_tool, "_get_driver", fake_get_driver)

    out = query_role_support_raw(job_role="Research Scientist")
    assert out["status"] == "error"
    assert out["tool"] == "query_role_support_tool"
    assert out["error_type"] == "graph_db_unavailable"


def test_mocked_role_query_deduplicates_and_respects_include_policies(monkeypatch):
    mock_record = {
        "job_role": "Sales Executive",
        "work_mode": "Full Hybrid",
        "level_band": "Mid-Senior",
        "departments": ["Sales", "Sales", None],
        "benefits": [
            {"id": "BEN-05", "name": "Overtime Recovery", "category": "Burnout", "description": "...", "policy_id": "POL-02"},
            {"id": "BEN-01", "name": "Full Hybrid", "category": "Flexible Work", "description": "...", "policy_id": "POL-01"},
            {"id": "BEN-01", "name": "Full Hybrid", "category": "Flexible Work", "description": "...", "policy_id": "POL-01"},
            None,
        ],
        "trainings": [
            {"id": "TRN-02", "name": "Sales Mastery", "format": "Workshop", "duration": "8 weeks", "description": "...", "policy_id": "POL-04"},
            {"id": "TRN-01", "name": "Leadership Track", "format": "Cohort", "duration": "12 weeks", "description": "...", "policy_id": "POL-04"},
            {"id": None},
        ],
        "related_policies": [
            {"policy_id": "POL-02", "title": "Overtime Policy", "category": "HR Policy", "source_file": "pol02_overtime_burnout.md"},
            {"policy_id": "POL-01", "title": "Flexible Work", "category": "HR Policy", "source_file": "pol01_flexible_work.md"},
        ],
    }

    mock_session = MagicMock()
    mock_session.run.return_value.single.return_value = mock_record
    mock_driver = MagicMock()
    mock_driver.session.return_value.__enter__.return_value = mock_session

    monkeypatch.setattr(graph_tool, "_get_driver", lambda: mock_driver)

    out = query_role_support_raw(
        job_role="Sales Executive",
        department="Sales",
        include_policies=True,
    )
    assert out["status"] == "ok"
    assert out["query_type"] == "job_role"
    assert out["departments"] == ["Sales"]
    assert [b["id"] for b in out["benefits"]] == ["BEN-01", "BEN-05"]
    assert [t["id"] for t in out["trainings"]] == ["TRN-01", "TRN-02"]
    assert [p["policy_id"] for p in out["related_policies"]] == ["POL-01", "POL-02"]

    out_no_policies = query_role_support_raw(
        job_role="Sales Executive",
        department="Sales",
        include_policies=False,
    )
    assert out_no_policies["status"] == "ok"
    assert out_no_policies["related_policies"] == []


# ---------------------------------------------------------------------------
# Live Neo4j integration tests
# ---------------------------------------------------------------------------


def test_live_role_and_department_query(live_neo4j_ready):
    out = query_role_support_raw(job_role="Sales Executive", department="Sales")

    assert out["status"] == "ok"
    assert out["tool"] == "query_role_support_tool"
    assert out["query_type"] == "job_role"
    assert out["job_role"] == "Sales Executive"
    assert out["departments"] == ["Sales"]
    assert "BEN-01" in {b["id"] for b in out["benefits"]}
    assert "TRN-02" in {t["id"] for t in out["trainings"]}
    assert "POL-02" in {p["policy_id"] for p in out["related_policies"]}


def test_live_role_only_query_research_scientist(live_neo4j_ready):
    out = query_role_support_raw(job_role="Research Scientist")

    assert out["status"] == "ok"
    assert out["departments"] == ["Research & Development"]
    assert "BEN-02" in {b["id"] for b in out["benefits"]}
    assert "TRN-03" in {t["id"] for t in out["trainings"]}


def test_live_cross_department_manager_role(live_neo4j_ready):
    all_depts = query_role_support_raw(job_role="Manager")
    assert all_depts["status"] == "ok"
    assert all_depts["departments"] == ["Human Resources", "Research & Development", "Sales"]

    sales_only = query_role_support_raw(job_role="Manager", department="Sales")
    assert sales_only["status"] == "ok"
    assert sales_only["departments"] == ["Sales"]


def test_live_department_only_query(live_neo4j_ready):
    out = query_role_support_raw(department="Research & Development")

    assert out["status"] == "ok"
    assert out["query_type"] == "department"
    assert out["department"] == "Research & Development"
    assert set(out["roles"]) == {
        "Healthcare Representative",
        "Laboratory Technician",
        "Manager",
        "Manufacturing Director",
        "Research Director",
        "Research Scientist",
    }
    assert len(out["related_policies"]) == 6


def test_live_mismatched_role_and_department_returns_not_found(live_neo4j_ready):
    out = query_role_support_raw(
        job_role="Sales Executive",
        department="Research & Development",
    )
    assert out["status"] == "error"
    assert out["error_type"] == "not_found"


def test_live_langchain_tool_invoke(live_neo4j_ready):
    assert query_role_support_tool.name == "query_role_support_tool"
    out = query_role_support_tool.invoke(
        {
            "job_role": "Laboratory Technician",
            "department": "Research & Development",
        }
    )

    assert out["status"] == "ok"
    assert "BEN-03" in {b["id"] for b in out["benefits"]}
    assert "TRN-04" in {t["id"] for t in out["trainings"]}
