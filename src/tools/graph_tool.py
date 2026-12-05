import os
from typing import Literal

from dotenv import load_dotenv
from langchain_core.tools import tool
from neo4j.exceptions import AuthError, ServiceUnavailable, SessionExpired
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from neo4j import GraphDatabase

TOOL_NAME = "query_role_support_tool"

# Module-level cache so we reuse the Neo4j driver across calls
_DRIVER = None

_ROLE_QUERY = """
MATCH (r:JobRole {name: $job_role})
OPTIONAL MATCH (d:Department)-[:CONTAINS_ROLE]->(r)
WHERE $department IS NULL OR d.name = $department
WITH r, collect(DISTINCT d) AS matched_depts
WHERE $department IS NULL OR size(matched_depts) > 0
OPTIONAL MATCH (r)-[:ELIGIBLE_FOR_BENEFIT]->(b:Benefit)
OPTIONAL MATCH (b)-[:GOVERNED_BY]->(bp:HRPolicy)
OPTIONAL MATCH (r)-[:HAS_TRAINING]->(t:TrainingOpportunity)
OPTIONAL MATCH (t)-[:GOVERNED_BY]->(tp:HRPolicy)
OPTIONAL MATCH (dept:Department)-[:CONTAINS_ROLE]->(r)
WHERE $department IS NULL OR dept.name = $department
OPTIONAL MATCH (dept)-[:GOVERNED_BY]->(dp:HRPolicy)
WITH
  r,
  collect(DISTINCT dept.name) AS departments,
  collect(DISTINCT CASE WHEN b IS NOT NULL THEN {
    id: b.id,
    name: b.name,
    category: b.category,
    description: b.description,
    policy_id: bp.policy_id
  } END) AS benefits,
  collect(DISTINCT CASE WHEN t IS NOT NULL THEN {
    id: t.id,
    name: t.name,
    format: t.format,
    duration: t.duration,
    description: t.description,
    policy_id: tp.policy_id
  } END) AS trainings,
  collect(DISTINCT bp) + collect(DISTINCT tp) + collect(DISTINCT dp) AS raw_policies
RETURN
  r.name AS job_role,
  r.work_mode AS work_mode,
  r.level_band AS level_band,
  departments,
  benefits,
  trainings,
  [p IN raw_policies WHERE p IS NOT NULL | {
    policy_id: p.policy_id,
    title: p.title,
    category: p.category,
    source_file: p.source_file
  }] AS related_policies
"""

_DEPARTMENT_QUERY = """
MATCH (d:Department {name: $department})
OPTIONAL MATCH (d)-[:CONTAINS_ROLE]->(r:JobRole)
OPTIONAL MATCH (r)-[:ELIGIBLE_FOR_BENEFIT]->(b:Benefit)
OPTIONAL MATCH (b)-[:GOVERNED_BY]->(bp:HRPolicy)
OPTIONAL MATCH (r)-[:HAS_TRAINING]->(t:TrainingOpportunity)
OPTIONAL MATCH (t)-[:GOVERNED_BY]->(tp:HRPolicy)
OPTIONAL MATCH (d)-[:GOVERNED_BY]->(dp:HRPolicy)
WITH
  d,
  collect(DISTINCT r.name) AS roles,
  collect(DISTINCT CASE WHEN b IS NOT NULL THEN {
    id: b.id,
    name: b.name,
    category: b.category,
    description: b.description,
    policy_id: bp.policy_id
  } END) AS benefits,
  collect(DISTINCT CASE WHEN t IS NOT NULL THEN {
    id: t.id,
    name: t.name,
    format: t.format,
    duration: t.duration,
    description: t.description,
    policy_id: tp.policy_id
  } END) AS trainings,
  collect(DISTINCT dp) + collect(DISTINCT bp) + collect(DISTINCT tp) AS raw_policies
RETURN
  d.name AS department,
  d.description AS department_description,
  roles,
  benefits,
  trainings,
  [p IN raw_policies WHERE p IS NOT NULL | {
    policy_id: p.policy_id,
    title: p.title,
    category: p.category,
    source_file: p.source_file
  }] AS related_policies
"""


def _get_driver():
    """Return the cached Neo4j driver, loading credentials from environment/.env."""
    global _DRIVER
    if _DRIVER is None:
        load_dotenv()
        uri = os.getenv("NEO4J_URI", "").strip()
        user = os.getenv("NEO4J_USER", "").strip()
        password = os.getenv("NEO4J_PASSWORD", "").strip()
        if not uri or not user or not password:
            raise RuntimeError(
                "Missing NEO4J_URI, NEO4J_USER, or NEO4J_PASSWORD environment variables."
            )
        _DRIVER = GraphDatabase.driver(uri, auth=(user, password))
    return _DRIVER


def close_driver() -> None:
    """Close and clear the cached Neo4j driver."""
    global _DRIVER
    if _DRIVER is not None:
        _DRIVER.close()
        _DRIVER = None


class RoleSupportInput(BaseModel):
    job_role: Literal[
        "Sales Executive",
        "Research Scientist",
        "Laboratory Technician",
        "Manufacturing Director",
        "Healthcare Representative",
        "Manager",
        "Sales Representative",
        "Research Director",
        "Human Resources",
    ] | None = Field(
        default=None,
        description="Exact company job role title.",
    )
    department: Literal[
        "Sales",
        "Research & Development",
        "Human Resources",
    ] | None = Field(
        default=None,
        description="Employee department.",
    )
    include_policies: bool = Field(
        default=True,
        description="Whether to include governing HRPolicy nodes in the response.",
    )

    @field_validator("job_role", "department", mode="before")
    @classmethod
    def normalize_optional_text(cls, value):
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("Value must be a string.")
        cleaned = value.strip()
        return cleaned or None

    @model_validator(mode="after")
    def require_role_or_department(self):
        if self.job_role is None and self.department is None:
            raise ValueError("Provide at least one of job_role or department.")
        return self


def _dedupe_and_sort_dicts(items: list[dict] | None, key_field: str) -> list[dict]:
    """Drop null placeholders, deduplicate by key_field, and sort deterministically."""
    deduped: dict[str, dict] = {}
    for item in items or []:
        if not isinstance(item, dict):
            continue
        key = item.get(key_field)
        if not key:
            continue
        deduped[str(key)] = item
    return [deduped[k] for k in sorted(deduped)]


def query_role_support_raw(
    job_role: str | None = None,
    department: str | None = None,
    include_policies: bool = True,
) -> dict:
    """Plain Python function: easy to test with or without an LLM."""
    try:
        validated = RoleSupportInput(
            job_role=job_role,
            department=department,
            include_policies=include_policies,
        )
    except ValidationError as e:
        details = [
            f"{'.'.join(str(loc) for loc in err['loc']) or 'input'}: {err['msg']}"
            for err in e.errors()
        ]
        return {
            "status": "error",
            "tool": TOOL_NAME,
            "error_type": "validation_error",
            "message": "Invalid job role or department query parameters.",
            "hint": "Provide a valid job_role and/or department from the company catalog.",
            "details": details,
        }

    try:
        driver = _get_driver()
        database = os.getenv("NEO4J_DATABASE", "neo4j").strip() or "neo4j"
        with driver.session(database=database) as session:
            if validated.job_role is not None:
                record = session.run(
                    _ROLE_QUERY,
                    job_role=validated.job_role,
                    department=validated.department,
                ).single()
            else:
                record = session.run(
                    _DEPARTMENT_QUERY,
                    department=validated.department,
                ).single()
    except (RuntimeError, ServiceUnavailable, AuthError, SessionExpired, OSError) as e:
        return {
            "status": "error",
            "tool": TOOL_NAME,
            "error_type": "graph_db_unavailable",
            "message": "Neo4j knowledge graph is unavailable.",
            "hint": "Internal problem. Ensure Neo4j is running (docker compose up -d), .env is configured, and run 'uv run python src/graph/seed_neo4j.py'.",
            "details": str(e),
        }
    except Exception as e:
        return {
            "status": "error",
            "tool": TOOL_NAME,
            "error_type": "query_failed",
            "message": "Unexpected error querying Neo4j knowledge graph.",
            "hint": "Internal problem. Do not ask the user for input.",
            "details": str(e),
        }

    if record is None:
        return {
            "status": "error",
            "tool": TOOL_NAME,
            "error_type": "not_found",
            "message": "No matching job role or department relationship found in Neo4j.",
            "hint": "Verify that the job_role belongs to the specified department.",
            "details": {
                "job_role": validated.job_role,
                "department": validated.department,
            },
        }

    benefits = _dedupe_and_sort_dicts(record["benefits"], "id")
    trainings = _dedupe_and_sort_dicts(record["trainings"], "id")
    related_policies = (
        _dedupe_and_sort_dicts(record["related_policies"], "policy_id")
        if validated.include_policies
        else []
    )

    if validated.job_role is not None:
        departments = sorted({d for d in (record["departments"] or []) if d})
        return {
            "status": "ok",
            "tool": TOOL_NAME,
            "query_type": "job_role",
            "job_role": record["job_role"],
            "work_mode": record["work_mode"],
            "level_band": record["level_band"],
            "departments": departments,
            "benefits": benefits,
            "trainings": trainings,
            "related_policies": related_policies,
        }

    roles = sorted({r for r in (record["roles"] or []) if r})
    return {
        "status": "ok",
        "tool": TOOL_NAME,
        "query_type": "department",
        "department": record["department"],
        "department_description": record["department_description"],
        "roles": roles,
        "benefits": benefits,
        "trainings": trainings,
        "related_policies": related_policies,
    }


@tool(args_schema=RoleSupportInput.model_json_schema())
def query_role_support_tool(**kwargs) -> dict:
    """Query the Neo4j HR Knowledge Graph for eligible benefits, training opportunities,
    and governing HR policies for a company job_role and/or department.
    Use this tool when recommending role-specific retention support programs or checking
    which roles exist inside a department. Provide at least one of job_role or department.
    Returns structured JSON with status 'ok' or status 'error'."""
    return query_role_support_raw(
        job_role=kwargs.get("job_role"),
        department=kwargs.get("department"),
        include_policies=kwargs.get("include_policies", True),
    )
