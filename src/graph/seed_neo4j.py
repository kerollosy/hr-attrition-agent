import os
from pathlib import Path

from dotenv import load_dotenv

from neo4j import GraphDatabase

SEED_FILE = Path("neo4j/seed.cypher")


def parse_cypher_statements(cypher_text: str) -> list[str]:
    """Strip // comment lines and split a Cypher script into executable statements."""
    cleaned_lines = [
        line
        for line in cypher_text.splitlines()
        if not line.lstrip().startswith("//")
    ]
    cleaned_text = "\n".join(cleaned_lines)
    return [stmt.strip() for stmt in cleaned_text.split(";") if stmt.strip()]


def get_neo4j_config() -> tuple[str, str, str, str]:
    """Load Neo4j connection settings from environment variables / .env."""
    load_dotenv()
    uri = os.getenv("NEO4J_URI", "").strip()
    user = os.getenv("NEO4J_USER", "").strip()
    password = os.getenv("NEO4J_PASSWORD", "").strip()
    database = os.getenv("NEO4J_DATABASE", "neo4j").strip() or "neo4j"

    missing = [
        name
        for name, val in (
            ("NEO4J_URI", uri),
            ("NEO4J_USER", user),
            ("NEO4J_PASSWORD", password),
        )
        if not val
    ]
    if missing:
        raise ValueError(
            f"Missing required Neo4j environment variables: {', '.join(missing)}"
        )

    return uri, user, password, database


def seed_database(seed_file: Path = SEED_FILE) -> dict:
    """Execute the idempotent Cypher seed script and return graph summary counts."""
    seed_path = Path(seed_file)
    if not seed_path.exists():
        raise FileNotFoundError(f"Cypher seed file not found: {seed_path}")

    statements = parse_cypher_statements(seed_path.read_text(encoding="utf-8"))
    if not statements:
        raise ValueError(f"No executable Cypher statements found in: {seed_path}")

    uri, user, password, database = get_neo4j_config()
    driver = GraphDatabase.driver(uri, auth=(user, password))
    try:
        driver.verify_connectivity()
        with driver.session(database=database) as session:
            for statement in statements:
                session.run(statement).consume()

            counts_record = session.run(
                """
                RETURN
                  count { (:Department) } AS departments,
                  count { (:JobRole) } AS job_roles,
                  count { (:Benefit) } AS benefits,
                  count { (:TrainingOpportunity) } AS trainings,
                  count { (:HRPolicy) } AS policies,
                  count { ()-[r]->() } AS relationships
                """
            ).single()
    finally:
        driver.close()

    return {
        "statements_executed": len(statements),
        "departments": counts_record["departments"],
        "job_roles": counts_record["job_roles"],
        "benefits": counts_record["benefits"],
        "trainings": counts_record["trainings"],
        "policies": counts_record["policies"],
        "relationships": counts_record["relationships"],
    }


if __name__ == "__main__":
    summary = seed_database()
    print(
        f"Seeded Neo4j ({summary['statements_executed']} statements): "
        f"{summary['departments']} departments, "
        f"{summary['job_roles']} job roles, "
        f"{summary['benefits']} benefits, "
        f"{summary['trainings']} trainings, "
        f"{summary['policies']} policies, "
        f"{summary['relationships']} relationships."
    )
