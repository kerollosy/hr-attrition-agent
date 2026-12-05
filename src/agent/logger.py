import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from src.config import DEFAULT_AGENT_LOG_PATH


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def log_agent_run(
    *,
    user_query: str,
    iteration_count: int,
    steps: list[dict[str, Any]],
    final_answer: str,
    tools_called: list[str],
    log_path: Path | str = DEFAULT_AGENT_LOG_PATH,
) -> str:
    """Append per-iteration records and a run summary to a JSONL file."""
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    run_id = f"run-{uuid4().hex[:10]}"

    records = [
        {"record_type": "iteration_step", "run_id": run_id, **step}
        for step in steps
    ]
    records.append(
        {
            "record_type": "run_summary",
            "run_id": run_id,
            "timestamp": utc_now_iso(),
            "user_query": user_query,
            "total_iterations": iteration_count,
            "tools_called": tools_called,
            "final_answer_preview": final_answer[:300],
        }
    )

    with path.open("a", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    return run_id


def read_jsonl_logs(log_path: Path | str = DEFAULT_AGENT_LOG_PATH) -> list[dict[str, Any]]:
    """Read all JSON records from a JSONL file."""
    path = Path(log_path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
