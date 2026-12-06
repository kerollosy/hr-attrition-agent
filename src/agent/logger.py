import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import DEFAULT_LOG_FILE


class IterationLogger:
    """Append structured per-iteration agent events to a JSONL log file."""

    def __init__(self, log_file: Path | str = DEFAULT_LOG_FILE) -> None:
        self.log_file = Path(log_file)

    def log_event(self, entry: dict[str, Any]) -> dict[str, Any]:
        """Persist a single event dictionary as one JSON line and return it."""
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **entry,
        }
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        with self.log_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
        return payload


def build_log_entry(
    *,
    session_id: str,
    iteration: int,
    node: str,
    event: str,
    tool_name: str | None = None,
    tool_args: dict[str, Any] | None = None,
    tool_status: str | None = None,
    error_type: str | None = None,
    summary: str | None = None,
) -> dict[str, Any]:
    """Create a normalized log record for state['log'] and JSONL output."""
    return {
        "session_id": session_id,
        "iteration": iteration,
        "node": node,
        "event": event,
        "tool_name": tool_name,
        "tool_args": tool_args,
        "tool_status": tool_status,
        "error_type": error_type,
        "summary": summary,
    }
