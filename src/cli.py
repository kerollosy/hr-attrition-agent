import argparse
import json
import sys
from pathlib import Path
from typing import Any

from rich import box
from rich.console import Console
from rich.json import JSON as RichJSON
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.agent.graph import build_agent_graph, run_agent_query  # noqa: E402
from src.config import DEFAULT_AGENT_LOG_PATH, MAX_AGENT_ITERATIONS, get_llm_config  # noqa: E402

DISCLAIMER = "Educational HR decision-support only. Do not use for real employment decisions."


def _format_args_preview(args: Any) -> str:
    """Return a compact single-line summary of tool arguments."""
    if not isinstance(args, dict) or not args:
        return ""
    parts: list[str] = []
    for key, value in args.items():
        if value is None:
            continue
        rendered = json.dumps(value, ensure_ascii=False) if isinstance(value, str) else str(value)
        if len(rendered) > 36:
            rendered = rendered[:33] + "..."
        parts.append(f"{key}={rendered}")
    summary = ", ".join(parts)
    return summary[:100] + ("..." if len(summary) > 100 else "")


def _render_banner(console: Console, cfg: Any, log_path: str | None) -> None:
    log_label = log_path if log_path else "disabled"
    body = Text.from_markup(
        "[bold white]Employee Attrition HR Assistant[/bold white]\n"
        "[dim]LangGraph · ML (Scikit-Learn) · Neo4j · ChromaDB[/dim]\n\n"
        f"[cyan]Model:[/cyan] {cfg.provider} ({cfg.model})   "
        f"[cyan]Max Iterations:[/cyan] {MAX_AGENT_ITERATIONS}   "
        f"[cyan]Log:[/cyan] {log_label}\n"
        "[cyan]Commands:[/cyan] [bold]/help[/bold]  [bold]/trace[/bold]  [bold]/clear[/bold]  [bold]/exit[/bold]\n"
        f"[dim]{DISCLAIMER}[/dim]"
    )
    console.print(
        Panel(
            body,
            border_style="cyan",
            box=box.ROUNDED,
            padding=(0, 2),
        )
    )


def _render_step_line(console: Console, entry: dict[str, Any]) -> None:
    node = entry.get("node")
    iteration = entry.get("iteration", "?")

    if node == "safe_tool_node":
        tool_name = entry.get("tool_name", "unknown_tool")
        status = entry.get("tool_status", "unknown")
        duration = entry.get("duration_ms", 0)
        args_preview = _format_args_preview(entry.get("tool_args"))
        args_suffix = f" [dim]({args_preview})[/dim]" if args_preview else ""
        if status == "ok":
            badge = "[green]✓ ok[/green]"
        else:
            err = entry.get("error_type") or status
            badge = f"[red]✗ {err}[/red]"
        console.print(
            f"  [dim]↳ iter {iteration}[/dim]  [bold magenta]{tool_name}[/bold magenta]  "
            f"{badge}  [dim]{duration}ms[/dim]{args_suffix}"
        )
    elif node == "llm_node" and entry.get("action") == "limit_reached":
        console.print(
            f"  [yellow]! iter {iteration}/{MAX_AGENT_ITERATIONS} safety cap reached — synthesizing findings[/yellow]"
        )


def _render_trace_panels(console: Console, steps: list[dict[str, Any]]) -> None:
    tool_steps = [s for s in steps if s.get("node") == "safe_tool_node"]
    if not tool_steps:
        console.print("[dim]No tools were called in the last turn.[/dim]")
        return

    for idx, step in enumerate(tool_steps, start=1):
        tool_name = step.get("tool_name", "tool")
        status = step.get("tool_status", "unknown")
        duration = step.get("duration_ms", 0)
        border = "green" if status == "ok" else "red"
        title = f"Trace #{idx} · iter {step.get('iteration')} · {tool_name} ({status}, {duration}ms)"
        console.print(
            Panel(
                RichJSON.from_data({"args": step.get("tool_args"), "output": step.get("tool_output")}),
                title=title,
                title_align="left",
                border_style=border,
                box=box.ROUNDED,
            )
        )


def _render_response(console: Console, res: dict[str, Any], show_trace: bool = False) -> None:
    tools = res.get("tools_called") or []
    tools_label = ", ".join(tools) if tools else "none"
    subtitle = f"iterations {res['iteration_count']}/{MAX_AGENT_ITERATIONS} · tools: {tools_label}"
    answer = res.get("answer") or "_(empty response)_"

    console.print(
        Panel(
            Markdown(answer),
            title="[bold green]Assistant[/bold green]",
            title_align="left",
            subtitle=f"[dim]{subtitle}[/dim]",
            subtitle_align="right",
            border_style="green",
            box=box.ROUNDED,
            padding=(1, 2),
        )
    )
    if show_trace:
        _render_trace_panels(console, res.get("log", []))


def _render_help(console: Console) -> None:
    cmd_table = Table(title="CLI Commands", box=box.ROUNDED, border_style="cyan", show_header=True)
    cmd_table.add_column("Command", style="bold cyan", no_wrap=True)
    cmd_table.add_column("Description")
    cmd_table.add_row("/help", "Show commands and example HR queries")
    cmd_table.add_row("/trace", "Inspect raw JSON tool arguments & outputs from the last turn")
    cmd_table.add_row("/clear, /reset", "Clear multi-turn conversation history")
    cmd_table.add_row("/exit, /quit", "Exit the assistant")
    console.print(cmd_table)

    console.print(
        Panel(
            "1. [bold]Policy lookup (ChromaDB):[/bold] What is our policy on overtime limits and burnout prevention?\n"
            "2. [bold]Role support (Neo4j):[/bold] Which benefits and trainings is a Research Scientist eligible for?\n"
            "3. [bold]Full assessment (ML+Neo4j+ChromaDB):[/bold] Assess attrition risk for a Sales Executive in Sales "
            "earning $3,100/month, 2 years at company, 2 years since last promotion, OverTime=Yes, JobSatisfaction=1, "
            "WorkLifeBalance=1. Recommend support programs and cite policies.",
            title="Example Prompts",
            border_style="dim",
            box=box.ROUNDED,
        )
    )


def _execute_turn(
    console: Console,
    query: str,
    *,
    graph: Any,
    history: list[Any],
    log_path: str | None,
    show_trace: bool = False,
) -> dict[str, Any]:
    with console.status("[cyan]Thinking...[/cyan]", spinner="dots") as status:
        def on_step(entry: dict[str, Any]) -> None:
            if entry.get("node") == "llm_node" and entry.get("action") == "call_tools":
                requested = ", ".join(entry.get("requested_tools") or [])
                status.update(f"[cyan]Running {requested}...[/cyan]")
            elif entry.get("node") in {"safe_tool_node", "llm_node"}:
                _render_step_line(console, entry)
                if entry.get("node") == "safe_tool_node":
                    status.update("[cyan]Synthesizing response...[/cyan]")

        res = run_agent_query(
            query,
            compiled_graph=graph,
            history=history,
            log_path=log_path,
            on_step=on_step,
        )

    _render_response(console, res, show_trace=show_trace)
    return res


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HR Attrition Assistant CLI (LangGraph)")
    parser.add_argument("-q", "--query", help="Run a single query and exit.")
    parser.add_argument(
        "--log-file",
        default=str(DEFAULT_AGENT_LOG_PATH),
        help=f"Path to JSONL iteration log file (default: {DEFAULT_AGENT_LOG_PATH}).",
    )
    parser.add_argument("--no-log", action="store_true", help="Disable JSONL logging.")
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Show detailed JSON tool args and outputs after each response.",
    )
    args = parser.parse_args(argv)

    console = Console()
    log_path = None if args.no_log else args.log_file

    try:
        cfg = get_llm_config()
        graph = build_agent_graph()
    except Exception as exc:
        console.print(
            Panel(str(exc), title="[bold red]Config Error[/bold red]", border_style="red", box=box.ROUNDED)
        )
        return 1

    if args.query:
        try:
            _execute_turn(
                console,
                args.query,
                graph=graph,
                history=[],
                log_path=log_path,
                show_trace=args.trace,
            )
            return 0
        except Exception as exc:
            console.print(
                Panel(str(exc), title="[bold red]Agent Error[/bold red]", border_style="red", box=box.ROUNDED)
            )
            return 1

    _render_banner(console, cfg, log_path)
    history: list[Any] = []
    last_steps: list[dict[str, Any]] = []

    while True:
        try:
            text = console.input("\n[bold cyan]HR ›[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye.[/dim]")
            return 0

        if not text:
            continue

        cmd = text.lower()
        if cmd in {"/exit", "/quit", "exit", "quit"}:
            console.print("[dim]Goodbye.[/dim]")
            return 0
        if cmd in {"/clear", "/reset", "clear", "reset"}:
            history = []
            last_steps = []
            console.print("[dim]Conversation history cleared.[/dim]")
            continue
        if cmd == "/help":
            _render_help(console)
            continue
        if cmd == "/trace":
            _render_trace_panels(console, last_steps)
            continue

        try:
            res = _execute_turn(
                console,
                text,
                graph=graph,
                history=history,
                log_path=log_path,
                show_trace=args.trace,
            )
            history = res["messages"]
            last_steps = res.get("log", [])
        except Exception as exc:
            console.print(
                Panel(
                    f"{exc}\n\n[dim]Tip: Check your API key/rate limit or run /clear to reset history.[/dim]",
                    title="[bold red]Agent Error[/bold red]",
                    border_style="red",
                    box=box.ROUNDED,
                )
            )


if __name__ == "__main__":
    raise SystemExit(main())
