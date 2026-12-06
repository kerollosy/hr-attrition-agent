import argparse
import sys
import uuid
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.agent.demo_llm import DemoHRChatModel
from src.agent.graph import build_agent_graph, run_agent_turn
from src.agent.logger import IterationLogger
from src.config import DEFAULT_LOG_FILE, get_llm_config, has_valid_llm_config


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive CLI for the Employee Attrition HR Assistant (LangGraph)."
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run using the offline deterministic demo router (still executes real ML, Neo4j, and ChromaDB tools).",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Run a single prompt non-interactively and exit.",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default=str(DEFAULT_LOG_FILE),
        help=f"Path to JSONL iteration log file (default: {DEFAULT_LOG_FILE}).",
    )
    return parser.parse_args(argv)


def _print_banner(mode_label: str, log_file: str) -> None:
    print("=" * 72)
    print("Employee Attrition HR Assistant (LangGraph + ML + Neo4j + ChromaDB)")
    print(f"Mode: {mode_label}")
    print(f"Logs: {log_file}")
    print("Commands: type 'exit' or 'quit' to stop, 'reset' to clear conversation.")
    print("=" * 72)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    use_demo = args.demo

    if not use_demo and not has_valid_llm_config():
        print(
            "No valid LLM_API_KEY found in .env or environment.\n"
            "To use a real LLM, set LLM_API_KEY in .env (and optionally LLM_PROVIDER / LLM_MODEL / LLM_BASE_URL).\n"
            "Tip: run 'uv run python src/cli.py --demo' to test the full LangGraph loop + real ML/Neo4j/ChromaDB tools offline."
        )
        if not sys.stdin.isatty():
            return 1
        choice = input("Start in offline --demo mode now? [y/N]: ").strip().lower()
        if choice not in {"y", "yes"}:
            return 1
        use_demo = True

    if use_demo:
        llm = DemoHRChatModel()
        mode_label = "Offline Demo Router (real ML + Neo4j + ChromaDB tools)"
    else:
        cfg = get_llm_config()
        llm = None
        mode_label = f"{cfg.provider} ({cfg.model})"

    logger = IterationLogger(args.log_file)
    session_id = str(uuid.uuid4())[:8]
    graph = build_agent_graph(llm=llm, logger=logger, session_id=session_id)
    state = None

    _print_banner(mode_label, args.log_file)

    if args.prompt:
        state, answer = run_agent_turn(graph, args.prompt, state=state)
        print(f"\nAssistant (iterations={state['iteration_count']}):\n{answer}\n")
        return 0

    while True:
        try:
            user_input = input("\nHR Manager > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return 0

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye.")
            return 0
        if user_input.lower() == "reset":
            state = None
            print("Conversation history cleared.")
            continue

        try:
            state, answer = run_agent_turn(graph, user_input, state=state)
            print(f"\nAssistant (iterations={state['iteration_count']}):\n{answer}")
        except Exception as exc:
            print(f"\nError during agent turn: {exc}")
            print("Tip: If you hit a provider rate/TPM limit, wait a few seconds or type 'reset' to clear history.")


if __name__ == "__main__":
    raise SystemExit(main())
