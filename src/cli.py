import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.agent.graph import build_agent_graph, run_agent_query
from src.config import DEFAULT_AGENT_LOG_PATH, MAX_AGENT_ITERATIONS, get_llm_config

DISCLAIMER = "Disclaimer: Educational HR decision-support only. Do not use for real employment decisions."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HR Attrition Assistant CLI (LangGraph)")
    parser.add_argument("-q", "--query", help="Run a single query and exit.")
    parser.add_argument(
        "--log-file",
        default=str(DEFAULT_AGENT_LOG_PATH),
        help=f"Path to JSONL iteration log file (default: {DEFAULT_AGENT_LOG_PATH}).",
    )
    parser.add_argument("--no-log", action="store_true", help="Disable JSONL logging.")
    args = parser.parse_args(argv)

    log_path = None if args.no_log else args.log_file

    try:
        cfg = get_llm_config()
        graph = build_agent_graph()
    except Exception as exc:
        print(f"[Config Error] {exc}", file=sys.stderr)
        return 1

    if args.query:
        try:
            res = run_agent_query(args.query, compiled_graph=graph, log_path=log_path)
        except Exception as exc:
            print(f"[Agent Error] {exc}", file=sys.stderr)
            return 1
        print(
            f"[iterations={res['iteration_count']}/{MAX_AGENT_ITERATIONS} | tools={res['tools_called']}]\n"
            f"{res['answer']}"
        )
        return 0

    print(
        f"HR Attrition Assistant | Model: {cfg.provider} ({cfg.model})\n"
        f"{DISCLAIMER}\n"
        "Commands: clear/reset, exit/quit\n"
    )
    history = []
    while True:
        try:
            text = input("HR > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return 0
        if not text:
            continue
        if text.lower() in {"exit", "quit"}:
            print("Goodbye.")
            return 0
        if text.lower() in {"clear", "reset"}:
            history = []
            print("History cleared.\n")
            continue

        try:
            res = run_agent_query(text, compiled_graph=graph, history=history, log_path=log_path)
            history = res["messages"]
            print(
                f"\n[iterations={res['iteration_count']}/{MAX_AGENT_ITERATIONS} | tools={res['tools_called']}]\n"
                f"{res['answer']}\n"
            )
        except Exception as exc:
            print(
                f"\n[Agent Error] {exc}\n"
                "Tip: Check your API key/network or type 'clear' to reset conversation history.\n"
            )


if __name__ == "__main__":
    raise SystemExit(main())
