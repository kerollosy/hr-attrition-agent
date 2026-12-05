import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.agent.graph import build_agent_graph, run_agent_query  # noqa: E402
from src.config import DEFAULT_AGENT_LOG_PATH, MAX_AGENT_ITERATIONS  # noqa: E402

DISCLAIMER = "Disclaimer: Educational HR decision-support only. Do not use for real employment decisions."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HR Attrition Assistant CLI (LangGraph + HuggingFace)")
    parser.add_argument("-q", "--query", help="Run a single query and exit.")
    parser.add_argument("--no-log", action="store_true", help="Disable JSONL logging.")
    args = parser.parse_args(argv)

    log_path = None if args.no_log else DEFAULT_AGENT_LOG_PATH

    try:
        graph = build_agent_graph()
    except Exception as exc:
        print(f"[Config Error] {exc}", file=sys.stderr)
        return 1

    if args.query:
        res = run_agent_query(args.query, compiled_graph=graph, log_path=log_path)
        print(f"[iterations={res['iteration_count']}/{MAX_AGENT_ITERATIONS} | tools={res['tools_called']}]\n{res['answer']}")
        return 0

    print(f"HR Attrition Assistant | {DISCLAIMER}\nCommands: clear, exit\n")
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
            return 0
        if text.lower() == "clear":
            history = []
            print("History cleared.\n")
            continue

        res = run_agent_query(text, compiled_graph=graph, history=history, log_path=log_path)
        history = res["messages"]
        print(f"\n[iterations={res['iteration_count']}/{MAX_AGENT_ITERATIONS} | tools={res['tools_called']}]\n{res['answer']}\n")


if __name__ == "__main__":
    raise SystemExit(main())
