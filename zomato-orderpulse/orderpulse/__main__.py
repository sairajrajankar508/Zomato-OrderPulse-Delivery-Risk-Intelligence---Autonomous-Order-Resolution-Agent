"""Command line entry point: ``python -m orderpulse <command>``."""

import argparse
import json

from orderpulse.config import get_settings

COMMANDS = ["download", "data", "train", "index", "eval", "serve", "loadtest", "report", "all"]


def main() -> None:
    """Dispatch one stage of the pipeline."""
    parser = argparse.ArgumentParser(prog="orderpulse")
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--quick", action="store_true", help="train only the base model")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    settings = get_settings()
    settings.reports_dir.mkdir(exist_ok=True)
    stages = (
        ["download", "data", "train", "index", "eval", "report"]
        if args.command == "all"
        else [args.command]
    )
    for stage in stages:
        if stage == "download":
            from orderpulse.data.download import download

            download()
        elif stage == "data":
            from orderpulse.data.build import build_data

            print(json.dumps(build_data(settings), indent=2))
        elif stage == "train":
            from orderpulse.models.experiments import train_all

            final = train_all(settings, quick=args.quick)
            print(json.dumps({k: final[k] for k in ("version", "model_run", "test")}, indent=2))
        elif stage == "index":
            from orderpulse.rag.build import build_index

            print(f"indexed {build_index(settings)} clauses")
        elif stage == "eval":
            from orderpulse.evaluation.agent_eval import evaluate_agent
            from orderpulse.evaluation.rag_eval import evaluate_rag

            print(json.dumps(evaluate_rag(settings), indent=2))
            print(json.dumps(evaluate_agent(settings), indent=2))
        elif stage == "report":
            from orderpulse.evaluation.report import write_reports

            write_reports(settings)
        elif stage == "loadtest":
            from orderpulse.evaluation.load_test import load_test

            url = f"http://{args.host}:{args.port}"
            print(json.dumps(load_test(settings, url), indent=2))
        elif stage == "serve":
            import uvicorn

            uvicorn.run(
                "orderpulse.api.main:create_app", factory=True, host=args.host, port=args.port
            )


if __name__ == "__main__":
    main()
