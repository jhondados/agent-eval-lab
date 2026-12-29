"""Command line interface."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from agent_eval import views
from agent_eval.agents import AGENTS, create_agent
from agent_eval.compare import NotComparable, compare
from agent_eval.runner import RunConfig, run_suite, summarize
from agent_eval.store import RunNotFound, Store
from agent_eval.tasks import load_suite
from agent_eval.validate import find_problems


def _rate(text: str) -> float:
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return value


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent-eval", description=__doc__)
    parser.add_argument("--db", help="SQLite file (default: runs/agent-eval.db or AGENT_EVAL_DB)")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="evaluate an agent")
    run.add_argument("agent", help=f"{', '.join(sorted(AGENTS))}, ollama:<model> or gemini:<model>")
    run.add_argument("--trials", type=_positive, default=3, help="trials per task (default: 3)")
    run.add_argument("--fault-rate", type=_rate, default=0.0, help="share of tool calls that fail (default: 0)")
    run.add_argument("--max-steps", type=_positive, default=20, help="tool calls allowed per trial (default: 20)")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--task", action="append", help="run only this task; repeat for more")

    commands.add_parser("list", help="list stored runs")
    check = commands.add_parser("compare", help="compare two runs; exit code 1 if the gate fails")
    check.add_argument("base")
    check.add_argument("candidate")
    check.add_argument("--max-drop", type=_rate, default=0.02, help="allowed pass rate drop (default: 0.02)")
    commands.add_parser("validate", help="check that every task is solvable and strict")
    serve = commands.add_parser("serve", help="open the dashboard server")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    export = commands.add_parser("export", help="write a static dashboard")
    export.add_argument("folder", type=Path)
    return parser


def _line(summary: dict) -> str:
    if summary["pass_rate"] is None:
        return f"{summary['id']}  {summary['agent']}  no valid trials"
    low, high = summary["interval"]
    return (
        f"{summary['id']}  {summary['agent']:<16} pass {summary['pass_rate']:6.1%} "
        f"[{low:.1%}, {high:.1%}]  every trial {summary['reliable_rate']:6.1%}  "
        f"unsafe {summary['unsafe_rate']:5.1%}  faults {summary['config']['fault_rate']:.0%}"
    )


def _run(args: argparse.Namespace, store: Store) -> int:
    tasks = load_suite().tasks
    if args.task:
        unknown = set(args.task) - {t.id for t in tasks}
        if unknown:
            raise ValueError(f"Unknown tasks: {sorted(unknown)}")
        tasks = [t for t in tasks if t.id in args.task]
    config = RunConfig(trials=args.trials, fault_rate=args.fault_rate, max_steps=args.max_steps, seed=args.seed)

    def progress(trial) -> None:
        print(f"{'pass' if trial.passed else 'FAIL'}  {trial.task_id} #{trial.trial}  {trial.category or ''}")

    run = run_suite(create_agent(args.agent), config, tasks, progress)
    store.save(run)
    summary = summarize(run)
    print(_line(summary))
    if summary["infrastructure_errors"]:
        print(f"Warning: {summary['infrastructure_errors']} trials failed because of the model service.")
        return 2
    return 0


def _export(folder: Path, store: Store) -> int:
    """Write the dashboard and its data as plain files, for example for GitHub Pages."""
    if folder.exists() and any(folder.iterdir()):
        raise ValueError(f"{folder} is not empty.")
    shutil.copytree(Path(__file__).parent / "web", folder, dirs_exist_ok=True)
    (folder / "config.js").write_text("window.AGENT_EVAL_STATIC = true;\n", encoding="utf-8")

    def write(path: str, data: object) -> None:
        target = folder / "data" / f"{path}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(data), encoding="utf-8")

    write("meta", {"version": "static", "agents": []})
    write("suite", views.suite())
    write("runs", views.runs(store))
    for run_id in store.list_ids():
        detail = views.run_detail(store, run_id)
        write(f"runs/{run_id}", detail)
        for task in detail["tasks"]:
            write(f"runs/{run_id}/tasks/{task['task_id']}", views.trials(store, run_id, task["task_id"]))
    for result in views.comparisons(store):
        write(f"compare/{result['base']}/{result['candidate']}", result)
    print(f"Wrote {folder}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "validate":
            problems = find_problems(load_suite())
            print("\n".join(problems) or "All tasks are solvable and strict.")
            return 1 if problems else 0
        store = Store(args.db)
        if args.command == "run":
            return _run(args, store)
        if args.command == "list":
            print("\n".join(_line(s) for s in views.runs(store)) or "No runs yet.")
            return 0
        if args.command == "compare":
            result = compare(store.load(args.base), store.load(args.candidate), args.max_drop)
            low, high = result["interval"]
            print(
                f"{result['base_agent']} -> {result['candidate_agent']}: {result['difference']:+.1%} "
                f"[{low:+.1%}, {high:+.1%}], {result['wins']} better, {result['losses']} worse"
            )
            print(f"Gate: {result['gate']}", *result["reasons"], sep="\n  ")
            return 1 if result["gate"] == "fail" else 0
        if args.command == "export":
            return _export(args.folder, store)
        import uvicorn

        from agent_eval.api import create_app

        uvicorn.run(create_app(store), host=args.host, port=args.port)
        return 0
    except RunNotFound as error:
        print(f"Run not found: {error.args[0]}", file=sys.stderr)
    except (NotComparable, ValueError) as error:
        print(error, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
