"""HTTP API and dashboard."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent_eval import __version__, views
from agent_eval.agents import AGENTS, create_agent
from agent_eval.compare import NotComparable, compare
from agent_eval.runner import RunConfig, run_suite, summarize
from agent_eval.store import RunNotFound, Store

WEB = Path(__file__).parent / "web"


class RunRequest(BaseModel):
    agent: str
    trials: int = Field(3, ge=1, le=10)
    fault_rate: float = Field(0.0, ge=0, le=0.5)
    seed: int = 0


def create_app(store: Store | None = None, read_only: bool | None = None) -> FastAPI:
    app = FastAPI(title="Agent Eval Lab", version=__version__)
    db = store or Store()
    locked = os.environ.get("AGENT_EVAL_READ_ONLY") == "1" if read_only is None else read_only

    def load(run_id: str):
        try:
            return db.load(run_id)
        except RunNotFound as error:
            raise HTTPException(404, f"Run {run_id} not found.") from error

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/meta")
    def meta() -> dict[str, Any]:
        return {"version": __version__, "agents": [] if locked else sorted(AGENTS)}

    @app.get("/api/suite")
    def suite() -> dict[str, Any]:
        return views.suite()

    @app.get("/api/runs")
    def list_runs() -> list[dict[str, Any]]:
        return views.runs(db)

    @app.post("/api/runs", status_code=201)
    def start_run(request: RunRequest) -> dict[str, Any]:
        """Run a baseline. LLM runs can be slow or cost money, so they start from the CLI only."""
        if locked:
            raise HTTPException(403, "This server is read-only.")
        if request.agent not in AGENTS:
            raise HTTPException(422, f"Use one of {sorted(AGENTS)}. Start LLM runs from the command line.")
        run = run_suite(create_agent(request.agent), RunConfig(**request.model_dump(exclude={"agent"})))
        db.save(run)
        return summarize(run)

    @app.get("/api/runs/{run_id}")
    def run_detail(run_id: str) -> dict[str, Any]:
        load(run_id)
        return views.run_detail(db, run_id)

    @app.get("/api/runs/{run_id}/tasks/{task_id}")
    def task_trials(run_id: str, task_id: str) -> list[dict[str, Any]]:
        load(run_id)
        if not (found := views.trials(db, run_id, task_id)):
            raise HTTPException(404, f"Run {run_id} has no task {task_id}.")
        return found

    @app.get("/api/compare/{base}/{candidate}")
    def compare_runs(base: str, candidate: str, max_drop: Annotated[float, Query(ge=0, le=1)] = 0.02) -> dict[str, Any]:
        try:
            return compare(load(base), load(candidate), max_drop)
        except NotComparable as error:
            raise HTTPException(409, str(error)) from error

    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
    return app
