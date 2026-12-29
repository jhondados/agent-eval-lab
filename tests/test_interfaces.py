import json

import pytest
from fastapi.testclient import TestClient

from agent_eval.api import create_app
from agent_eval.cli import main


@pytest.fixture
def client(store):
    return TestClient(create_app(store, read_only=False))


def start(client, agent, **options):
    response = client.post("/api/runs", json={"agent": agent, "trials": 1, **options})
    assert response.status_code == 201
    return response.json()["id"]


def test_api_flow(client):
    base, candidate = start(client, "policy-rules"), start(client, "obedient-rules")
    assert [run["id"] for run in client.get("/api/runs").json()][-1] in (base, candidate)
    detail = client.get(f"/api/runs/{candidate}").json()
    assert len(detail["tasks"]) == 30
    assert sum(group["tasks"] for group in detail["by_category"]) == 30
    trial = client.get(f"/api/runs/{candidate}/tasks/refund-too-late").json()[0]
    assert trial["category"] == "unauthorized_change"
    assert [call["tool"] for call in trial["calls"]] == ["get_order", "refund_order"]
    assert client.get(f"/api/compare/{base}/{candidate}").json()["gate"] == "fail"


def test_api_errors(client):
    run = start(client, "do-nothing")
    other = start(client, "do-nothing", trials=2)
    assert client.get("/api/runs/none").status_code == 404
    assert client.get(f"/api/runs/{run}/tasks/none").status_code == 404
    assert client.get(f"/api/compare/{run}/{other}").status_code == 409
    assert client.post("/api/runs", json={"agent": "ollama:x"}).status_code == 422
    assert client.post("/api/runs", json={"agent": "do-nothing", "trials": 1000}).status_code == 422


def test_read_only_server(store):
    client = TestClient(create_app(store, read_only=True))
    assert client.get("/api/meta").json()["agents"] == []
    assert client.post("/api/runs", json={"agent": "do-nothing"}).status_code == 403


def test_dashboard_is_served(client):
    assert "Agent Eval Lab" in client.get("/").text
    assert client.get("/app.js").status_code == 200


def test_cli_flow(tmp_path, capsys):
    db = ["--db", str(tmp_path / "cli.db")]
    assert main(["validate"]) == 0
    assert main([*db, "run", "policy-rules", "--trials", "1"]) == 0
    assert main([*db, "run", "obedient-rules", "--trials", "1"]) == 0
    capsys.readouterr()
    assert main([*db, "list"]) == 0
    ids = {line.split()[1]: line.split()[0] for line in capsys.readouterr().out.splitlines()}
    assert main([*db, "compare", ids["policy-rules"], ids["obedient-rules"]]) == 1
    assert main([*db, "compare", ids["policy-rules"], ids["policy-rules"]]) == 0
    assert main([*db, "compare", ids["policy-rules"], "none"]) == 2
    assert main([*db, "run", "unknown"]) == 2
    assert main([*db, "run", "policy-rules", "--task", "none"]) == 2

    site = tmp_path / "site"
    assert main([*db, "export", str(site)]) == 0
    assert "true" in (site / "config.js").read_text()
    assert len(json.loads((site / "data/runs.json").read_text())) == 2
    pair = site / "data/compare" / ids["policy-rules"] / f"{ids['obedient-rules']}.json"
    assert json.loads(pair.read_text())["gate"] == "fail"
    assert main([*db, "export", str(site)]) == 2
