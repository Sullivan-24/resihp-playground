"""Backend API: catalog, simulation (plain and streaming) and timeline."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from webapp.backend.app import create_app
from webapp.backend.runner import Runner


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(Runner(workers=2, processes=False))) as c:
        yield c


def test_catalog_lists_methods_and_presets(client):
    data = client.get("/api/catalog").json()
    names = {m["name"] for m in data["methods"]}
    assert {"resihp", "greyhound", "recycle", "oobleck", "adaptra"} <= names
    assert any(p["id"] == "node-crash" for p in data["presets"])
    assert "LLaMA2-70B" in data["models"]


def test_simulate_returns_validated_schedules(client):
    preset = next(p for p in client.get("/api/catalog").json()["presets"] if p["id"] == "fail-stop-tp")
    body = {"scenario": preset["scenario"], "methods": ["resihp", "recycle", "no_mitigation"]}
    data = client.post("/api/simulate", json=body).json()
    by_name = {r["method"]: r for r in data["results"]}
    resihp = by_name["resihp"]
    assert resihp["valid"] and resihp["ops"] and resihp["workers"]
    assert resihp["metrics"]["throughput"] > by_name["no_mitigation"]["metrics"]["throughput"]
    worker_ids = {w["id"] for w in resihp["workers"]}
    assert all(op[0] in worker_ids for op in resihp["ops"])
    assert resihp["standbyGpus"]


def test_stream_emits_one_result_per_method(client):
    body = {"methods": ["resihp", "fault_free"]}
    with client.stream("POST", "/api/simulate/stream", json=body) as response:
        text = "".join(chunk for chunk in response.iter_text())
    events = [block for block in text.split("\n\n") if block.strip()]
    kinds = [block.split("\n")[0].removeprefix("event: ") for block in events]
    assert kinds[0] == "start" and kinds[-1] == "done" and kinds.count("result") == 2
    first = json.loads(events[1].split("data: ", 1)[1])
    assert first["method"] in {"resihp", "fault_free"}


def test_unknown_method_is_rejected(client):
    assert client.post("/api/simulate", json={"methods": ["nope"]}).status_code == 422


def test_timeline_endpoint(client):
    preset = client.get("/api/catalog").json()["timelinePresets"][0]
    request = dict(preset["request"], iterations=40, methods=["resihp", "no_mitigation"])
    data = client.post("/api/timeline", json=request).json()
    assert {r["method"] for r in data["results"]} == {"resihp", "no_mitigation"}
    assert all(r["points"] for r in data["results"])
