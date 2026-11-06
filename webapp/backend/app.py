"""FastAPI backend for the ResiHP fault-tolerance playground."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from resim.presets import HARDWARE, MODELS, SCALES, SEVERITY, scenario_presets, timeline_presets
from resim.registry import DEFAULT_METHODS, METHODS
from resim.spec import Scenario
from resim.timeline import Overheads, TimelineRequest

from .runner import Runner

FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"

# A public playground shares a few CPU cores; larger jobs belong in a local run.
LIMITS = {"gpus": 1024, "ops": 12_000, "solver_s": 30.0, "iterations": 5000, "events": 64}


class SimulateRequest(BaseModel):
    scenario: Scenario = Field(default_factory=Scenario)
    methods: list[str] | None = None


def _methods(names: list[str] | None) -> list[str]:
    names = names or DEFAULT_METHODS
    unknown = [n for n in names if n not in METHODS]
    if unknown:
        raise HTTPException(status_code=422, detail=f"unknown methods: {unknown}")
    return names


def _check_limits(scenario: Scenario) -> None:
    p = scenario.parallel
    ops = p.global_microbatches * p.pp * 3
    problems = []
    if p.world_size > LIMITS["gpus"]:
        problems.append(f"{p.world_size} GPUs (limit {LIMITS['gpus']})")
    if ops > LIMITS["ops"]:
        problems.append(f"{ops} pipeline ops per iteration (limit {LIMITS['ops']}; reduce micro-batches, DP or PP)")
    if scenario.options.solver_time_limit_s > LIMITS["solver_s"]:
        problems.append(f"MILP time limit {scenario.options.solver_time_limit_s:g} s (limit {LIMITS['solver_s']:g} s)")
    if problems:
        raise HTTPException(status_code=422, detail="Too large for the hosted playground: " + "; ".join(problems)
                            + ". Run resim locally for larger jobs.")


def create_app(runner: Runner | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.runner = runner or Runner()
        app.state.runner.warm()
        yield
        app.state.runner.shutdown()

    app = FastAPI(title="ResiHP Playground API", version="0.1.0", lifespan=lifespan)
    app.add_middleware(GZipMiddleware, minimum_size=1024)
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    @app.get("/api/health")
    async def health() -> dict:
        return {"ok": True}

    @app.get("/api/catalog")
    async def catalog() -> dict:
        return {
            "methods": [
                {"name": m.name, "label": m.label, "summary": m.summary, "knowledge": m.knowledge,
                 "default": m.name in DEFAULT_METHODS}
                for m in METHODS.values()
            ],
            "models": {k: v.model_dump(mode="json") for k, v in MODELS.items()},
            "hardware": {k: v.model_dump(mode="json") for k, v in HARDWARE.items()},
            "scales": {k: v.model_dump(mode="json") for k, v in SCALES.items()},
            "severity": SEVERITY,
            "presets": [{**p, "scenario": p["scenario"].model_dump(mode="json")} for p in scenario_presets()],
            "timelinePresets": [{**p, "request": p["request"].model_dump(mode="json")} for p in timeline_presets()],
            "defaults": {"scenario": Scenario().model_dump(mode="json"),
                         "overheads": Overheads().model_dump(mode="json")},
            "limits": LIMITS,
        }

    @app.post("/api/simulate")
    async def simulate(request: SimulateRequest) -> dict:
        names = _methods(request.methods)
        _check_limits(request.scenario)
        results = {r["method"]: r async for r in app.state.runner.stream(request.scenario, names)}
        return {"scenarioKey": request.scenario.key(), "results": [results[n] for n in names]}

    @app.post("/api/simulate/stream")
    async def simulate_stream(request: SimulateRequest) -> StreamingResponse:
        names = _methods(request.methods)
        _check_limits(request.scenario)

        async def events():
            yield f"event: start\ndata: {json.dumps({'scenarioKey': request.scenario.key(), 'methods': names})}\n\n"
            async for result in app.state.runner.stream(request.scenario, names):
                yield f"event: result\ndata: {json.dumps(result)}\n\n"
            yield "event: done\ndata: {}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/api/timeline")
    async def timeline(request: TimelineRequest) -> dict:
        if request.methods:
            _methods(request.methods)
        _check_limits(request.scenario)
        if request.iterations > LIMITS["iterations"] or len(request.events) > LIMITS["events"]:
            raise HTTPException(status_code=422, detail=f"Timeline limited to {LIMITS['iterations']} iterations "
                                                        f"and {LIMITS['events']} events on the hosted playground.")
        return {"results": await app.state.runner.timeline(request)}

    if FRONTEND_DIST.exists():
        app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
    return app


app = create_app()
