"""Dynamic failure traces: detection, recovery cost and automatic resume over many iterations.

A trace lists events (fail-slow, fail-stop, recovery, slow links) at iteration
indices. Every method sees an event only after its own detection latency, pays
its own reconfiguration cost, and then resumes with a plan for what it knows;
iterations always run on the true cluster state. Default overheads come from the
papers and are all editable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from .methods.base import Context, Method, evaluate
from .methods.greyhound import Greyhound
from .plan import Plan
from .registry import METHODS
from .spec import FailureSpec, GpuFault, LinkFault, Scenario


class TraceEvent(BaseModel):
    iteration: int = Field(ge=0)
    kind: Literal["slow", "stop", "recover", "link", "link_recover", "node_stop"]
    dp: int = 0
    pp: int = 0
    tp: int = 0
    slowdown: float = Field(2.0, ge=1.0)
    stage: int = 0
    extra_latency_ms: float = Field(0.0, ge=0)
    node: int = 0


class Overheads(BaseModel):
    """Recovery costs in seconds (detection latencies in iterations where noted)."""

    heartbeat_timeout_s: float = 3.0
    resihp_detect_iters: int = 2          # ResiHP §8.4: failures identified within 2-3 iterations
    resihp_replan_s: float = 1.5          # Fig. 13: scheduler planning <= 1.44 s
    comm_rebuild_s: float = 2.0           # Fig. 13: communication-group rebuild < 2 s
    state_transfer_gbs: float = 25.0      # P2P bandwidth for layer / optimizer-state copies
    greyhound_detect_iters: int = 5       # BOCD change point plus confirmation
    greyhound_validation_s: float = 3.0   # Table 5: 2.2-3.7 s per validation
    greyhound_s2_s: float = 3.0           # "a few seconds" to re-solve and apply
    greyhound_s3_s: float = 60.0          # topology adjustment "typically within one minute"
    recycle_switch_s: float = 1.0         # precomputed plans; plus normalization copy
    oobleck_reconfig_s: float = 6.0       # rendezvous timeouts of 2-10 s in Oobleck's simulator
    adaptra_detect_iters: int = 2
    adaptra_switch_s: float = 0.5
    restart_s: float = 180.0              # job restart and checkpoint load
    checkpoint_interval_iters: int = 50


class TimelineRequest(BaseModel):
    scenario: Scenario = Field(default_factory=Scenario)
    events: list[TraceEvent] = Field(default_factory=list)
    iterations: int = Field(200, ge=1, le=20000)
    methods: list[str] | None = None
    overheads: Overheads = Field(default_factory=Overheads)


@dataclass
class TimelinePoint:
    iteration: int
    time_s: float
    throughput: float
    samples: float


@dataclass
class TimelineResult:
    method: str
    label: str
    points: list[TimelinePoint] = field(default_factory=list)
    notes: list[tuple[float, str]] = field(default_factory=list)
    aborted_at: float | None = None

    @property
    def total_time_s(self) -> float:
        return self.points[-1].time_s if self.points else 0.0

    @property
    def total_samples(self) -> float:
        return self.points[-1].samples if self.points else 0.0

    @property
    def average_throughput(self) -> float:
        return self.total_samples / self.total_time_s if self.total_time_s > 0 else 0.0


def _apply(state: dict, event: TraceEvent, gpus_per_node: int, cluster_shape: tuple[int, int, int]) -> None:
    gpu = (event.dp, event.pp, event.tp)
    if event.kind == "slow":
        state["slow"][gpu] = event.slowdown
    elif event.kind == "stop":
        state["stop"].add(gpu)
    elif event.kind == "recover":
        state["slow"].pop(gpu, None)
        state["stop"].discard(gpu)
    elif event.kind == "link":
        state["links"][(event.dp, event.stage)] = event.extra_latency_ms
    elif event.kind == "link_recover":
        state["links"].pop((event.dp, event.stage), None)
    elif event.kind == "node_stop":
        dp_size, pp_size, tp_size = cluster_shape
        for pp in range(pp_size):
            for dp in range(dp_size):
                for tp in range(tp_size):
                    rank = pp * dp_size * tp_size + dp * tp_size + tp
                    if rank // gpus_per_node == event.node:
                        state["stop"].add((dp, pp, tp))


def _failures(state: dict) -> FailureSpec:
    return FailureSpec(
        gpus=[GpuFault(dp=g[0], pp=g[1], tp=g[2], kind="stop") for g in sorted(state["stop"])]
        + [GpuFault(dp=g[0], pp=g[1], tp=g[2], kind="slow", slowdown=s) for g, s in sorted(state["slow"].items())
           if g not in state["stop"]],
        links=[LinkFault(dp=d, stage=s, extra_latency_ms=x) for (d, s), x in sorted(state["links"].items())],
    )


def _empty_state() -> dict:
    return {"slow": {}, "stop": set(), "links": {}}


def _copy_state(state: dict) -> dict:
    return {"slow": dict(state["slow"]), "stop": set(state["stop"]), "links": dict(state["links"])}


class _Runner:
    def __init__(self, request: TimelineRequest):
        self.request = request
        self.base = request.scenario.healthy()
        p = self.base.parallel
        self.shape = (p.dp, p.pp, p.tp)
        self.samples_per_iteration = p.global_microbatches * self.base.model.micro_batch_size
        self.plans: dict[tuple, Plan] = {}
        self.times: dict[tuple, float | None] = {}

    def scenario(self, state: dict) -> Scenario:
        return self.base.model_copy(update={"failures": _failures(state)}, deep=True)

    @staticmethod
    def key(state: dict) -> tuple:
        return (tuple(sorted(state["stop"])), tuple(sorted(state["slow"].items())), tuple(sorted(state["links"].items())))

    def iteration_ms(self, method: Method, known: dict, true: dict) -> float | None:
        cache_key = (method.name, getattr(method, "level", None), self.key(known), self.key(true))
        if cache_key in self.times:
            return self.times[cache_key]
        plan_key = (method.name, getattr(method, "level", None), self.key(known))
        if plan_key not in self.plans:
            ctx = Context.build(self.scenario(known))
            plan = method.plan(ctx)
            plan.staggered_optimizer = self.base.options.staggered_optimizer
            self.plans[plan_key] = plan
        plan = self.plans[plan_key]
        value = None
        if plan.feasible:
            _, metrics, issues = evaluate(plan, Context.build(self.scenario(true)))
            if not any("failed GPU" in issue or "deadlock" in issue for issue in issues):
                value = metrics.iteration_ms
        self.times[cache_key] = value
        return value


# Which faults each method notices, and how it reacts to a fail-stop.
_PROFILE = {
    "resihp": {"slow": True, "stop": "adapt"},
    "greyhound": {"slow": True, "stop": "restart"},
    "greyhound_oracle": {"slow": True, "stop": "restart"},
    "recycle": {"slow": False, "stop": "adapt"},
    "recycle_plus": {"slow": True, "stop": "adapt"},
    "oobleck": {"slow": False, "stop": "adapt"},
    "oobleck_plus": {"slow": True, "stop": "adapt"},
    "adaptra": {"slow": True, "stop": "restart"},
    "no_mitigation": {"slow": False, "stop": "restart"},
    "fault_free": {"slow": False, "stop": "ignore"},
}


def _detect_iters(name: str, ov: Overheads) -> int:
    if name == "resihp":
        return ov.resihp_detect_iters
    if name == "adaptra":
        return ov.adaptra_detect_iters
    return ov.greyhound_detect_iters


def _reconfig_s(name: str, ov: Overheads, moved_bytes: float) -> float:
    transfer = moved_bytes / (ov.state_transfer_gbs * 1e9)
    if name == "resihp":
        return ov.resihp_replan_s + ov.comm_rebuild_s + transfer
    if name.startswith("recycle"):
        return ov.recycle_switch_s + transfer
    if name.startswith("oobleck"):
        return ov.oobleck_reconfig_s + transfer
    if name == "adaptra":
        return ov.adaptra_switch_s
    return ov.greyhound_s2_s


def _layer_state_bytes(scenario: Scenario) -> float:
    # One stage worth of weights + optimizer state, copied from a surviving replica.
    m, p = scenario.model, scenario.parallel
    layers = m.num_layers / p.pp
    return layers * m.params_per_layer * 18 / p.tp


def run_timeline(request: TimelineRequest) -> dict[str, TimelineResult]:
    runner = _Runner(request)
    names = request.methods or ["resihp", "greyhound", "recycle", "recycle_plus", "oobleck", "oobleck_plus",
                                "adaptra", "no_mitigation", "fault_free"]
    ov = request.overheads
    events = sorted(request.events, key=lambda e: e.iteration)
    moved = _layer_state_bytes(runner.base)
    results: dict[str, TimelineResult] = {}

    for name in names:
        profile = _PROFILE[name]
        method = METHODS[name]
        result = TimelineResult(name, method.label)
        true, known = _empty_state(), _empty_state()
        pending: list[tuple[int, str, TraceEvent]] = []
        t = samples = 0.0
        last_checkpoint = 0
        greyhound_level, impact = "S1", 0.0
        i = 0
        cursor = 0
        while i < request.iterations:
            while cursor < len(events) and events[cursor].iteration <= i:
                ev = events[cursor]
                cursor += 1
                if name == "fault_free":
                    continue
                _apply(true, ev, runner.base.hardware.gpus_per_node, runner.shape)
                if ev.kind in ("stop", "node_stop"):
                    t += ov.heartbeat_timeout_s
                    _apply(known, ev, runner.base.hardware.gpus_per_node, runner.shape)
                    if profile["stop"] == "restart":
                        lost = i - last_checkpoint
                        t += ov.restart_s
                        result.notes.append((t, f"fail-stop at iteration {i}: restart from checkpoint, {lost} iterations lost"))
                        i = last_checkpoint
                        samples = max(0.0, samples - lost * runner.samples_per_iteration)
                    else:
                        cost = _reconfig_s(name, ov, moved)
                        t += cost
                        result.notes.append((t, f"fail-stop at iteration {i}: detected and reconfigured in {ov.heartbeat_timeout_s + cost:.1f} s"))
                elif ev.kind == "recover":
                    gpu = (ev.dp, ev.pp, ev.tp)
                    if gpu in known["stop"]:
                        # Restart-based systems cannot grow back without another restart.
                        if profile["stop"] != "restart":
                            pending.append((i + _detect_iters(name, ov), "update", ev))
                    elif gpu in known["slow"]:
                        pending.append((i + _detect_iters(name, ov), "update", ev))
                elif ev.kind == "link_recover":
                    if (ev.dp, ev.stage) in known["links"]:
                        pending.append((i + _detect_iters(name, ov), "update", ev))
                elif profile["slow"]:
                    pending.append((i + _detect_iters(name, ov), "update", ev))
            due = [item for item in pending if item[0] <= i]
            if due:
                pending = [item for item in pending if item[0] > i]
                for _, _, ev in due:
                    _apply(known, ev, runner.base.hardware.gpus_per_node, runner.shape)
                if name.startswith("greyhound"):
                    t += ov.greyhound_validation_s
                    greyhound_level, impact = "S1", 0.0
                else:
                    t += _reconfig_s(name, ov, 0.0)
                result.notes.append((t, f"iteration {i}: {', '.join(ev.kind for _, _, ev in due)} detected; plan updated"))

            active = method
            if name == "greyhound":
                active = Greyhound(level=greyhound_level)
            ms = runner.iteration_ms(active, known if name != "fault_free" else _empty_state(),
                                     true if name != "fault_free" else _empty_state())
            if ms is None:
                result.aborted_at = t
                result.notes.append((t, f"iteration {i}: training cannot continue ({name} has no feasible plan)"))
                break
            t += ms / 1e3
            samples += runner.samples_per_iteration
            result.points.append(TimelinePoint(i, t, runner.samples_per_iteration / (ms / 1e3), samples))
            if (i + 1) % ov.checkpoint_interval_iters == 0:
                last_checkpoint = i + 1

            if name == "greyhound" and (known["slow"] or known["links"]):
                healthy_ms = runner.iteration_ms(Greyhound(level="S1"), _empty_state(), _empty_state()) or ms
                impact += max(0.0, ms - healthy_ms) / 1e3
                escalation = {"S1": ("S2", ov.greyhound_s2_s), "S2": ("S3", ov.greyhound_s3_s),
                              "S3": ("S4", ov.restart_s)}.get(greyhound_level)
                if escalation and impact >= escalation[1]:
                    greyhound_level = escalation[0]
                    t += escalation[1]
                    impact = 0.0
                    result.notes.append((t, f"iteration {i}: ski-rental escalates to {greyhound_level}"))
            i += 1
        results[name] = result
    return results
