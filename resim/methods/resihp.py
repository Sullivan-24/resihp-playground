"""ResiHP (ours): progressive TP -> PP -> DP adaptation (paper §6).

§6.1 Selective device exclusion: per TP group, candidate degrees are the powers of
     two in [k_min, |G'|] (Eq. 3); the subgroup maximizing k * min p_i (Eq. 4) wins,
     and leftover healthy devices stay as standby.
§6.2 Layer repartition: one partition shared by all DP replicas, seeded by stage
     capacity and refined with the simulator in the loop; a stage whose replicas
     all failed is removed and its layers redistributed.
§6.3 Progress-aware workload migration (Algorithm 1): during planning, each stage
     compares forward progress across DP groups and migrates the next pending
     micro-batch from the slowest (or failed) replica to the fastest one when the
     gap exceeds delta and the destination has memory for it.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from ..cluster import Cluster, GpuId
from ..executor import TimingModel, replay
from ..metrics import compute_metrics
from ..plan import F, Op, Plan, Worker
from ..policies import AdaptivePolicy
from ..sim import ListScheduler, local_rank
from .base import Context, Method, counts_to_partition, healthy_partition, uniform_partition


@dataclass
class TPChoice:
    gpus: tuple[GpuId, ...]
    standby: tuple[GpuId, ...]
    score: float


def powers_of_two_upto(n: int) -> list[int]:
    out, k = [], 1
    while k <= n:
        out.append(k)
        k *= 2
    return out


def select_tp_subgroup(alive: list[GpuId], speed: dict[GpuId, float], k_min: int) -> TPChoice | None:
    """Eq. 3/4: argmax over power-of-two k >= k_min of k * min p_i on the top-k devices."""
    ranked = sorted(alive, key=lambda g: (-speed[g], g))
    best: TPChoice | None = None
    for k in powers_of_two_upto(len(ranked)):
        if k < k_min:
            continue
        chosen = tuple(sorted(ranked[:k]))
        score = k * min(speed[g] for g in chosen)
        if best is None or score > best.score + 1e-12 or (abs(score - best.score) <= 1e-12 and k > len(best.gpus)):
            standby = tuple(sorted(set(alive) - set(chosen)))
            best = TPChoice(chosen, standby, score)
    return best


class _Dead:
    """Policy wrapper: placeholder workers of failed stages never execute."""

    def __init__(self, inner: AdaptivePolicy, dead: set[int]):
        self.inner = inner
        self.dead = dead

    def select(self, sched: ListScheduler, wid: int, ready: list[Op]) -> Op | None:
        return None if wid in self.dead else self.inner.select(sched, wid, ready)


class ProgressAwareMigration:
    """Algorithm 1, evaluated before every dispatch round of the planning simulation.

    Progress P is the number of forwards a replica has completed, updated on every
    migration as Algorithm 1 prescribes ("Update P_dmin and P_dmax"): handing a
    micro-batch off counts as progress for the source, receiving one is owed work
    for the destination. Without this update the fastest replica keeps attracting
    work it has not executed yet.
    """

    def __init__(self, peers: dict[int, list[int]], dead: set[int], delta: int, cap: dict[int, int],
                 rank: dict[int, int]):
        self.peers = peers
        self.dead = dead
        self.delta = delta
        self.cap = cap
        self.rank = rank
        self.migrated: set[tuple[int, int]] = set()
        self.handed_off: dict[int, int] = defaultdict(int)
        self.received: dict[int, int] = defaultdict(int)
        self.log: list[tuple[int, int, int, int, str]] = []

    def progress(self, sched: ListScheduler, wid: int) -> int:
        return sched.state[wid].completed_f + self.handed_off[wid] - self.received[wid]

    def _migrate(self, sched: ListScheduler, mb: int, stage: int, src: int, dst: int, kind: str) -> None:
        sched.reroute(mb, stage, dst)
        self.migrated.add((mb, stage))
        self.handed_off[src] += 1
        self.received[dst] += 1
        self.log.append((mb, stage, src, dst, kind))

    def _next_pending(self, sched: ListScheduler, wid: int, stage: int, own_only: bool) -> int | None:
        home = sched.plan.workers[wid].pipeline
        best = None
        for op in sched.state[wid].pending:
            if op.kind != F or op.stage != stage:
                continue
            if own_only and (sched.plan.mb_pipeline[op.mb] != home or (op.mb, stage) in self.migrated):
                continue
            if best is None or self.rank[op.mb] < self.rank[best]:
                best = op.mb
        return best

    def _memory_feasible(self, sched: ListScheduler, wid: int) -> bool:
        st = sched.state[wid]
        queued = sum(1 for op in st.ready if op.kind == F)
        return st.live + queued + 1 <= self.cap[wid]

    def _destination(self, sched: ListScheduler, live: list[int]) -> int:
        def rank(w: int) -> tuple:
            pending_f = sum(1 for op in sched.state[w].pending if op.kind == F)
            return (-self.progress(sched, w), pending_f, w)
        return min(live, key=rank)

    def __call__(self, sched: ListScheduler) -> None:
        for stage, workers in self.peers.items():
            live = [w for w in workers if w not in self.dead]
            if not live:
                continue
            for w in workers:
                if w not in self.dead:
                    continue
                mb = self._next_pending(sched, w, stage, own_only=False)
                if mb is not None:
                    self._migrate(sched, mb, stage, w, self._destination(sched, live), "fail-stop")
            if len(live) < 2:
                continue
            slowest = min(live, key=lambda w: (self.progress(sched, w), -w))
            fastest = self._destination(sched, live)
            if self.progress(sched, fastest) - self.progress(sched, slowest) <= self.delta:
                continue
            mb = self._next_pending(sched, slowest, stage, own_only=True)
            if mb is None or not self._memory_feasible(sched, fastest):
                continue
            self._migrate(sched, mb, stage, slowest, fastest, "fail-slow")


class ResiHP(Method):
    name = "resihp"
    label = "ResiHP (ours)"
    summary = (
        "Progressive hybrid-parallel adaptation: selective TP device exclusion, layer "
        "repartition across PP stages, and progress-aware micro-batch migration across DP groups."
    )
    knowledge = "fail-stop (heartbeats) and fail-slow (workload-aware detector)"

    max_partition_candidates = 4

    # ------------------------------------------------------------- §6.1 TP
    def tp_step(self, ctx: Context, view: Cluster, layers: list[tuple[int, int]]) -> tuple[dict, list[str]]:
        p = ctx.scenario.parallel
        cost = ctx.cost
        choices: dict[tuple[int, int], TPChoice | None] = {}
        notes: list[str] = []
        for d in range(p.dp):
            for s in range(p.pp):
                group = ctx.truth.group(d, s)
                alive = [g for g in group if ctx.truth.alive(g)]
                speed = {g: 1.0 / view.slowdown(g) for g in alive}
                k_min = next(
                    (k for k in powers_of_two_upto(p.tp)
                     if cost.static_bytes(layers[s], k, p.dp) + cost.activation_bytes(layers[s], k)
                     <= cost.capacity_bytes()),
                    p.tp + 1,
                )
                choice = select_tp_subgroup(alive, speed, k_min) if alive else None
                choices[(d, s)] = choice
                if len(alive) == len(group) and (choice is None or len(choice.gpus) == len(group)):
                    continue
                if choice is None:
                    notes.append(f"TP: DP{d}/S{s} has {len(alive)} usable GPUs (< k_min={k_min}); worker excluded.")
                else:
                    notes.append(
                        f"TP: DP{d}/S{s} keeps {len(choice.gpus)}/{len(group)} GPUs "
                        f"(score k*min p = {choice.score:.2f}, k_min={k_min}); "
                        f"standby {len(choice.standby)}."
                    )
        return choices, notes

    # ------------------------------------------------------------- §6.2 PP
    def candidate_partitions(self, ctx: Context, view: Cluster, choices: dict) -> list[list[int]]:
        p = ctx.scenario.parallel
        cost = ctx.cost
        L = ctx.scenario.model.num_layers
        live_stages = [s for s in range(p.pp) if any(choices[(d, s)] for d in range(p.dp))]
        if not live_stages:
            return []
        n = len(live_stages)
        rate = []
        for s in live_stages:
            r = 0.0
            for d in range(p.dp):
                c = choices[(d, s)]
                if c is None:
                    continue
                per_layer = cost.layer_times(len(c.gpus)).total * view.worker_slowdown(c.gpus)
                r += 1.0 / per_layer
            rate.append(r)
        head_layers = 0.0
        if cost.head_times(p.tp).total > 0:
            head_layers = cost.head_times(p.tp).total / cost.layer_times(p.tp).total

        def proportional() -> list[int]:
            total_rate = sum(rate)
            raw = [(L + head_layers) * r / total_rate for r in rate]
            raw[-1] = max(1.0, raw[-1] - head_layers)
            scale = L / sum(raw)
            raw = [x * scale for x in raw]
            counts = [max(1, int(x)) for x in raw]
            while sum(counts) < L:
                i = max(range(n), key=lambda k: raw[k] - counts[k])
                counts[i] += 1
            while sum(counts) > L:
                i = max((k for k in range(n) if counts[k] > 1), key=lambda k: counts[k] - raw[k])
                counts[i] -= 1
            return counts

        def proxy(counts: list[int]) -> float:
            return max(
                (counts[i] + (head_layers if i == n - 1 else 0.0)) / rate[i] for i in range(n)
            )

        candidates = []
        uniform = [hi - lo for lo, hi in uniform_partition(L, n)]
        starts = [uniform, proportional()]
        if n == p.pp:
            starts.insert(0, [hi - lo for lo, hi in healthy_partition(ctx)])
        seed = starts[-1]
        for start in starts:
            if start not in candidates:
                candidates.append(start)
        current = list(seed)
        for _ in range(4 * n):
            loads = [(current[i] + (head_layers if i == n - 1 else 0.0)) / rate[i] for i in range(n)]
            hi = max(range(n), key=lambda i: loads[i])
            lo = min(range(n), key=lambda i: loads[i])
            if current[hi] <= 1 or hi == lo:
                break
            trial = list(current)
            trial[hi] -= 1
            trial[lo] += 1
            if proxy(trial) >= proxy(current) - 1e-12:
                break
            current = trial
            if current not in candidates:
                candidates.append(current)
        keep = starts[0] if n == p.pp else None
        candidates.sort(key=proxy)
        chosen = candidates[: self.max_partition_candidates]
        if keep is not None and keep not in chosen:
            chosen.append(keep)
        expanded = [[0] * p.pp for _ in chosen]
        for row, counts in zip(expanded, chosen):
            for s, c in zip(live_stages, counts):
                row[s] = c
        return expanded

    # ------------------------------------------------------------- §6.3 DP
    def build(self, ctx: Context, view: Cluster, choices: dict, counts: list[int], delta: int,
              feasibility: str = "memory") -> Plan | None:
        p = ctx.scenario.parallel
        cost = ctx.cost
        live_stages = [s for s in range(p.pp) if counts[s] > 0]
        layers = counts_to_partition([counts[s] for s in live_stages])
        workers: dict[int, Worker] = {}
        dead: set[int] = set()
        peers: dict[int, list[int]] = defaultdict(list)
        routes: dict[int, list[int]] = {}
        mb_pipeline: dict[int, int] = {}
        stage_wid: dict[tuple[int, int], int] = {}
        for d in range(p.dp):
            for j, s in enumerate(live_stages):
                c = choices[(d, s)]
                wid = len(workers)
                gpus = c.gpus if c is not None else tuple(ctx.truth.group(d, s))
                workers[wid] = Worker(wid, gpus, d, j, layers[j])
                if c is None:
                    dead.add(wid)
                peers[j].append(wid)
                stage_wid[(d, j)] = wid
        mb = 0
        for d in range(p.dp):
            for _ in range(p.microbatches_per_replica):
                routes[mb] = [stage_wid[(d, j)] for j in range(len(live_stages))]
                mb_pipeline[mb] = d
                mb += 1
        plan = Plan(
            method=self.name,
            workers=workers,
            split_backward=True,
            mb_pipeline=mb_pipeline,
            routes=routes,
            stage_layers={d: list(layers) for d in range(p.dp)},
        )
        live_per_stage = {j: sum(1 for w in peers[j] if w not in dead) for j in peers}
        cap: dict[int, int] = {}
        memory_slots: dict[int, int] = {}
        for wid, w in workers.items():
            slots = cost.activation_slots(w.layers, w.tp, live_per_stage[w.stage])
            if wid not in dead and slots < 1:
                return None
            memory_slots[wid] = max(1, slots)
            # Warm-up depth preference (legacy MAX_ACTIVATION_COUNTS = 2 x stages), never above memory.
            cap[wid] = max(1, min(slots, 2 * len(live_stages)))
        rank = local_rank(plan)
        # MemoryFeasible at projected arrival: "memory" checks HBM capacity; "depth" also
        # requires a free warm-up slot so the migrated forward can start soon.
        budget = memory_slots if feasibility == "memory" else cap
        migration = ProgressAwareMigration(peers, dead, delta, budget, rank)
        policy = _Dead(AdaptivePolicy(cap, key=lambda op: (rank[op.mb], op.mb)), dead)
        timing = TimingModel(plan, view, cost, blocking=ctx.blocking)
        ListScheduler(plan, timing, policy, hook=migration).run()
        for wid in dead:
            del plan.workers[wid]
            plan.orders.pop(wid, None)
        # The plan is emitted before the iteration starts, so rerouted inputs can be
        # sent as soon as they are produced.
        plan.route_time = {}
        plan.meta["migrations"] = migration.log
        plan.meta["partition"] = [counts[s] for s in live_stages]
        plan.meta["delta"] = delta
        plan.meta["feasibility"] = feasibility
        return plan

    def plan(self, ctx: Context) -> Plan:
        p = ctx.scenario.parallel
        view = ctx.belief(knows_slow=True, knows_links=True)
        base_layers = healthy_partition(ctx)
        choices, notes = self.tp_step(ctx, view, base_layers)
        dead_stages = [s for s in range(p.pp) if not any(choices[(d, s)] for d in range(p.dp))]
        partitions = self.candidate_partitions(ctx, view, choices)
        if not partitions:
            return Plan.infeasible(self.name, "no stage has a usable worker")

        # Every candidate is simulated before it is emitted (§6.3), so the scheduler can
        # afford to pick the partition and the progress-gap threshold delta jointly.
        base_delta = ctx.scenario.options.resihp_delta
        variants = [(d, f) for f in ("memory", "depth") for d in sorted({base_delta, base_delta + 1})]
        best: tuple[float, Plan, list[int]] | None = None
        for counts in partitions:
            for delta, feasibility in variants:
                plan = self.build(ctx, view, choices, counts, delta, feasibility)
                if plan is None:
                    break
                trace = replay(plan, TimingModel(plan, view, ctx.cost, blocking=ctx.blocking), ctx.cost)
                iteration = compute_metrics(plan, trace, ctx.scenario, ctx.cost, view).iteration_ms
                if best is None or iteration < best[0] - 1e-9:
                    best = (iteration, plan, counts)
                if not plan.meta["migrations"]:
                    break
        if best is None:
            return Plan.infeasible(self.name, "no layer partition fits in memory")
        _, plan, counts = best

        plan.decisions.extend(notes)
        if dead_stages:
            plan.decisions.append(
                f"PP: every DP replica of stage(s) {dead_stages} failed; the stage is removed and its layers redistributed."
            )
        healthy = [hi - lo for lo, hi in base_layers]
        chosen = [c for c in counts if c > 0]
        if chosen != healthy:
            plan.decisions.append(f"PP: layer partition {healthy} -> {chosen}.")
        moves = plan.meta["migrations"]
        if moves:
            by_kind: dict[str, int] = defaultdict(int)
            for *_, kind in moves:
                by_kind[kind] += 1
            summary = ", ".join(f"{n} {k}" for k, n in by_kind.items())
            plan.decisions.append(f"DP: migrated {len(moves)} stage workloads ({summary}).")
        return plan
