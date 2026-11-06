"""ReCycle (Gandhi et al., SOSP'24): adaptive pipelining with decoupled backprop.

1. Failure Normalization (Alg. 1): a DP over stages spreads the F failures across
   peer groups and pushes them to later stages; each failed worker then swaps roles
   with the healthy worker at its normalized position (one P2P parameter copy).
   The paper prints COST(f) = min(0, ...), which can never be positive; we use
   max(0, extra work - available bubble slots), matching the stated intent.
2. Adaptive Pipelining: a failed worker's micro-batches are spread round-robin over
   its functional DP peers (ReRouteAct/ReRouteGrad keep F, B and W on one peer).
3. Adaptive Schedule Generation: the MILP of Eqs. 1-6 over every op (decoupled
   B/W anywhere, per-worker no-overlap, activation-memory limit), plus the Staggered
   Optimizer as a periodic constraint, solved by CP-SAT or Gurobi and warm-started
   from a list schedule.

Vanilla ReCycle only knows about fail-stop: it plans with the costs profiled at
job start, so fail-slow devices only show up when the plan is executed.
"""

from __future__ import annotations

from collections import defaultdict

from ..executor import TimingModel
from ..metrics import worker_tails
from ..plan import Plan, Worker
from ..policies import AdaptivePolicy, QuotaPriorityPolicy
from ..sim import ListScheduler, local_rank
from ..solvers import build_problem, solve
from .base import (
    Context,
    Method,
    base_orders,
    base_split,
    build_plan,
    checkpoint_restart_layouts,
    healthy_partition,
    warmup_caps,
)


def normalization_cost(failures: int, dp: int, pp: int, microbatches: int) -> int:
    if failures <= 0:
        return 0
    return max(0, 3 * microbatches * failures - 3 * (dp - failures) * (pp - 1))


def normalize_failures(total: int, dp: int, pp: int, microbatches: int) -> list[int] | None:
    """Algorithm 1: failures per stage minimizing total rerouting overhead.

    Ties prefer later stages (more cool-down bubbles). At most dp-1 failures per
    stage so every stage keeps a functional peer.
    """
    inf = float("inf")
    cap = dp - 1
    cost = [[inf] * (total + 1) for _ in range(pp)]
    choice = [[0] * (total + 1) for _ in range(pp)]
    for f in range(total + 1):
        if f <= cap:
            cost[0][f] = normalization_cost(f, dp, pp, microbatches)
            choice[0][f] = f
    for i in range(1, pp):
        for f in range(total + 1):
            for x in range(min(f, cap) + 1):
                c = cost[i - 1][f - x] + normalization_cost(x, dp, pp, microbatches)
                if c < cost[i][f] or (c == cost[i][f] and x > choice[i][f]):
                    cost[i][f] = c
                    choice[i][f] = x
    if cost[pp - 1][total] == inf:
        return None
    counts = [0] * pp
    f = total
    for i in range(pp - 1, -1, -1):
        counts[i] = choice[i][f]
        f -= counts[i]
    return counts


def assign_roles(dead: set[tuple[int, int]], dp: int, pp: int, targets: list[int]) -> dict[tuple[int, int], tuple[int, int]] | None:
    """Map each (pipeline, stage role) to a physical group after swapping failures
    to their normalized stages. Returns None if the counts cannot be realized."""
    remaining = defaultdict(int)
    for d, _ in dead:
        remaining[d] += 1
    target_of: dict[int, set[int]] = defaultdict(set)
    for stage in range(pp - 1, -1, -1):
        need = targets[stage]
        for d in sorted(remaining, key=lambda d: (-remaining[d], d)):
            if need == 0:
                break
            if remaining[d] > 0 and stage not in target_of[d]:
                target_of[d].add(stage)
                remaining[d] -= 1
                need -= 1
        if need:
            return None
    roles: dict[tuple[int, int], tuple[int, int]] = {(d, s): (d, s) for d in range(dp) for s in range(pp)}
    for d in range(dp):
        dead_roles = [s for s in range(pp) if (d, s) in dead]
        wanted = target_of.get(d, set())
        movers = [s for s in dead_roles if s not in wanted]
        free = [t for t in sorted(wanted) if t not in dead_roles]
        for s, t in zip(movers, free):
            roles[(d, s)], roles[(d, t)] = roles[(d, t)], roles[(d, s)]
    return roles


class ReCycle(Method):
    name = "recycle"
    label = "ReCycle"
    summary = (
        "Reroutes a failed worker's micro-batches to its DP peers and schedules the extra work "
        "into bubbles with decoupled backprop, an MILP planner and a staggered optimizer."
    )
    knowledge = "fail-stop only; costs profiled at job start (fail-slow is not detected)"
    knows_slow = False

    def plan(self, ctx: Context) -> Plan:
        p = ctx.scenario.parallel
        opts = ctx.scenario.options
        view = ctx.belief(knows_slow=self.knows_slow, knows_links=self.knows_slow)
        dead = ctx.truth.dead_groups(opts.failure_unit)
        for s in range(p.pp):
            if all((d, s) in dead for d in range(p.dp)):
                return Plan.infeasible(
                    self.name, f"every DP replica of stage {s} failed: no functional peer to reroute to; training aborts"
                )
        if not dead and not view.slow_gpus() and not view.link_faults():
            # Nothing ReCycle knows of to adapt to: it keeps running the job's normal schedule.
            plan = build_plan(self.name, checkpoint_restart_layouts(ctx, list(range(p.dp))), base_split(ctx))
            base_orders(plan, ctx)
            return plan
        decisions: list[str] = []
        roles = {(d, s): (d, s) for d in range(p.dp) for s in range(p.pp)}
        if dead:
            targets = normalize_failures(len(dead), p.dp, p.pp, p.microbatches_per_replica)
            mapped = assign_roles(dead, p.dp, p.pp, targets) if targets is not None else None
            if mapped is not None:
                roles = mapped
                swaps = [(r, g) for r, g in roles.items() if r != g and g not in dead]
                decisions.append(
                    f"Failure Normalization: failures per stage {targets}; {len(swaps)} role swap(s) by P2P parameter copy."
                )
            else:
                decisions.append("Failure Normalization: counts not realizable; failures kept in place.")

        layers = healthy_partition(ctx)
        workers: dict[int, Worker] = {}
        role_wid: dict[tuple[int, int], int] = {}
        failed_roles: set[tuple[int, int]] = set()
        for (d, s), group in sorted(roles.items()):
            if group in dead:
                failed_roles.add((d, s))
                continue
            wid = len(workers)
            workers[wid] = Worker(wid, tuple(ctx.truth.group(*group)), d, s, layers[s])
            role_wid[(d, s)] = wid

        routes: dict[int, list[int]] = {}
        mb_pipeline: dict[int, int] = {}
        rr = {s: 0 for s in range(p.pp)}
        rerouted = 0
        mb = 0
        per_pipeline = self.microbatch_counts(ctx, view, workers, role_wid, failed_roles, decisions)
        for d in range(p.dp):
            for _ in range(per_pipeline[d]):
                route = []
                for s in range(p.pp):
                    if (d, s) in failed_roles:
                        peers = [role_wid[(e, s)] for e in range(p.dp) if (e, s) in role_wid]
                        route.append(peers[rr[s] % len(peers)])
                        rr[s] += 1
                        rerouted += 1
                    else:
                        route.append(role_wid[(d, s)])
                routes[mb] = route
                mb_pipeline[mb] = d
                mb += 1
        if rerouted:
            decisions.append(f"Adaptive Pipelining: {rerouted} stage workloads rerouted round-robin to DP peers.")

        plan = Plan(
            method=self.name,
            workers=workers,
            split_backward=True,
            mb_pipeline=mb_pipeline,
            routes=routes,
            stage_layers={d: list(layers) for d in range(p.dp)},
            staggered_optimizer=opts.staggered_optimizer,
        )
        timing = TimingModel(plan, view, ctx.cost, blocking=ctx.blocking)
        rank = local_rank(plan)
        key = lambda op: (rank[op.mb], op.mb)  # noqa: E731
        quota = {wid: p.pp - w.stage for wid, w in workers.items()}
        replicas = {s: sum(1 for w in workers.values() if w.stage == s) for s in range(p.pp)}
        slots = {wid: ctx.cost.activation_slots(w.layers, w.tp, replicas[w.stage]) for wid, w in workers.items()}
        # Warm start: the better of a ZB-H1-style quota schedule and the job's base schedule.
        warm_start, warm_makespan = None, float("inf")
        for policy in (QuotaPriorityPolicy(quota, key=key, memory_slots=slots), AdaptivePolicy(warmup_caps(plan, ctx.cost), key=key)):
            heuristic = ListScheduler(plan, timing, policy)
            heuristic.run()
            makespan = max(heuristic.end.values(), default=0.0)
            if makespan < warm_makespan - 1e-9:
                warm_start, warm_makespan = {wid: list(ops) for wid, ops in plan.orders.items()}, makespan
        plan.orders = {wid: list(ops) for wid, ops in warm_start.items()}
        tails = worker_tails(plan, ctx.cost, view) if ctx.scenario.options.include_sync else {}
        problem = build_problem(plan, timing, ctx.cost, tails, plan.staggered_optimizer,
                                ctx.scenario.options.enforce_memory, hint_orders=warm_start)
        result = solve(problem, opts.solver_backend, opts.solver_time_limit_s)
        if result.orders is not None:
            plan.orders = result.orders
            gap = result.gap
            decisions.append(
                f"MILP ({result.backend}): {result.status}, objective {result.objective_ms:.1f} ms"
                + (f", gap {gap * 100:.1f}%" if gap is not None else "")
                + f", {result.wall_s:.1f} s."
            )
        else:
            decisions.append(f"MILP ({result.backend}): {result.status}; using the list-scheduling warm start.")
        decisions.extend(result.notes)
        plan.decisions = decisions
        plan.meta["solver"] = {
            "backend": result.backend,
            "status": result.status,
            "objective_ms": result.objective_ms,
            "bound_ms": result.bound_ms,
            "gap": result.gap,
            "wall_s": result.wall_s,
        }
        return plan

    def microbatch_counts(self, ctx: Context, view, workers: dict[int, Worker], role_wid: dict,
                          failed_roles: set, decisions: list[str]) -> list[int]:
        """Vanilla ReCycle keeps the per-replica batch; failed roles are rerouted instead."""
        return [ctx.scenario.parallel.microbatches_per_replica] * ctx.scenario.parallel.dp


class StrengthenedReCycle(ReCycle):
    name = "recycle_plus"
    label = "ReCycle + Greyhound"
    summary = (
        "ReCycle with Greyhound's fail-slow detection and micro-batch redistribution (paper §8.1); "
        "rerouted work may still land on degraded peers."
    )
    knowledge = "fail-stop and fail-slow"
    knows_slow = True

    def microbatch_counts(self, ctx: Context, view, workers: dict[int, Worker], role_wid: dict,
                          failed_roles: set, decisions: list[str]) -> list[int]:
        from .greyhound import minmax_allocation

        p = ctx.scenario.parallel
        live = [d for d in range(p.dp) if any((d, s) in role_wid for s in range(p.pp))]
        per_mb = []
        for d in live:
            per_mb.append(max(
                ctx.cost.stage_times(workers[role_wid[(d, s)]].layers, p.tp).total
                * view.worker_slowdown(workers[role_wid[(d, s)]].gpus)
                for s in range(p.pp)
                if (d, s) in role_wid
            ))
        counts = [0] * p.dp
        for d, c in zip(live, minmax_allocation(p.global_microbatches, per_mb)):
            counts[d] = c
        decisions.append(f"Greyhound S2: per-micro-batch time {[round(t, 1) for t in per_mb]} ms -> {counts}.")
        return counts
