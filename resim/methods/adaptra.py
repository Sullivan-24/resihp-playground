"""Adaptra (Wu et al., 2025): straggler-resilient pipeline adaptation.

* Base schedule is ZeroBubble (B/W decoupled) built by list scheduling (§4.3):
  forwards only until the warm-up quota x_i, then priority B > F > W.
* Algorithm 1 (initial planning) spends the activation memory on warm-up depth,
  balancing the slack Delta_i = x_i - x_{i+1} across links.
* When a link violates Eq. 1, tF_i + tB_i + 2c_i <= Delta_i (tF_{i+1} + tB_{i+1}),
  Algorithm 2 recomputes x_i backward from the last stage, and the decoupled data
  plane takes over: P2P no longer blocks compute, activations may spill to host
  memory, and each transfer pays a host-staging cost.
* Fail-stop is out of scope (the paper evaluates fail-slow only), so it falls back
  to checkpoint-restart on healthy replicas.
"""

from __future__ import annotations

import math

from ..executor import TimingModel
from ..plan import B, F, Op, Plan
from ..policies import QuotaPriorityPolicy
from ..sim import ListScheduler, local_rank
from .base import Context, Method, base_orders, base_split, build_plan, checkpoint_restart_layouts, surviving_replicas


def initial_warmup(num_stages: int, max_activations: int, num_microbatches: int) -> list[int]:
    """Algorithm 1: x_0 = x_max, then decrease by balanced slack down to x_{S-1} = 1."""
    x_max = max(1, min(max_activations, num_microbatches))
    if num_stages == 1:
        return [x_max]
    avg, rem = divmod(x_max - 1, num_stages - 1)
    x = [x_max]
    for i in range(1, num_stages):
        delta = avg + 1 if i <= rem else avg
        x.append(max(1, x[-1] - delta))
    return x


def adapted_warmup(num_microbatches: int, t_f: list[float], t_b: list[float], comm: list[float]) -> list[int]:
    """Algorithm 2: x_{S-1} = 1 and Delta_i from Eq. 1, clipped by N - 2S."""
    num_stages = len(t_f)
    x = [1] * num_stages
    clip = num_microbatches - 2 * num_stages
    for i in range(num_stages - 2, -1, -1):
        need = math.ceil((t_f[i] + t_b[i] + 2 * comm[i]) / (t_f[i + 1] + t_b[i + 1]) - 1e-9)
        delta = max(1, min(clip, max(need, 2)))
        x[i] = min(num_microbatches, x[i + 1] + delta)
    return x


def eq1_violations(x: list[int], t_f: list[float], t_b: list[float], comm: list[float]) -> list[int]:
    return [
        i
        for i in range(len(x) - 1)
        if t_f[i] + t_b[i] + 2 * comm[i] > (x[i] - x[i + 1]) * (t_f[i + 1] + t_b[i + 1]) + 1e-9
    ]


class Adaptra(Method):
    name = "adaptra"
    label = "Adaptra"
    summary = (
        "Adapts ZeroBubble warm-up depth so inter-stage slack absorbs slow links (Alg. 1/2), "
        "and offloads P2P to a CPU-side data plane to avoid head-of-line blocking."
    )
    knowledge = "fail-slow after detection (profiled stage times, monitored link delays); no fail-stop handling"

    def plan(self, ctx: Context) -> Plan:
        p = ctx.scenario.parallel
        replicas = surviving_replicas(ctx)
        if not replicas:
            return Plan.infeasible(self.name, "every DP replica lost a GPU; Adaptra cannot tolerate fail-stop")
        layouts = checkpoint_restart_layouts(ctx, replicas)
        belief = ctx.belief(knows_slow=True, knows_links=True)
        if not belief.slow_gpus() and not belief.link_faults():
            # No straggler to adapt to: the job keeps its normal schedule.
            plan = build_plan(self.name, layouts, base_split(ctx))
            base_orders(plan, ctx)
            if len(replicas) < p.dp:
                plan.decisions.append(f"Fail-stop: checkpoint-restart on DP replicas {replicas}.")
            return plan
        plan = build_plan(self.name, layouts, split=True)
        if len(replicas) < p.dp:
            plan.decisions.append(f"Fail-stop: checkpoint-restart on DP replicas {replicas}.")
        timing = TimingModel(plan, belief, ctx.cost, blocking=ctx.blocking)

        initial: dict[int, int] = {}
        adapted: dict[int, int] = {}
        notes: dict[int, tuple[list[int], list[int], list[int], bool]] = {}
        for layout in layouts:
            route = plan.routes[layout.mbs[0]]
            mb0 = layout.mbs[0]
            t_f = [timing.duration(Op(F, mb0, s), wid) for s, wid in enumerate(route)]
            t_b = [timing.duration(Op(B, mb0, s), wid) for s, wid in enumerate(route)]
            comm = [timing.comm(route[s], route[s + 1]) for s in range(len(route) - 1)]
            head = plan.workers[route[0]]
            slots = ctx.cost.activation_slots(head.layers, head.tp, len(replicas))
            x = initial_warmup(len(route), slots, len(layout.mbs))
            violated = eq1_violations(x, t_f, t_b, comm)
            x2 = adapted_warmup(len(layout.mbs), t_f, t_b, comm) if violated else x
            # Detecting a slow link switches on the decoupled data plane (§5); Eq. 1 only
            # decides whether the warm-up quotas must be re-planned (§4.2).
            slots_of = [(plan.workers[w].gpus[0][0], plan.workers[w].gpus[0][1]) for w in route]
            slow_link = any(belief.link_fault(slots_of[s], slots_of[s + 1]) != (0.0, 1.0) for s in range(len(route) - 1))
            if slow_link or violated:
                plan.delegated_workers.update(route)
            notes[layout.pipeline] = (violated, x, x2, slow_link)
            for s, wid in enumerate(route):
                initial[wid], adapted[wid] = x[s], x2[s]

        rank = local_rank(plan)
        memory_slots = {
            wid: ctx.cost.activation_slots(w.layers, w.tp, len(replicas))
            for wid, w in plan.workers.items()
            if wid not in plan.delegated_workers
        }

        def schedule(quota: dict[int, int]) -> tuple[float, dict]:
            trial_timing = TimingModel(plan, belief, ctx.cost, blocking=ctx.blocking)
            policy = QuotaPriorityPolicy(quota, key=lambda op: (rank[op.mb], op.mb), memory_slots=memory_slots)
            sched = ListScheduler(plan, trial_timing, policy)
            sched.run()
            return max(sched.end.values()), dict(plan.orders)

        # Adaptra's analytical model decides whether the adapted warm-up pays off; with
        # few micro-batches the N - 2S clip can leave Algorithm 2 worse than Algorithm 1.
        best_quota, (makespan, orders) = initial, schedule(initial)
        if adapted != initial:
            alt = schedule(adapted)
            if alt[0] < makespan - 1e-9:
                best_quota, (makespan, orders) = adapted, alt
        plan.orders = orders
        for pipeline, (violated, x, x2, slow_link) in notes.items():
            if not violated:
                plane = "; slow link detected, decoupled data plane on" if slow_link else ""
                plan.decisions.append(f"Pipeline {pipeline}: Algorithm 1 warm-up forwards {x}{plane}.")
                continue
            used = x2 if best_quota is adapted else x
            plan.decisions.append(
                f"Pipeline {pipeline}: Eq. 1 violated on links {violated}; decoupled data plane on; "
                f"warm-up forwards {used} (Algorithm {'2' if best_quota is adapted else '1, Algorithm 2 predicted slower'})."
            )
        plan.meta["warmup"] = dict(best_quota)
        return plan
