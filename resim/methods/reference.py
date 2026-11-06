"""Reference points: the fault-free job and the unmitigated (Megatron default) job."""

from __future__ import annotations

from ..plan import Plan
from .base import (
    Context,
    Method,
    base_orders,
    base_split,
    build_plan,
    checkpoint_restart_layouts,
    surviving_replicas,
)


class FaultFree(Method):
    name = "fault_free"
    label = "Fault-free"
    summary = "The same job on a healthy cluster, with the shared healthy plan every method starts from."
    knowledge = "n/a (no failures)"
    healthy_truth = True

    def plan(self, ctx: Context) -> Plan:
        p = ctx.scenario.parallel
        plan = build_plan(self.name, checkpoint_restart_layouts(ctx, list(range(p.dp))), base_split(ctx))
        base_orders(plan, ctx)
        return plan


class NoMitigation(Method):
    name = "no_mitigation"
    label = "No mitigation"
    summary = (
        "Megatron's default: fail-slow devices simply run slower; a fail-stop triggers "
        "checkpoint-restart on the DP replicas whose GPUs are all healthy."
    )
    knowledge = "none"

    def plan(self, ctx: Context) -> Plan:
        p = ctx.scenario.parallel
        replicas = surviving_replicas(ctx)
        if not replicas:
            return Plan.infeasible(self.name, "every DP replica lost a GPU; there is no healthy replica to restart on")
        plan = build_plan(self.name, checkpoint_restart_layouts(ctx, replicas), base_split(ctx))
        base_orders(plan, ctx)
        if len(replicas) < p.dp:
            plan.decisions.append(
                f"Fail-stop: restart from checkpoint on DP replicas {replicas} "
                f"({len(replicas)}/{p.dp}), keeping the global batch."
            )
        return plan
