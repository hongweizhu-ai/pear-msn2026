"""Matched online policies for the origin-aware E4 environment.

Every policy consumes only the exact, epoch-stamped decisions returned by the
environment's legal-action methods and the immutable observation returned by
``E4Environment.view``.  Job IDs are used only for equality and dictionary
lookup.  They never enter a score or a tie break; deterministic ties use the
environment-issued arrival sequence and structural integer indices.

The policies share one hierarchy.  At a boundary they first resolve all legal
whole-job placements, one exact Job at a time.  When no unplaced Job remains,
they choose one ready operation and one resource.  The runner must ask again
after applying a decision because every state mutation advances the epoch.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np

from .model import (
    DAGSpec,
    E4Environment,
    E4StateView,
    effective_operation_busy_slots,
    JobView,
    OperationDecision,
    PlacementDecision,
)
from .network_profile import transfer_occupied_slots
from .reference_load import capacity_allows


POLICY_FORMAT = "e4-matched-policy-v3"
MAPPING_SUPPORT_FORMAT = "pear-hierarchical-mapping-support-v1"
STRUCTURAL_FACTOR_SUPPORT_FORMAT = (
    "pear-hierarchical-structural-factor-support-v1")
STRUCTURAL_FACTOR_NAMES = (
    "placement-job",
    "operation-job",
    "operation-operation",
)
POLICY_NAMES = (
    "masked-random",
    "local-eft",
    "load-greedy",
    "pear-structural",
    "pear-hierarchical",
    "shortest-service-pear",
)
POLICY_DESCRIPTIONS = MappingProxyType({
    "masked-random": "hierarchically uniform legal-action baseline",
    "local-eft": "local-first whole-job placement with legal earliest-finish fallback",
    "load-greedy": "deadline-ordered least-loaded placement and execution with shared memory",
    "pear-structural": "deterministic deadline, critical-path, and fan-in coordinator",
    "pear-hierarchical": "deterministic structure-plus-load coordinator with shared memory",
    "shortest-service-pear": (
        "shortest predicted-service Job selector with the PEAR structure-plus-load lower"),
})

E4Decision = Union[PlacementDecision, OperationDecision]


class PolicyContractError(RuntimeError):
    """Raised when a supposedly legal policy observation is inconsistent."""


@dataclass(frozen=True)
class CandidateDiagnostic:
    """Serializable score explanation for one exact legal decision."""

    decision_kind: str
    job_id: str
    arrival_sequence: int
    execution_device: int
    operation_id: Optional[int]
    resource_id: Optional[int]
    priority_key: tuple[float, ...]
    score_components: tuple[tuple[str, float], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_kind": self.decision_kind,
            "job_id": self.job_id,
            "arrival_sequence": self.arrival_sequence,
            "execution_device": self.execution_device,
            "operation_id": self.operation_id,
            "resource_id": self.resource_id,
            "priority_key": list(self.priority_key),
            "score_components": dict(self.score_components),
        }


@dataclass(frozen=True)
class PolicyDiagnostics:
    """Decision-level audit record shared by all matched policies."""

    format: str
    policy: str
    coordinator: str
    time: int
    epoch: int
    stage: str
    legal_placement_count: int
    legal_operation_count: int
    selected_job_sequence: int
    rationale: str
    chosen: CandidateDiagnostic
    candidates: tuple[CandidateDiagnostic, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": self.format,
            "policy": self.policy,
            "coordinator": self.coordinator,
            "time": self.time,
            "epoch": self.epoch,
            "stage": self.stage,
            "legal_placement_count": self.legal_placement_count,
            "legal_operation_count": self.legal_operation_count,
            "selected_job_sequence": self.selected_job_sequence,
            "rationale": self.rationale,
            "chosen": self.chosen.to_dict(),
            "candidates": [item.to_dict() for item in self.candidates],
        }


@dataclass(frozen=True)
class PolicyDecision:
    """An exact executable decision and its observable-state explanation."""

    decision: E4Decision
    diagnostics: PolicyDiagnostics


@dataclass(frozen=True)
class StructuralMappingSupport:
    """The coordinator-fixed structure and its exact legal mapping support."""

    format: str
    policy: str
    stage: str
    job_id: str
    arrival_sequence: int
    operation_id: Optional[int]
    decisions: tuple[E4Decision, ...]
    anchor: E4Decision

    def __post_init__(self) -> None:
        if self.format != MAPPING_SUPPORT_FORMAT:
            raise ValueError("unsupported structural mapping support format")
        if self.policy != "pear-hierarchical":
            raise ValueError("mapping support requires pear-hierarchical")
        if self.stage not in {"placement", "operation"}:
            raise ValueError("mapping support stage must be placement or operation")
        if not self.decisions:
            raise ValueError("mapping support cannot be empty")
        if self.anchor not in self.decisions:
            raise ValueError("mapping anchor must belong to its support")
        for decision in self.decisions:
            if (decision.job_id != self.job_id
                    or decision.arrival_sequence != self.arrival_sequence):
                raise ValueError("mapping support cannot span multiple Jobs")
            if self.stage == "placement":
                if not isinstance(decision, PlacementDecision):
                    raise ValueError("placement support contains a non-placement")
            else:
                if (not isinstance(decision, OperationDecision)
                        or decision.operation_id != self.operation_id):
                    raise ValueError(
                        "operation support cannot span multiple operations")

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": self.format,
            "policy": self.policy,
            "stage": self.stage,
            "job_id": self.job_id,
            "arrival_sequence": self.arrival_sequence,
            "operation_id": self.operation_id,
            "support_size": len(self.decisions),
            "anchor": list(_stable_decision_key(self.anchor)),
        }


@dataclass(frozen=True)
class StructuralFactorSupport:
    """One-factor structural choices with S-conditioned representatives."""

    format: str
    policy: str
    factor: str
    stage: str
    group_keys: tuple[tuple[int, ...], ...]
    decisions: tuple[E4Decision, ...]
    anchor_group_key: tuple[int, ...]
    anchor: E4Decision

    def __post_init__(self) -> None:
        if self.format != STRUCTURAL_FACTOR_SUPPORT_FORMAT:
            raise ValueError("unsupported structural factor support format")
        if self.policy != "pear-hierarchical":
            raise ValueError("structural factor support requires pear-hierarchical")
        if self.factor not in STRUCTURAL_FACTOR_NAMES:
            raise ValueError("unsupported structural factor")
        expected_stage = (
            "placement" if self.factor == "placement-job" else "operation")
        if self.stage != expected_stage:
            raise ValueError("structural factor does not match its decision stage")
        if not isinstance(self.group_keys, tuple) or not self.group_keys:
            raise ValueError("structural factor group keys must be a non-empty tuple")
        if not isinstance(self.decisions, tuple) or not self.decisions:
            raise ValueError("structural factor decisions must be a non-empty tuple")
        if len(self.group_keys) != len(self.decisions):
            raise ValueError("factor groups and representative decisions must align")
        if any(
                not isinstance(key, tuple)
                or not key
                or any(type(value) is not int for value in key)
                for key in self.group_keys):
            raise ValueError("factor group keys must be non-empty integer tuples")
        if self.group_keys != tuple(sorted(self.group_keys)):
            raise ValueError("factor group keys must use canonical order")
        if len(set(self.group_keys)) != len(self.group_keys):
            raise ValueError("factor group keys must be unique")
        if self.anchor not in self.decisions:
            raise ValueError("factor anchor must be a representative decision")
        if any(decision.epoch != self.anchor.epoch for decision in self.decisions):
            raise ValueError("factor decisions must belong to one exact epoch")

        expected_keys: list[tuple[int, ...]] = []
        if self.factor == "placement-job":
            if any(not isinstance(item, PlacementDecision)
                   for item in self.decisions):
                raise ValueError("placement-job support contains a non-placement")
            expected_keys = [
                (item.arrival_sequence,) for item in self.decisions]
        elif self.factor == "operation-job":
            if any(not isinstance(item, OperationDecision)
                   for item in self.decisions):
                raise ValueError("operation-job support contains a non-operation")
            expected_keys = [
                (item.arrival_sequence,) for item in self.decisions]
        else:
            if any(not isinstance(item, OperationDecision)
                   for item in self.decisions):
                raise ValueError(
                    "operation-operation support contains a non-operation")
            if any(
                    item.job_id != self.anchor.job_id
                    or item.arrival_sequence != self.anchor.arrival_sequence
                    for item in self.decisions):
                raise ValueError(
                    "operation-operation support must fix the anchor Job")
            expected_keys = [
                (item.arrival_sequence, item.operation_id)
                for item in self.decisions]
        if tuple(expected_keys) != self.group_keys:
            raise ValueError(
                "factor group keys do not identify their representatives")
        expected_anchor_key = self.group_keys[self.decisions.index(self.anchor)]
        if self.anchor_group_key != expected_anchor_key:
            raise ValueError("factor anchor group does not identify the anchor")

    def to_dict(self) -> dict[str, Any]:
        fixed = self.factor == "operation-operation"
        return {
            "format": self.format,
            "policy": self.policy,
            "factor": self.factor,
            "stage": self.stage,
            "support_size": len(self.decisions),
            "fixed_job_id": self.anchor.job_id if fixed else None,
            "fixed_arrival_sequence": (
                self.anchor.arrival_sequence if fixed else None),
            "group_keys": [list(key) for key in self.group_keys],
            "anchor_group_key": list(self.anchor_group_key),
            "anchor": {
                "job_id": self.anchor.job_id,
                "decision_key": list(_stable_decision_key(self.anchor)),
            },
            "representatives": [{
                "group_key": list(key),
                "job_id": decision.job_id,
                "decision_key": list(_stable_decision_key(decision)),
            } for key, decision in zip(self.group_keys, self.decisions)],
        }


@dataclass(frozen=True)
class _Candidate:
    decision: E4Decision
    priority_key: tuple[float, ...]
    components: tuple[tuple[str, float], ...]

    def diagnostic(self) -> CandidateDiagnostic:
        operation = (
            self.decision.operation_id
            if isinstance(self.decision, OperationDecision) else None)
        resource = (
            self.decision.resource_id
            if isinstance(self.decision, OperationDecision) else None)
        return CandidateDiagnostic(
            decision_kind=(
                "placement"
                if isinstance(self.decision, PlacementDecision)
                else "operation"),
            job_id=self.decision.job_id,
            arrival_sequence=self.decision.arrival_sequence,
            execution_device=self.decision.execution_device,
            operation_id=operation,
            resource_id=resource,
            priority_key=self.priority_key,
            score_components=self.components,
        )


@dataclass(frozen=True)
class _Context:
    env: E4Environment
    view: E4StateView
    jobs: Mapping[str, JobView]
    placements: tuple[PlacementDecision, ...]
    operations: tuple[OperationDecision, ...]

    def job(self, decision: E4Decision) -> JobView:
        try:
            job = self.jobs[decision.job_id]
        except KeyError as exc:
            raise PolicyContractError("legal decision references an unobserved Job") from exc
        if job.arrival_sequence != decision.arrival_sequence:
            raise PolicyContractError("decision and Job arrival sequences disagree")
        return job


def _context(env: E4Environment) -> _Context:
    view = env.view()
    placements = tuple(env.legal_placements())
    operations = tuple(env.legal_operations())
    decisions: tuple[E4Decision, ...] = (*placements, *operations)
    if any(item.epoch != view.epoch for item in decisions):
        raise PolicyContractError("legal decision epoch does not match the observation")
    jobs = {job.job_id: job for job in view.jobs}
    if len(jobs) != len(view.jobs):
        raise PolicyContractError("policy observation contains duplicate Job IDs")
    return _Context(env, view, jobs, placements, operations)


def _group_by_sequence(
        decisions: Sequence[E4Decision]) -> tuple[tuple[E4Decision, ...], ...]:
    rows: dict[int, list[E4Decision]] = {}
    for decision in decisions:
        rows.setdefault(decision.arrival_sequence, []).append(decision)
    result: list[tuple[E4Decision, ...]] = []
    for sequence in sorted(rows):
        group = rows[sequence]
        if any(item.arrival_sequence != sequence for item in group):
            raise PolicyContractError("arrival-sequence grouping failed")
        first_id = group[0].job_id
        if any(item.job_id != first_id for item in group):
            raise PolicyContractError("one arrival sequence identifies multiple Jobs")
        result.append(tuple(sorted(group, key=_stable_decision_key)))
    return tuple(result)


def _stable_decision_key(decision: E4Decision) -> tuple[int, ...]:
    if isinstance(decision, PlacementDecision):
        return (decision.arrival_sequence, decision.execution_device)
    return (
        decision.arrival_sequence,
        decision.operation_id,
        decision.execution_device,
        decision.resource_id,
    )


def _component_tuple(**values: float) -> tuple[tuple[str, float], ...]:
    result = tuple((name, float(value)) for name, value in values.items())
    if any(not math.isfinite(value) for _, value in result):
        raise PolicyContractError("policy score component is not finite")
    return result


def _transfer_slots(bits: int, rate: float, latency_slots: int) -> int:
    try:
        return transfer_occupied_slots(bits, rate, latency_slots)
    except ValueError as exc:
        raise PolicyContractError(
            "legal remote placement has an invalid directed link") from exc


def _link_load(
        view: E4StateView, source: int, target: int,
        service_slots: int) -> tuple[float, float]:
    if source == target or service_slots == 0:
        return 0.0, 0.0
    busy = 1.0 if view.link_busy[source][target] else 0.0
    queued = float(view.link_queue_lengths[source][target])
    pressure = busy + queued
    wait_proxy = pressure * float(max(1, service_slots))
    return pressure, wait_proxy


def _device_load(view: E4StateView, device: int) -> tuple[float, float]:
    capacity = max(1, int(view.ready_queue_capacities[device]))
    ready_ratio = float(view.ready_queue_lengths[device]) / capacity
    resources = tuple(
        busy for busy, available in zip(
            view.compute_busy[device], view.resource_available[device])
        if available)
    busy_ratio = (
        sum(1 for value in resources if value) / len(resources)
        if resources else 0.0)
    return ready_ratio, float(busy_ratio)


def _memory_load(view: E4StateView, device: int) -> tuple[float, float]:
    capacity = view.memory_capacity[device]
    available = view.memory_available[device]
    if capacity <= 0.0 or not capacity_allows(capacity, available):
        raise PolicyContractError("execution device has invalid shared memory state")
    pressure = max(0.0, min(1.0, (capacity - available) / capacity))
    return pressure, pressure


def _device_operation_durations(
        context: _Context, job: JobView, dag: DAGSpec,
        device: int) -> tuple[float, ...]:
    durations = []
    for operation, row in enumerate(dag.operation_slots):
        options = [
            effective_operation_busy_slots(
                context.env.config,
                device=device,
                resource=resource,
                base_slots=base_slots,
                work_multiplier=job.work_multiplier(resource),
                memory_demand=dag.memory_demand[operation],
                memory_multiplier=job.memory_multiplier)
            for resource, base_slots in enumerate(row)
            if (base_slots is not None
                and context.view.resource_available[device][resource])]
        if not options:
            raise PolicyContractError(
                "legal placement lacks an available operation resource")
        durations.append(float(min(options)))
    return tuple(durations)


def _device_critical_ranks(
        context: _Context, job: JobView,
        dag: DAGSpec, device: int) -> tuple[float, ...]:
    durations = _device_operation_durations(context, job, dag, device)
    successors = dag.successors
    memo: dict[int, float] = {}

    def rank(operation: int) -> float:
        if operation not in memo:
            memo[operation] = durations[operation] + max(
                (rank(target) for target in successors[operation]),
                default=0.0)
        return memo[operation]

    return tuple(rank(operation) for operation in range(dag.n_operations))


def _device_critical_path(
        context: _Context, job: JobView,
        dag: DAGSpec, device: int) -> float:
    ranks = _device_critical_ranks(context, job, dag, device)
    return max((ranks[source] for source in dag.sources), default=0.0)


def _remaining_device_critical_path(
        context: _Context, job: JobView,
        dag: DAGSpec, device: int) -> float:
    completed = set(job.completed_operations)
    ranks = _device_critical_ranks(context, job, dag, device)
    candidates = set(job.ready_operations) | set(job.running_operations)
    if not candidates:
        candidates = set(range(dag.n_operations)) - completed
    return max((ranks[item] for item in candidates), default=0.0)


def _return_transfer_slots(context: _Context, job: JobView, device: int) -> int:
    if device == job.origin_device:
        return 0
    rate = context.view.link_rates[device][job.origin_device]
    latency = context.view.link_latency_slots[device][job.origin_device]
    return _transfer_slots(job.output_bits, rate, latency)


def _fanin_features(job: JobView, dag: DAGSpec, operation: int) -> tuple[int, int, int]:
    predecessors = dag.predecessors
    successors = dag.successors
    completed = set(job.completed_operations)
    operation_fanin = len(predecessors[operation])
    release_count = 0
    release_fanin = 0
    for target in successors[operation]:
        others = set(predecessors[target]) - {operation}
        if others.issubset(completed):
            release_count += 1
            release_fanin += len(predecessors[target])
    return operation_fanin, release_count, release_fanin


def _placement_energy(
        context: _Context, job: JobView, device: int,
        input_slots: int, return_slots: int) -> tuple[float, float, float, float]:
    config = context.env.config
    origin = job.origin_device
    compute_required = 0.0
    dag = context.env.dags[job.dag_id]
    for operation, row in enumerate(dag.operation_slots):
        options = [
            float(effective_operation_busy_slots(
                config, device=device, resource=resource,
                base_slots=base_slots,
                work_multiplier=job.work_multiplier(resource),
                memory_demand=dag.memory_demand[operation],
                memory_multiplier=job.memory_multiplier))
            * config.compute_energy_per_slot[device][resource]
            for resource, base_slots in enumerate(row)
            if (base_slots is not None
                and (config.resource_available or ())[device][resource])]
        compute_required += min(options)

    origin_required = 0.0
    execution_required = compute_required
    if device != origin:
        origin_required += input_slots * config.tx_energy_per_slot[origin][device]
        execution_required += input_slots * config.rx_energy_per_slot[origin][device]
        execution_required += return_slots * config.tx_energy_per_slot[device][origin]
        origin_required += return_slots * config.rx_energy_per_slot[device][origin]

    origin_available = context.view.battery[origin]
    execution_available = context.view.battery[device]
    if device == origin:
        origin_required += execution_required
        execution_required = 0.0
        execution_available = 0.0
    deficit = max(0.0, origin_required - origin_available)
    deficit += max(0.0, execution_required - execution_available)
    required = origin_required + execution_required
    reserve_ratio = (
        origin_required / max(origin_available, 1e-12)
        + execution_required / max(execution_available, 1e-12)
        if required > 0.0 else 0.0)
    return required, deficit, reserve_ratio, compute_required


def _load_placement_candidate(
        context: _Context, decision: PlacementDecision) -> _Candidate:
    job = context.job(decision)
    origin = job.origin_device
    device = decision.execution_device
    input_slots = (
        0 if origin == device else _transfer_slots(
            job.input_bits, context.view.link_rates[origin][device],
            context.view.link_latency_slots[origin][device]))
    return_slots = _return_transfer_slots(context, job, device)
    ready_ratio, busy_ratio = _device_load(context.view, device)
    memory_mean, memory_max = _memory_load(context.view, device)
    input_pressure, _ = _link_load(
        context.view, origin, device, input_slots)
    return_pressure, _ = _link_load(
        context.view, device, origin, return_slots)
    bottleneck = max(
        ready_ratio, busy_ratio, memory_max,
        input_pressure, return_pressure)
    total_pressure = (
        ready_ratio + busy_ratio + memory_mean
        + input_pressure + return_pressure)
    key = (
        bottleneck,
        total_pressure,
        float(input_slots + return_slots),
    )
    return _Candidate(
        decision,
        key,
        _component_tuple(
            ready_queue_ratio=ready_ratio,
            compute_busy_ratio=busy_ratio,
            memory_used_fraction_mean=memory_mean,
            memory_used_fraction_max=memory_max,
            input_link_pressure=input_pressure,
            return_link_pressure=return_pressure,
            bottleneck_pressure=bottleneck,
            total_pressure=total_pressure,
            transfer_slots=float(input_slots + return_slots),
        ),
    )


def _placement_candidate(
        context: _Context, decision: PlacementDecision,
        include_load: bool, include_energy: bool) -> _Candidate:
    job = context.job(decision)
    dag = context.env.dags[job.dag_id]
    origin = job.origin_device
    device = decision.execution_device
    input_slots = (
        0 if device == origin else _transfer_slots(
            job.input_bits, context.view.link_rates[origin][device],
            context.view.link_latency_slots[origin][device]))
    return_slots = _return_transfer_slots(context, job, device)
    critical_path = _device_critical_path(context, job, dag, device)
    base_latency = float(input_slots) + critical_path + float(return_slots)
    ready_ratio, compute_busy_ratio = _device_load(context.view, device)
    memory_used_mean, memory_used_max = _memory_load(context.view, device)
    input_pressure, input_wait = _link_load(
        context.view, origin, device, input_slots)
    return_pressure, return_wait = _link_load(
        context.view, device, origin, return_slots)
    compute_wait = (
        ready_ratio + compute_busy_ratio + memory_used_max) * critical_path
    load_wait = input_wait + return_wait + compute_wait if include_load else 0.0
    predicted_latency = base_latency + load_wait
    slack_before = float(job.absolute_deadline - context.view.time)
    slack_after = slack_before - predicted_latency
    lateness = max(0.0, -slack_after)
    required_energy, energy_deficit, energy_ratio, compute_energy = _placement_energy(
        context, job, device, input_slots, return_slots)
    if not include_energy:
        energy_deficit = 0.0
        energy_ratio = 0.0
    max_fanin = float(max((len(row) for row in dag.predecessors), default=0))
    available_rates = tuple(
        context.view.compute_rate[device][resource]
        for resource, available in enumerate(
            context.view.resource_available[device]) if available)
    memory_bandwidth = (
        0.0 if context.view.memory_bandwidth is None
        else context.view.memory_bandwidth[device])

    if include_load:
        fused_score = (
            predicted_latency
            + 2.0 * (ready_ratio + compute_busy_ratio + memory_used_mean)
            + memory_used_max
            + input_pressure + return_pressure
            + 2.0 * energy_ratio)
        key = (
            1.0 if energy_deficit > 1e-12 else 0.0,
            lateness,
            fused_score,
            -max_fanin,
        )
    else:
        fused_score = base_latency - 0.25 * max_fanin
        key = (lateness, fused_score, -max_fanin)
    components = _component_tuple(
        slack_before=slack_before,
        slack_after=slack_after,
        deadline_lateness=lateness,
        input_slots=float(input_slots),
        critical_path_slots=critical_path,
        return_slots=float(return_slots),
        base_latency=base_latency,
        ready_queue_ratio=ready_ratio if include_load else 0.0,
        compute_busy_ratio=compute_busy_ratio if include_load else 0.0,
        memory_used_fraction_mean=memory_used_mean if include_load else 0.0,
        memory_used_fraction_max=memory_used_max if include_load else 0.0,
        input_link_pressure=input_pressure if include_load else 0.0,
        return_link_pressure=return_pressure if include_load else 0.0,
        load_wait_proxy=load_wait,
        predicted_latency=predicted_latency,
        estimated_required_energy=required_energy if include_energy else 0.0,
        estimated_compute_energy=compute_energy if include_energy else 0.0,
        energy_deficit=energy_deficit,
        energy_reserve_ratio=energy_ratio,
        compute_rate_mean=(
            sum(available_rates) / len(available_rates)),
        compute_rate_max=max(available_rates),
        available_resource_fraction=(
            len(available_rates) / len(context.view.compute_rate[device])),
        memory_bandwidth=memory_bandwidth,
        max_fanin=max_fanin,
        coordinator_score=fused_score,
    )
    return _Candidate(decision, tuple(float(value) for value in key), components)


def _operation_candidate(
        context: _Context, decision: OperationDecision,
        include_load: bool, structural: bool) -> _Candidate:
    job = context.job(decision)
    dag = context.env.dags[job.dag_id]
    ranks = _device_critical_ranks(
        context, job, dag, decision.execution_device)
    row = dag.operation_slots[decision.operation_id]
    minimum_duration = min(
        effective_operation_busy_slots(
            context.env.config,
            device=decision.execution_device,
            resource=resource,
            base_slots=base_slots,
            work_multiplier=job.work_multiplier(resource),
            memory_demand=dag.memory_demand[decision.operation_id],
            memory_multiplier=job.memory_multiplier)
        for resource, base_slots in enumerate(row)
        if (base_slots is not None
            and context.view.resource_available[
                decision.execution_device][resource]))
    downstream = ranks[decision.operation_id] - minimum_duration
    return_slots = _return_transfer_slots(
        context, job, decision.execution_device)
    predicted_latency = float(decision.busy_slots) + downstream + return_slots
    slack_before = float(job.absolute_deadline - context.view.time)
    slack_after = slack_before - predicted_latency
    lateness = max(0.0, -slack_after)
    fanin, release_count, release_fanin = _fanin_features(
        job, dag, decision.operation_id)
    ready_ratio, compute_busy_ratio = _device_load(
        context.view, decision.execution_device)
    memory_used_mean, memory_used_max = _memory_load(
        context.view, decision.execution_device)
    memory_capacity = context.view.memory_capacity[decision.execution_device]
    projected_memory_ratio = min(
        1.0,
        (memory_capacity
         - context.view.memory_available[decision.execution_device]
         + decision.memory_demand) / memory_capacity)
    projected_busy_ratio = min(
        1.0,
        compute_busy_ratio + 1.0 / max(
            1, sum(context.view.resource_available[
                decision.execution_device])))
    return_pressure, return_wait = _link_load(
        context.view, decision.execution_device, job.origin_device,
        return_slots)
    energy_cost = (
        float(decision.busy_slots)
        * context.env.config.compute_energy_per_slot[
            decision.execution_device][decision.resource_id])
    battery = context.view.battery[decision.execution_device]
    energy_ratio = energy_cost / max(battery, 1e-12)
    load_penalty = (
        ready_ratio + projected_busy_ratio + return_pressure
        + memory_used_mean + memory_used_max + projected_memory_ratio
        + return_wait / max(1.0, predicted_latency) + energy_ratio
        if include_load else 0.0)

    if structural:
        structural_score = (
            float(decision.busy_slots)
            - ranks[decision.operation_id]
            - 0.5 * float(release_fanin)
            - 0.25 * float(release_count)
            - 0.1 * float(fanin))
    else:
        structural_score = float(decision.busy_slots)
    coordinator_score = structural_score + 2.0 * load_penalty
    if structural:
        # Absolute slack selects the Job in _job_risk_key.  Within that Job,
        # dispatch its critical/fan-in work before an easier non-critical arm.
        key = (
            coordinator_score,
            lateness,
            -ranks[decision.operation_id],
            -float(release_fanin),
            float(decision.busy_slots),
        )
    else:
        key = (
            lateness,
            coordinator_score,
            0.0,
            0.0,
            float(decision.busy_slots),
        )
    components = _component_tuple(
        slack_before=slack_before,
        slack_after=slack_after,
        deadline_lateness=lateness,
        operation_busy_slots=float(decision.busy_slots),
        downstream_critical_path=downstream,
        operation_upward_rank=ranks[decision.operation_id],
        return_slots=float(return_slots),
        operation_fanin=float(fanin),
        join_release_count=float(release_count),
        join_release_fanin=float(release_fanin),
        ready_queue_ratio=ready_ratio if include_load else 0.0,
        compute_busy_ratio=compute_busy_ratio if include_load else 0.0,
        projected_compute_busy_ratio=projected_busy_ratio if include_load else 0.0,
        memory_used_fraction_mean=memory_used_mean if include_load else 0.0,
        memory_used_fraction_max=memory_used_max if include_load else 0.0,
        projected_selected_memory_ratio=(
            projected_memory_ratio if include_load else 0.0),
        return_link_pressure=return_pressure if include_load else 0.0,
        energy_cost=energy_cost if include_load else 0.0,
        energy_reserve_ratio=energy_ratio if include_load else 0.0,
        load_penalty=load_penalty,
        predicted_latency=predicted_latency,
        structural_score=structural_score,
        coordinator_score=coordinator_score,
    )
    return _Candidate(decision, tuple(float(value) for value in key), components)


def _job_risk_key(
        context: _Context, group: Sequence[E4Decision],
        include_load: bool) -> tuple[float, int, int]:
    job = context.job(group[0])
    dag = context.env.dags[job.dag_id]
    predicted_latencies: list[float] = []
    devices = sorted({item.execution_device for item in group})
    for device in devices:
        remaining = (
            _device_critical_path(context, job, dag, device)
            if job.execution_device is None else
            _remaining_device_critical_path(context, job, dag, device))
        input_slots = (
            0 if job.execution_device is not None or device == job.origin_device
            else _transfer_slots(
                job.input_bits,
                context.view.link_rates[job.origin_device][device],
                context.view.link_latency_slots[job.origin_device][device]))
        return_slots = _return_transfer_slots(context, job, device)
        load_wait = 0.0
        if include_load:
            ready_ratio, busy_ratio = _device_load(context.view, device)
            memory_mean, memory_max = _memory_load(context.view, device)
            _, input_wait = _link_load(
                context.view, job.origin_device, device, input_slots)
            _, return_wait = _link_load(
                context.view, device, job.origin_device, return_slots)
            load_wait = ((ready_ratio + busy_ratio + memory_mean + memory_max) * remaining
                         + input_wait + return_wait)
        predicted_latencies.append(
            float(input_slots) + remaining + return_slots + load_wait)
    if not predicted_latencies:
        raise PolicyContractError("legal Job group has no execution device")
    projected_slack = float(
        job.absolute_deadline - context.view.time - min(predicted_latencies))
    return projected_slack, job.absolute_deadline, job.arrival_sequence


def _candidate_tie_key(candidate: _Candidate) -> tuple[float, ...]:
    return (*candidate.priority_key,
            *(float(value) for value in _stable_decision_key(candidate.decision)))


def _diagnostic_candidates(
        candidates: Sequence[_Candidate]) -> tuple[CandidateDiagnostic, ...]:
    ordered = sorted(candidates, key=lambda item: _stable_decision_key(item.decision))
    return tuple(item.diagnostic() for item in ordered)


def _result(
        policy: str, context: _Context, stage: str, chosen: _Candidate,
        candidates: Sequence[_Candidate], rationale: str,
        coordinator: str) -> PolicyDecision:
    diagnostics = PolicyDiagnostics(
        format=POLICY_FORMAT,
        policy=policy,
        coordinator=coordinator,
        time=context.view.time,
        epoch=context.view.epoch,
        stage=stage,
        legal_placement_count=len(context.placements),
        legal_operation_count=len(context.operations),
        selected_job_sequence=chosen.decision.arrival_sequence,
        rationale=rationale,
        chosen=chosen.diagnostic(),
        candidates=_diagnostic_candidates(candidates),
    )
    return PolicyDecision(chosen.decision, diagnostics)


class E4Policy:
    """Base interface for one-step exact E4 policies."""

    name: str
    coordinator: str

    def select(self, env: E4Environment) -> Optional[PolicyDecision]:
        raise NotImplementedError

    def action(self, env: E4Environment) -> Optional[E4Decision]:
        """Compatibility helper returning only the executable decision."""
        selected = self.select(env)
        return None if selected is None else selected.decision


class MaskedRandomPolicy(E4Policy):
    """Hierarchically uniform policy with RNG state isolated from the environment."""

    name = "masked-random"
    coordinator = "stochastic legal-action baseline"

    def __init__(self, policy_seed: int = 0) -> None:
        self.policy_seed = int(policy_seed)
        self._rng = np.random.default_rng(np.random.SeedSequence(self.policy_seed))

    def rng_state(self) -> dict[str, Any]:
        return copy.deepcopy(self._rng.bit_generator.state)

    def restore_rng_state(self, state: Mapping[str, Any]) -> None:
        self._rng.bit_generator.state = copy.deepcopy(dict(state))

    def select(self, env: E4Environment) -> Optional[PolicyDecision]:
        context = _context(env)
        legal: Sequence[E4Decision]
        stage: str
        if context.placements:
            legal = context.placements
            stage = "placement"
        elif context.operations:
            legal = context.operations
            stage = "operation"
        else:
            return None

        job_groups = _group_by_sequence(legal)
        job_index = int(self._rng.integers(0, len(job_groups)))
        job_group = job_groups[job_index]
        if stage == "placement":
            action_index = int(self._rng.integers(0, len(job_group)))
            decision = job_group[action_index]
        else:
            operation_rows: dict[int, list[E4Decision]] = {}
            for item in job_group:
                operation_rows.setdefault(item.operation_id, []).append(item)
            operation_ids = tuple(sorted(operation_rows))
            operation = operation_ids[int(self._rng.integers(0, len(operation_ids)))]
            resources = tuple(sorted(
                operation_rows[operation], key=_stable_decision_key))
            decision = resources[int(self._rng.integers(0, len(resources)))]

        candidates = tuple(_Candidate(
            item,
            (0.0,),
            _component_tuple(
                hierarchical_uniform=1.0,
                selected_job_draw=1.0 if item.arrival_sequence ==
                decision.arrival_sequence else 0.0,
                selected_action_draw=1.0 if item == decision else 0.0,
            ),
        ) for item in legal)
        chosen = next(item for item in candidates if item.decision == decision)
        return _result(
            self.name, context, stage, chosen, candidates,
            "uniform Job draw followed by a uniform legal device or operation/resource draw",
            self.coordinator)


class LocalEFTPolicy(E4Policy):
    """Prefer local placement and fall back to legal EFT placement."""

    name = "local-eft"
    coordinator = "deterministic local EFT baseline"

    def select(self, env: E4Environment) -> Optional[PolicyDecision]:
        context = _context(env)
        if context.placements:
            groups = _group_by_sequence(context.placements)
            group = min(groups, key=lambda row: (
                row[0].absolute_deadline,
                row[0].arrival_sequence,
            ))
            local = tuple(item for item in group
                          if item.execution_device == item.origin_device)
            if not local:
                candidates = tuple(_placement_candidate(
                    context, item, include_load=False, include_energy=False)
                    for item in group)
                chosen = min(candidates, key=_candidate_tie_key)
                return _result(
                    self.name, context, "placement", chosen, candidates,
                    "no local action is legal; earliest-deadline Job uses minimum structural EFT",
                    self.coordinator)
            decision = local[0]
            candidates = tuple(_Candidate(
                item,
                (float(item.absolute_deadline - context.view.time),),
                _component_tuple(
                    absolute_slack=float(item.absolute_deadline - context.view.time),
                    local_only=1.0,
                ),
            ) for item in local)
            chosen = next(item for item in candidates if item.decision == decision)
            return _result(
                self.name, context, "placement", chosen, candidates,
                "earliest absolute deadline Job placed on its immutable origin",
                self.coordinator)

        if not context.operations:
            return None
        groups = _group_by_sequence(context.operations)
        group = min(groups, key=lambda row: (
            row[0].absolute_deadline,
            row[0].arrival_sequence,
        ))
        candidates = tuple(_operation_candidate(
            context, item, include_load=False, structural=False) for item in group)
        chosen = min(candidates, key=_candidate_tie_key)
        return _result(
            self.name, context, "operation", chosen, candidates,
            "earliest-deadline Job followed by the legal resource with minimum online finish time",
            self.coordinator)


class LoadGreedyPolicy(E4Policy):
    """Route the earliest-deadline Job to the least loaded legal destination."""

    name = "load-greedy"
    coordinator = "deterministic load-only baseline"

    def _placement(self, context: _Context) -> PolicyDecision:
        groups = _group_by_sequence(context.placements)
        group = min(groups, key=lambda row: (
            row[0].absolute_deadline,
            row[0].arrival_sequence,
        ))
        candidates = tuple(
            _load_placement_candidate(context, item) for item in group)
        chosen = min(candidates, key=_candidate_tie_key)
        return _result(
            self.name, context, "placement", chosen, candidates,
            "earliest-deadline Job followed by minimum observable bottleneck load",
            self.coordinator)

    def select(self, env: E4Environment) -> Optional[PolicyDecision]:
        context = _context(env)
        if context.placements:
            return self._placement(context)
        if not context.operations:
            return None
        groups = _group_by_sequence(context.operations)
        group = min(groups, key=lambda row: (
            row[0].absolute_deadline,
            row[0].arrival_sequence,
        ))
        candidates = tuple(_operation_candidate(
            context, item, include_load=True, structural=False) for item in group)
        chosen = min(candidates, key=_candidate_tie_key)
        return _result(
            self.name, context, "operation", chosen, candidates,
            "earliest-deadline Job followed by minimum duration and current load penalty",
            self.coordinator)


class _PearCoordinator(E4Policy):
    include_load: bool
    job_selector_rationale = "minimum projected absolute slack Job"

    def _job_group(
            self, context: _Context,
            groups: Sequence[Sequence[E4Decision]]) -> Sequence[E4Decision]:
        return min(groups, key=lambda row: _job_risk_key(
            context, row, include_load=self.include_load))

    def select(self, env: E4Environment) -> Optional[PolicyDecision]:
        context = _context(env)
        if context.placements:
            groups = _group_by_sequence(context.placements)
            analyses = {
                group[0].arrival_sequence: tuple(_placement_candidate(
                    context, item, include_load=self.include_load,
                    include_energy=self.include_load) for item in group)
                for group in groups
            }
            group = self._job_group(context, groups)
            candidates = analyses[group[0].arrival_sequence]
            chosen = min(candidates, key=_candidate_tie_key)
            rationale = (
                f"{self.job_selector_rationale} followed by structure, current load, "
                "shared memory, bidirectional link, and energy-aware whole-job placement"
                if self.include_load else
                f"{self.job_selector_rationale} followed by structural latency placement"
            )
            return _result(
                self.name, context, "placement", chosen, candidates,
                rationale, self.coordinator)

        if not context.operations:
            return None
        groups = _group_by_sequence(context.operations)
        group = self._job_group(context, groups)
        candidates = tuple(_operation_candidate(
            context, item, include_load=self.include_load,
            structural=True) for item in group)
        chosen = min(candidates, key=_candidate_tie_key)
        rationale = (
                f"{self.job_selector_rationale} followed by fused critical-path, fan-in, "
                "queue, resource, shared-memory, return-link, and energy score"
                if self.include_load else
                f"{self.job_selector_rationale} followed by critical-path and fan-in score"
        )
        return _result(
            self.name, context, "operation", chosen, candidates,
            rationale, self.coordinator)


class PearStructuralPolicy(_PearCoordinator):
    """Structural-only deterministic comparator without load-balancing terms."""

    name = "pear-structural"
    coordinator = "deterministic structural-only coordinator"
    include_load = False


class PearHierarchicalPolicy(_PearCoordinator):
    """Main deterministic coordinator combining structure and observable load."""

    name = "pear-hierarchical"
    coordinator = "deterministic structure-plus-load coordinator"
    include_load = True

    def select_mapping_support(
            self, env: E4Environment) -> Optional[StructuralMappingSupport]:
        """Fix structure as S-Only does, leaving only mapping learnable."""
        selected = self.select(env)
        if selected is None:
            return None
        context = _context(env)
        anchor = selected.decision
        if isinstance(anchor, PlacementDecision):
            decisions = tuple(sorted((
                item for item in context.placements
                if (item.job_id == anchor.job_id
                    and item.arrival_sequence == anchor.arrival_sequence)
            ), key=_stable_decision_key))
            stage = "placement"
            operation_id = None
        else:
            decisions = tuple(sorted((
                item for item in context.operations
                if (item.job_id == anchor.job_id
                    and item.arrival_sequence == anchor.arrival_sequence
                    and item.operation_id == anchor.operation_id)
            ), key=_stable_decision_key))
            stage = "operation"
            operation_id = anchor.operation_id
        return StructuralMappingSupport(
            format=MAPPING_SUPPORT_FORMAT,
            policy=self.name,
            stage=stage,
            job_id=anchor.job_id,
            arrival_sequence=anchor.arrival_sequence,
            operation_id=operation_id,
            decisions=decisions,
            anchor=anchor,
        )

    def select_structural_factor_supports(
            self, env: E4Environment
    ) -> Optional[tuple[StructuralFactorSupport, ...]]:
        """Expose one structural factor while S chooses every lower factor."""
        selected = self.select(env)
        if selected is None:
            return None
        context = _context(env)
        anchor = selected.decision
        if isinstance(anchor, PlacementDecision):
            representatives: list[PlacementDecision] = []
            for group in _group_by_sequence(context.placements):
                candidates = tuple(_placement_candidate(
                    context, item, include_load=True, include_energy=True)
                    for item in group)
                representatives.append(
                    min(candidates, key=_candidate_tie_key).decision)
            decisions = tuple(sorted(
                representatives, key=_stable_decision_key))
            keys = tuple(
                (item.arrival_sequence,) for item in decisions)
            return (StructuralFactorSupport(
                format=STRUCTURAL_FACTOR_SUPPORT_FORMAT,
                policy=self.name,
                factor="placement-job",
                stage="placement",
                group_keys=keys,
                decisions=decisions,
                anchor_group_key=(anchor.arrival_sequence,),
                anchor=anchor,
            ),)

        job_representatives: list[OperationDecision] = []
        anchor_group: Optional[tuple[E4Decision, ...]] = None
        for group in _group_by_sequence(context.operations):
            candidates = tuple(_operation_candidate(
                context, item, include_load=True, structural=True)
                for item in group)
            job_representatives.append(
                min(candidates, key=_candidate_tie_key).decision)
            if (group[0].job_id == anchor.job_id
                    and group[0].arrival_sequence == anchor.arrival_sequence):
                anchor_group = group
        if anchor_group is None:
            raise PolicyContractError("selected operation Job has no legal group")
        job_decisions = tuple(sorted(
            job_representatives, key=_stable_decision_key))
        job_keys = tuple(
            (item.arrival_sequence,) for item in job_decisions)
        job_support = StructuralFactorSupport(
            format=STRUCTURAL_FACTOR_SUPPORT_FORMAT,
            policy=self.name,
            factor="operation-job",
            stage="operation",
            group_keys=job_keys,
            decisions=job_decisions,
            anchor_group_key=(anchor.arrival_sequence,),
            anchor=anchor,
        )

        operation_rows: dict[int, list[OperationDecision]] = {}
        for item in anchor_group:
            if not isinstance(item, OperationDecision):
                raise PolicyContractError(
                    "operation Job group contains a non-operation")
            operation_rows.setdefault(item.operation_id, []).append(item)
        operation_representatives: list[OperationDecision] = []
        for operation_id in sorted(operation_rows):
            candidates = tuple(_operation_candidate(
                context, item, include_load=True, structural=True)
                for item in operation_rows[operation_id])
            operation_representatives.append(
                min(candidates, key=_candidate_tie_key).decision)
        operation_decisions = tuple(operation_representatives)
        operation_keys = tuple(
            (item.arrival_sequence, item.operation_id)
            for item in operation_decisions)
        operation_support = StructuralFactorSupport(
            format=STRUCTURAL_FACTOR_SUPPORT_FORMAT,
            policy=self.name,
            factor="operation-operation",
            stage="operation",
            group_keys=operation_keys,
            decisions=operation_decisions,
            anchor_group_key=(anchor.arrival_sequence, anchor.operation_id),
            anchor=anchor,
        )
        return job_support, operation_support


class ShortestServicePearPolicy(PearHierarchicalPolicy):
    """Shortest predicted Job service with the PEAR structure-plus-load lower."""

    name = "shortest-service-pear"
    coordinator = "shortest-service Job selector with PEAR lower coordinator"
    job_selector_rationale = "minimum predicted-service Job"

    def _job_group(
            self, context: _Context,
            groups: Sequence[Sequence[E4Decision]]) -> Sequence[E4Decision]:
        def key(group: Sequence[E4Decision]) -> tuple[float, float, float]:
            projected_slack, deadline, sequence = _job_risk_key(
                context, group, include_load=True)
            absolute_slack = float(deadline - context.view.time)
            predicted_service = absolute_slack - float(projected_slack)
            return predicted_service, float(deadline), float(sequence)

        return min(groups, key=key)


POLICY_REGISTRY = MappingProxyType({
    "masked-random": MaskedRandomPolicy,
    "local-eft": LocalEFTPolicy,
    "load-greedy": LoadGreedyPolicy,
    "pear-structural": PearStructuralPolicy,
    "pear-hierarchical": PearHierarchicalPolicy,
    "shortest-service-pear": ShortestServicePearPolicy,
})


def make_policy(name: str, policy_seed: int = 0) -> E4Policy:
    """Construct a named policy; only masked-random consumes ``policy_seed``."""
    normalized = str(name).strip().lower()
    try:
        policy_type = POLICY_REGISTRY[normalized]
    except KeyError as exc:
        raise ValueError(
            f"unknown E4 policy {name!r}; expected one of {POLICY_NAMES}") from exc
    if normalized == "masked-random":
        return policy_type(policy_seed=policy_seed)
    return policy_type()


__all__ = [
    "CandidateDiagnostic",
    "E4Decision",
    "E4Policy",
    "LoadGreedyPolicy",
    "LocalEFTPolicy",
    "MaskedRandomPolicy",
    "MAPPING_SUPPORT_FORMAT",
    "POLICY_DESCRIPTIONS",
    "POLICY_FORMAT",
    "POLICY_NAMES",
    "POLICY_REGISTRY",
    "PearHierarchicalPolicy",
    "PearStructuralPolicy",
    "ShortestServicePearPolicy",
    "PolicyContractError",
    "PolicyDecision",
    "PolicyDiagnostics",
    "StructuralMappingSupport",
    "STRUCTURAL_FACTOR_NAMES",
    "STRUCTURAL_FACTOR_SUPPORT_FORMAT",
    "StructuralFactorSupport",
    "make_policy",
]
