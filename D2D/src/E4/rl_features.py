"""Identity-safe numeric features for E4 reinforcement-learning baselines.

The model input deliberately excludes opaque ``job_id`` values, hashes,
arrival-sequence numbers, and raw device identifiers.  Exact decisions remain
in :mod:`src.E4.rl_adapter` only long enough to execute the selected candidate.
Packed states retain only stage/group metadata and an opaque candidate digest
for replay auditing; none of that metadata enters a neural-network tensor.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Iterable, Sequence

import numpy as np
import torch
from torch import Tensor

from .model import (
    DAGSpec,
    E4Environment,
    E4StateView,
    JobPhase,
    JobView,
    OperationDecision,
    PlacementDecision,
    effective_memory_demand,
)
from .network_profile import transfer_occupied_slots
from .rl_adapter import RLContractError, RLObservation, RLStage
from .reference_load import capacity_allows


E4_RL_FEATURE_FORMAT = "e4-identity-safe-candidate-features-v5"


STATE_FEATURE_NAMES = (
    "stage_placement",
    "stage_operation",
    "stage_advance",
    "stage_closed",
    "time_log1p",
    "eta",
    "lambda_total_over_reference",
    "lambda_mean_over_reference",
    "lambda_max_over_reference",
    "lambda_std_over_reference",
    "offered_log1p",
    "admitted_log1p",
    "rejected_log1p",
    "completed_log1p",
    "violated_log1p",
    "pending_log1p",
    "completion_fraction_admitted",
    "violation_fraction_admitted",
    "live_unplaced_fraction",
    "live_transfer_fraction",
    "live_ready_fraction",
    "live_running_fraction",
    "ready_queue_ratio_mean",
    "ready_queue_ratio_max",
    "compute_busy_fraction_mean",
    "compute_busy_fraction_max",
    "memory_used_fraction_mean",
    "memory_used_fraction_max",
    "memory_blocked_ready_fraction",
    "link_busy_fraction",
    "link_queue_log1p_mean",
    "link_queue_log1p_max",
    "battery_log1p_mean",
    "battery_log1p_min",
    "spent_energy_log1p_mean",
    "live_slack_signed_log1p_min",
    "live_slack_signed_log1p_mean",
    "live_slack_signed_log1p_max",
    "live_ready_operations_log1p_mean",
    "live_running_operations_log1p_mean",
    "live_completed_operations_log1p_mean",
    "live_total_work_log1p_mean",
    "live_remaining_work_log1p_mean",
    "live_critical_path_log1p_mean",
    "live_remaining_critical_path_log1p_mean",
    "live_cpu_work_multiplier_log_mean",
    "live_gpu_work_multiplier_log_mean",
    "live_memory_multiplier_log_mean",
    "compute_rate_log1p_mean",
    "compute_rate_log1p_max",
    "resource_available_fraction",
    "compute_energy_per_slot_log1p_mean",
    "memory_capacity_log1p_mean",
    "memory_capacity_log1p_min",
    "memory_bandwidth_enabled",
    "memory_bandwidth_log1p_mean",
    "memory_bandwidth_log1p_min",
    "battery_capacity_log1p_mean",
    "energy_arrival_per_slot_log1p_mean",
)


CANDIDATE_FEATURE_NAMES = (
    "stage_placement",
    "stage_operation",
    "local_execution",
    "job_age_log1p",
    "job_slack_signed_log1p",
    "job_deadline_budget_log1p",
    "job_input_bits_log1p",
    "job_output_bits_log1p",
    "job_cpu_work_multiplier_log",
    "job_gpu_work_multiplier_log",
    "job_memory_multiplier_log",
    "job_phase_unplaced",
    "job_phase_transfer",
    "job_phase_ready",
    "job_phase_running",
    "job_ready_operations_log1p",
    "job_running_operations_log1p",
    "job_completed_operations_log1p",
    "origin_lambda_over_reference",
    "target_lambda_over_reference",
    "target_ready_queue_ratio",
    "target_compute_busy_fraction",
    "target_memory_used_fraction_mean",
    "target_memory_used_fraction_max",
    "job_peak_memory_demand_over_target_capacity",
    "target_battery_log1p",
    "target_spent_energy_log1p",
    "input_link_local",
    "input_link_rate_log1p",
    "input_link_latency_slots_log1p",
    "input_link_busy",
    "input_link_queue_log1p",
    "input_transfer_slots_log1p",
    "return_link_local",
    "return_link_rate_log1p",
    "return_link_latency_slots_log1p",
    "return_link_busy",
    "return_link_queue_log1p",
    "return_transfer_slots_log1p",
    "operation_busy_slots_log1p",
    "operation_memory_demand_log1p",
    "selected_memory_headroom_fraction",
    "selected_compute_energy_log1p",
    "resource_count_log1p",
    "slack_per_busy_slot_signed_log1p",
    "job_total_work_log1p",
    "job_remaining_work_log1p",
    "job_critical_path_log1p",
    "job_remaining_critical_path_log1p",
    "job_completed_fraction",
    "dag_operation_count_log1p",
    "dag_max_fanin_log1p",
    "operation_min_slots_log1p",
    "operation_mean_slots_log1p",
    "operation_max_slots_log1p",
    "selected_duration_over_operation_min",
    "operation_upward_rank_log1p",
    "operation_downstream_rank_log1p",
    "operation_predecessor_count_log1p",
    "operation_successor_count_log1p",
    "operation_is_source",
    "operation_is_sink",
    "operation_resource_support_count_log1p",
    "operation_resource_support_fraction",
    "target_resource_available_fraction",
    "selected_resource_available",
    "selected_compute_rate_log1p",
    "target_compute_rate_log1p_mean",
    "target_compute_energy_per_slot_log1p_mean",
    "selected_compute_energy_per_slot_log1p",
    "target_memory_capacity_log1p",
    "target_memory_bandwidth_enabled",
    "target_memory_bandwidth_log1p",
    "target_battery_capacity_log1p",
    "target_energy_arrival_per_slot_log1p",
    "target_cpu_resource_available",
    "target_gpu_resource_available",
    "target_cpu_compute_rate_log1p",
    "target_gpu_compute_rate_log1p",
    "target_cpu_compute_energy_per_slot_log1p",
    "target_gpu_compute_energy_per_slot_log1p",
)


STATE_FEATURE_DIM = len(STATE_FEATURE_NAMES)
CANDIDATE_FEATURE_DIM = len(CANDIDATE_FEATURE_NAMES)
E4_RL_FEATURE_SCHEMA_SHA256 = hashlib.sha256(json.dumps(
    {
        "format": E4_RL_FEATURE_FORMAT,
        "state": STATE_FEATURE_NAMES,
        "candidate": CANDIDATE_FEATURE_NAMES,
    },
    sort_keys=True,
    separators=(",", ":"),
    ensure_ascii=True,
).encode("ascii")).hexdigest()


@dataclass(frozen=True)
class OperationStructuralProfile:
    """Precomputed observable DAG facts for one operation."""

    minimum_slots: float
    mean_slots: float
    maximum_slots: float
    upward_rank: float
    predecessor_count: int
    successor_count: int
    successors: tuple[int, ...]
    source: bool
    sink: bool
    resource_support_count: int
    supported_resources: tuple[int, ...]
    resource_slots: tuple[float | None, ...]
    memory_demand: float


@dataclass(frozen=True)
class DAGStructuralProfile:
    """Immutable numeric profile keyed internally by the declared DAG name."""

    dag_id: str
    n_operations: int
    n_resources: int
    total_minimum_work: float
    critical_path: float
    max_fanin: int
    sources: tuple[int, ...]
    operations: tuple[OperationStructuralProfile, ...]


@dataclass(frozen=True)
class E4FeatureContext:
    """Episode-static DAG context shared unchanged by every RL baseline.

    ``dag_id`` is used only for equality lookup.  It is never converted into a
    numeric feature, embedding, or model index.
    """

    profiles: tuple[DAGStructuralProfile, ...]
    semantic_sha256: str

    @classmethod
    def from_dags(cls, dags: Sequence[DAGSpec]) -> "E4FeatureContext":
        rows = tuple(sorted(tuple(dags), key=lambda item: item.dag_id))
        if not rows or len({dag.dag_id for dag in rows}) != len(rows):
            raise ValueError("feature context requires unique DAG specifications")
        profiles = tuple(_dag_profile(dag) for dag in rows)
        payload = {
            "format": E4_RL_FEATURE_FORMAT,
            "dags": [dag.to_dict() for dag in rows],
        }
        digest = hashlib.sha256(json.dumps(
            payload, sort_keys=True, separators=(",", ":"),
            ensure_ascii=True).encode("ascii")).hexdigest()
        return cls(profiles=profiles, semantic_sha256=digest)

    @classmethod
    def from_environment(cls, env: E4Environment) -> "E4FeatureContext":
        return cls.from_dags(tuple(env.dags.values()))

    def profile(self, dag_id: str) -> DAGStructuralProfile:
        matches = tuple(row for row in self.profiles if row.dag_id == dag_id)
        if len(matches) != 1:
            raise RLContractError("observation references an unknown DAG profile")
        return matches[0]


def _dag_profile(dag: DAGSpec) -> DAGStructuralProfile:
    minimums: list[float] = []
    means: list[float] = []
    maximums: list[float] = []
    support_counts: list[int] = []
    for row in dag.operation_slots:
        supported = tuple(float(value) for value in row if value is not None)
        minimums.append(min(supported))
        means.append(sum(supported) / len(supported))
        maximums.append(max(supported))
        support_counts.append(len(supported))

    successors = dag.successors
    ranks: dict[int, float] = {}

    def upward_rank(operation: int) -> float:
        if operation not in ranks:
            ranks[operation] = minimums[operation] + max(
                (upward_rank(target) for target in successors[operation]),
                default=0.0)
        return ranks[operation]

    rank_values = tuple(
        upward_rank(operation) for operation in range(dag.n_operations))
    operations = tuple(OperationStructuralProfile(
        minimum_slots=minimums[operation],
        mean_slots=means[operation],
        maximum_slots=maximums[operation],
        upward_rank=rank_values[operation],
        predecessor_count=len(dag.predecessors[operation]),
        successor_count=len(successors[operation]),
        successors=successors[operation],
        source=operation in dag.sources,
        sink=operation in dag.sinks,
        resource_support_count=support_counts[operation],
        supported_resources=tuple(
            resource for resource, value in enumerate(
                dag.operation_slots[operation]) if value is not None),
        resource_slots=tuple(
            None if value is None else float(value)
            for value in dag.operation_slots[operation]),
        memory_demand=dag.memory_demand[operation],
    ) for operation in range(dag.n_operations))
    return DAGStructuralProfile(
        dag_id=dag.dag_id,
        n_operations=dag.n_operations,
        n_resources=dag.n_resources,
        total_minimum_work=sum(minimums),
        critical_path=max(
            (rank_values[source] for source in dag.sources), default=0.0),
        max_fanin=max(
            (len(row) for row in dag.predecessors), default=0),
        sources=dag.sources,
        operations=operations,
    )


def _readonly_float32(value: np.ndarray | Sequence[float]) -> np.ndarray:
    result = np.asarray(value, dtype=np.float32).copy()
    if not np.isfinite(result).all():
        raise ValueError("packed RL features must be finite")
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class PackedRLState:
    """Replay-safe ragged features plus non-model action-support metadata."""

    state_features: np.ndarray
    candidate_features: np.ndarray
    candidate_job_groups: np.ndarray
    candidate_operation_groups: np.ndarray
    stage: RLStage
    candidate_digest: str

    def __post_init__(self) -> None:
        state = _readonly_float32(self.state_features)
        candidates = _readonly_float32(self.candidate_features)
        job_groups = np.asarray(
            self.candidate_job_groups, dtype=np.int64).copy()
        operation_groups = np.asarray(
            self.candidate_operation_groups, dtype=np.int64).copy()
        try:
            stage = RLStage(self.stage)
        except (TypeError, ValueError) as exc:
            raise ValueError("packed state has an unknown RL stage") from exc
        digest = str(self.candidate_digest)
        if len(digest) != 64:
            raise ValueError("candidate_digest must be a 64-character SHA256")
        try:
            int(digest, 16)
        except ValueError as exc:
            raise ValueError("candidate_digest must be hexadecimal") from exc
        if digest.lower() != digest:
            raise ValueError("candidate_digest must use lowercase hexadecimal")
        if state.shape != (STATE_FEATURE_DIM,):
            raise ValueError(
                f"state_features must have shape ({STATE_FEATURE_DIM},)")
        if candidates.ndim != 2 or candidates.shape[1] != CANDIDATE_FEATURE_DIM:
            raise ValueError(
                "candidate_features must have shape "
                f"[N,{CANDIDATE_FEATURE_DIM}]")
        if job_groups.shape != (candidates.shape[0],):
            raise ValueError("candidate_job_groups must have shape [N]")
        if operation_groups.shape != (candidates.shape[0],):
            raise ValueError("candidate_operation_groups must have shape [N]")
        if candidates.shape[0] and np.any(job_groups < 0):
            raise ValueError("controllable candidates require non-negative Job groups")
        count = int(candidates.shape[0])
        if stage in {RLStage.ADVANCE, RLStage.CLOSED} and count:
            raise ValueError("non-controllable packed states must have zero candidates")
        if stage in {RLStage.PLACEMENT, RLStage.OPERATION} and not count:
            raise ValueError("controllable packed states must contain candidates")
        if count:
            unique_jobs = sorted({int(value) for value in job_groups})
            if unique_jobs != list(range(len(unique_jobs))):
                raise ValueError("candidate Job groups must be contiguous from zero")
        if stage == RLStage.PLACEMENT and np.any(operation_groups != -1):
            raise ValueError("placement candidates must use operation group -1")
        if stage == RLStage.OPERATION:
            if np.any(operation_groups < 0):
                raise ValueError("operation candidates require non-negative operation groups")
            unique_operations = sorted({int(value) for value in operation_groups})
            if unique_operations != list(range(len(unique_operations))):
                raise ValueError("operation groups must be contiguous from zero")
            owners: dict[int, set[int]] = {}
            for job_group, operation_group in zip(job_groups, operation_groups):
                owners.setdefault(int(operation_group), set()).add(int(job_group))
            if any(len(values) != 1 for values in owners.values()):
                raise ValueError("one operation group cannot span multiple Job groups")
        job_groups.setflags(write=False)
        operation_groups.setflags(write=False)
        object.__setattr__(self, "state_features", state)
        object.__setattr__(self, "candidate_features", candidates)
        object.__setattr__(self, "candidate_job_groups", job_groups)
        object.__setattr__(self, "candidate_operation_groups", operation_groups)
        object.__setattr__(self, "stage", stage)
        object.__setattr__(self, "candidate_digest", digest)

    @property
    def num_candidates(self) -> int:
        return int(self.candidate_features.shape[0])


@dataclass(frozen=True)
class RaggedCandidateBatch:
    """Concatenated candidate batch; terminal rows own empty segments."""

    state_features: Tensor
    candidate_features: Tensor
    candidate_owners: Tensor
    candidate_offsets: Tensor
    candidate_job_groups: Tensor
    candidate_operation_groups: Tensor

    @property
    def batch_size(self) -> int:
        return int(self.state_features.shape[0])

    @property
    def num_candidates(self) -> int:
        return int(self.candidate_features.shape[0])


def _log1p(value: float) -> float:
    return math.log1p(max(float(value), 0.0))


def _signed_log1p(value: float) -> float:
    value = float(value)
    return math.copysign(math.log1p(abs(value)), value)


def _mean(values: Iterable[float]) -> float:
    rows = tuple(float(value) for value in values)
    return sum(rows) / len(rows) if rows else 0.0


def _minimum(values: Iterable[float]) -> float:
    rows = tuple(float(value) for value in values)
    return min(rows) if rows else 0.0


def _maximum(values: Iterable[float]) -> float:
    rows = tuple(float(value) for value in values)
    return max(rows) if rows else 0.0


def _fraction(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def _stage_features(stage: RLStage) -> tuple[float, float, float, float]:
    return tuple(float(stage == value) for value in (
        RLStage.PLACEMENT, RLStage.OPERATION,
        RLStage.ADVANCE, RLStage.CLOSED))


def _job_work_multiplier(job: JobView, resource: int) -> float:
    return float(job.work_multiplier(resource))


def _profiled_operation_work(
        job: JobView, operation: OperationStructuralProfile,
        ) -> tuple[float, ...]:
    result = tuple(
        float(base_slots) * _job_work_multiplier(job, resource)
        for resource, base_slots in enumerate(operation.resource_slots)
        if base_slots is not None)
    if not result:
        raise RLContractError("operation profile has no supported resource")
    return result


def _upward_ranks(
        profile: DAGStructuralProfile,
        durations: Sequence[float]) -> tuple[float, ...]:
    if len(durations) != profile.n_operations:
        raise RLContractError("operation durations do not match the DAG profile")
    ranks: dict[int, float] = {}

    def rank(operation: int) -> float:
        if operation not in ranks:
            ranks[operation] = float(durations[operation]) + max(
                (rank(target) for target in profile.operations[operation].successors),
                default=0.0)
        return ranks[operation]

    return tuple(rank(operation) for operation in range(profile.n_operations))


def _job_work_features(
        job: JobView,
        profile: DAGStructuralProfile) -> tuple[float, float, float, float, float]:
    durations = tuple(
        min(_profiled_operation_work(job, operation))
        for operation in profile.operations)
    rank_values = _upward_ranks(profile, durations)
    completed = set(job.completed_operations)
    remaining_operations = tuple(
        operation for operation in range(profile.n_operations)
        if operation not in completed)
    remaining_work = sum(
        durations[operation]
        for operation in remaining_operations)
    frontier = set(job.ready_operations) | set(job.running_operations)
    if not frontier:
        frontier = set(remaining_operations)
    remaining_critical = max(
        (rank_values[operation] for operation in frontier),
        default=0.0)
    return (
        sum(durations),
        remaining_work,
        max((rank_values[source] for source in profile.sources), default=0.0),
        remaining_critical,
        _fraction(len(completed), profile.n_operations),
    )


def _device_resource_durations(
        view: E4StateView, job: JobView, operation: OperationStructuralProfile,
        device: int) -> tuple[tuple[int, float], ...]:
    memory = effective_memory_demand(
        operation.memory_demand, job.memory_multiplier)
    result: list[tuple[int, float]] = []
    for resource, base_slots in enumerate(operation.resource_slots):
        if base_slots is None or not view.resource_available[device][resource]:
            continue
        work = float(base_slots) * _job_work_multiplier(job, resource)
        compute_slots = int(math.ceil(
            work / view.compute_rate[device][resource]))
        memory_slots = 0
        if view.memory_bandwidth is not None and memory > 0.0:
            memory_slots = int(math.ceil(
                memory / view.memory_bandwidth[device]))
        result.append((resource, float(max(1, compute_slots, memory_slots))))
    if not result:
        raise RLContractError(
            "candidate target has no available resource for an operation")
    return tuple(result)


def _device_operation_durations(
        view: E4StateView, job: JobView,
        profile: DAGStructuralProfile, device: int) -> tuple[float, ...]:
    return tuple(
        min(duration for _, duration in _device_resource_durations(
            view, job, operation, device))
        for operation in profile.operations)


def _state_features(
        observation: RLObservation,
        context: E4FeatureContext) -> np.ndarray:
    view = observation.view
    accounting = view.accounting
    live = tuple(job for job in view.jobs if job.live_token)
    live_count = len(live)

    transfer_phases = {
        JobPhase.INPUT_QUEUED,
        JobPhase.INPUT_ACTIVE,
        JobPhase.INPUT_DELIVERED,
        JobPhase.RESULT_QUEUED,
        JobPhase.RESULT_ACTIVE,
    }
    ready_phases = {JobPhase.READY}
    running_phases = {JobPhase.RUNNING}

    queue_ratios = tuple(
        _fraction(length, capacity)
        for length, capacity in zip(
            view.ready_queue_lengths, view.ready_queue_capacities))
    compute_fractions = tuple(
        _mean([
            float(busy) for busy, available in zip(row, availability)
            if available])
        for row, availability in zip(
            view.compute_busy, view.resource_available))
    memory_fractions = tuple(
        max(0.0, min(1.0, _fraction(capacity - available, capacity)))
        for capacity, available in zip(
            view.memory_capacity, view.memory_available))
    ready_operations = tuple(
        (job, operation)
        for job in live if job.execution_device is not None
        for operation in job.ready_operations)
    memory_blocked_ready = 0
    for job, operation in ready_operations:
        operation_profile = context.profile(job.dag_id).operations[operation]
        device = int(job.execution_device)
        memory_demand = effective_memory_demand(
            operation_profile.memory_demand, job.memory_multiplier)
        if not capacity_allows(
                view.memory_available[device], memory_demand):
            memory_blocked_ready += 1
    positive_links = tuple(
        (source, target)
        for source, rates in enumerate(view.link_rates)
        for target, rate in enumerate(rates)
        if source != target and rate > 0.0)
    link_busy = tuple(
        float(view.link_busy[source][target])
        for source, target in positive_links)
    link_queues = tuple(
        _log1p(view.link_queue_lengths[source][target])
        for source, target in positive_links)

    normalized_rates = tuple(
        value / observation.load.lambda_ref
        for value in observation.load.lambda_i)
    rate_mean = _mean(normalized_rates)
    rate_std = math.sqrt(_mean(
        (value - rate_mean) ** 2 for value in normalized_rates))
    slacks = tuple(_signed_log1p(job.absolute_deadline - view.time) for job in live)
    work = tuple(
        _job_work_features(job, context.profile(job.dag_id)) for job in live)
    available_rates = tuple(
        rate
        for rates, availability in zip(
            view.compute_rate, view.resource_available)
        for rate, enabled in zip(rates, availability) if enabled)
    availability_fraction = _fraction(
        sum(bool(value) for row in view.resource_available for value in row),
        sum(len(row) for row in view.resource_available))
    compute_energy = tuple(
        value
        for row, availability in zip(
            view.compute_energy_per_slot, view.resource_available)
        for value, enabled in zip(row, availability) if enabled)
    memory_bandwidth = (
        () if view.memory_bandwidth is None else view.memory_bandwidth)

    result = np.asarray((
        *_stage_features(observation.stage),
        _log1p(view.time),
        observation.load.eta,
        observation.load.lambda_total / observation.load.lambda_ref,
        rate_mean,
        _maximum(normalized_rates),
        rate_std,
        _log1p(accounting.offered),
        _log1p(accounting.admitted),
        _log1p(accounting.rejected),
        _log1p(accounting.completed),
        _log1p(accounting.violated),
        _log1p(accounting.pending),
        _fraction(accounting.completed, accounting.admitted),
        _fraction(accounting.violated, accounting.admitted),
        _fraction(sum(job.phase == JobPhase.UNPLACED for job in live), live_count),
        _fraction(sum(job.phase in transfer_phases for job in live), live_count),
        _fraction(sum(job.phase in ready_phases for job in live), live_count),
        _fraction(sum(job.phase in running_phases for job in live), live_count),
        _mean(queue_ratios),
        _maximum(queue_ratios),
        _mean(compute_fractions),
        _maximum(compute_fractions),
        _mean(memory_fractions),
        _maximum(memory_fractions),
        _fraction(memory_blocked_ready, len(ready_operations)),
        _mean(link_busy),
        _mean(link_queues),
        _maximum(link_queues),
        _mean(_log1p(value) for value in view.battery),
        _minimum(_log1p(value) for value in view.battery),
        _mean(_log1p(value) for value in view.spent_energy),
        _minimum(slacks),
        _mean(slacks),
        _maximum(slacks),
        _mean(_log1p(len(job.ready_operations)) for job in live),
        _mean(_log1p(len(job.running_operations)) for job in live),
        _mean(_log1p(len(job.completed_operations)) for job in live),
        _mean(_log1p(row[0]) for row in work),
        _mean(_log1p(row[1]) for row in work),
        _mean(_log1p(row[2]) for row in work),
        _mean(_log1p(row[3]) for row in work),
        _mean(math.log(job.cpu_work_multiplier) for job in live),
        _mean(math.log(job.gpu_work_multiplier) for job in live),
        _mean(math.log(job.memory_multiplier) for job in live),
        _mean(_log1p(value) for value in available_rates),
        _maximum(_log1p(value) for value in available_rates),
        availability_fraction,
        _mean(_log1p(value) for value in compute_energy),
        _mean(_log1p(value) for value in view.memory_capacity),
        _minimum(_log1p(value) for value in view.memory_capacity),
        float(view.memory_bandwidth is not None),
        _mean(_log1p(value) for value in memory_bandwidth),
        _minimum(_log1p(value) for value in memory_bandwidth),
        _mean(_log1p(value) for value in view.battery_capacity),
        _mean(_log1p(value) for value in view.energy_arrival_per_slot),
    ), dtype=np.float32)
    if result.shape != (STATE_FEATURE_DIM,):
        raise AssertionError("state feature schema and implementation diverged")
    return result


def _transfer_features(view, source: int, target: int, bits: int) -> tuple[float, ...]:
    local = source == target
    rate = float(view.link_rates[source][target])
    latency = int(view.link_latency_slots[source][target])
    if local:
        slots = 0
    else:
        try:
            slots = transfer_occupied_slots(bits, rate, latency)
        except ValueError as exc:
            raise RLContractError(
                "exact remote candidate uses an invalid directed link") from exc
    return (
        float(local),
        _log1p(rate),
        _log1p(latency),
        float(view.link_busy[source][target]),
        _log1p(view.link_queue_lengths[source][target]),
        _log1p(slots),
    )


def _candidate_features(
        observation: RLObservation,
        context: E4FeatureContext) -> np.ndarray:
    if not observation.controllable:
        return np.empty((0, CANDIDATE_FEATURE_DIM), dtype=np.float32)

    view = observation.view
    jobs = {job.job_id: job for job in view.jobs}
    rows: list[tuple[float, ...]] = []
    for candidate in observation.candidates:
        decision = candidate.exact_decision
        if isinstance(decision, PlacementDecision):
            if observation.stage != RLStage.PLACEMENT:
                raise RLContractError("placement candidate appears outside placement stage")
            target = decision.execution_device
            busy_slots = 0
            selected_compute_energy = 0.0
            selected_compute_energy_per_slot = 0.0
            selected_compute_rate = 0.0
            selected_resource_available = 0.0
            operation_profile = None
        elif isinstance(decision, OperationDecision):
            if observation.stage != RLStage.OPERATION:
                raise RLContractError("operation candidate appears outside operation stage")
            target = decision.execution_device
            busy_slots = decision.busy_slots
            resources = len(view.compute_busy[target])
            selected_compute_energy = (
                busy_slots
                * view.compute_energy_per_slot[target][decision.resource_id])
            selected_compute_energy_per_slot = (
                view.compute_energy_per_slot[target][decision.resource_id])
            selected_compute_rate = (
                view.compute_rate[target][decision.resource_id])
            selected_resource_available = float(
                view.resource_available[target][decision.resource_id])
            job_for_profile = jobs.get(decision.job_id)
            if job_for_profile is None:
                raise RLContractError("operation candidate references an unknown Job")
            dag_for_operation = context.profile(job_for_profile.dag_id)
            if not 0 <= decision.operation_id < dag_for_operation.n_operations:
                raise RLContractError("operation candidate is outside its DAG")
            operation_profile = dag_for_operation.operations[decision.operation_id]
        else:
            raise RLContractError("controllable candidate lacks an exact decision")

        job = jobs.get(decision.job_id)
        if job is None or not job.live_token:
            raise RLContractError("candidate references a missing or terminal Job")
        if not 0 <= target < len(view.battery):
            raise RLContractError("candidate execution device is out of range")
        origin = job.origin_device
        dag_profile = context.profile(job.dag_id)
        job_work = _job_work_features(job, dag_profile)
        resources = len(view.compute_busy[target])
        target_available_rates = tuple(
            rate for rate, available in zip(
                view.compute_rate[target], view.resource_available[target])
            if available)
        target_available_energy = tuple(
            energy for energy, available in zip(
                view.compute_energy_per_slot[target],
                view.resource_available[target]) if available)
        target_memory_bandwidth = (
            0.0 if view.memory_bandwidth is None
            else view.memory_bandwidth[target])
        target_cpu_available = float(
            resources > 0 and view.resource_available[target][0])
        target_gpu_available = float(
            resources > 1 and view.resource_available[target][1])
        target_cpu_rate = (
            view.compute_rate[target][0] if resources > 0 else 0.0)
        target_gpu_rate = (
            view.compute_rate[target][1] if resources > 1 else 0.0)
        target_cpu_energy = (
            view.compute_energy_per_slot[target][0]
            if resources > 0 else 0.0)
        target_gpu_energy = (
            view.compute_energy_per_slot[target][1]
            if resources > 1 else 0.0)
        target_capacity = view.memory_capacity[target]
        target_available = view.memory_available[target]
        target_memory_used = max(0.0, min(
            1.0, _fraction(target_capacity - target_available, target_capacity)))
        job_peak_memory_demand = _maximum(
            effective_memory_demand(
                operation.memory_demand, job.memory_multiplier)
            for operation in dag_profile.operations)
        if isinstance(decision, OperationDecision):
            operation_memory_demand = effective_memory_demand(
                operation_profile.memory_demand, job.memory_multiplier)
            selected_headroom = max(0.0, min(1.0, _fraction(
                target_available - operation_memory_demand,
                target_capacity)))
        else:
            operation_memory_demand = 0.0
            selected_headroom = 0.0
        ready_ratio = _fraction(
            view.ready_queue_lengths[target], view.ready_queue_capacities[target])
        compute_busy = _mean([
            float(busy) for busy, available in zip(
                view.compute_busy[target], view.resource_available[target])
            if available])
        input_link = _transfer_features(
            view, origin, target, job.input_bits)
        return_link = _transfer_features(
            view, target, origin, job.output_bits)
        transfer_phases = {
            JobPhase.INPUT_QUEUED,
            JobPhase.INPUT_ACTIVE,
            JobPhase.INPUT_DELIVERED,
            JobPhase.RESULT_QUEUED,
            JobPhase.RESULT_ACTIVE,
        }
        slack = job.absolute_deadline - view.time
        slack_per_busy = slack / max(int(busy_slots), 1)
        if operation_profile is None:
            operation_values = (0.0,) * 12
        else:
            resource_durations = tuple(
                duration for _, duration in _device_resource_durations(
                    view, job, operation_profile, target))
            device_durations = _device_operation_durations(
                view, job, dag_profile, target)
            device_ranks = _upward_ranks(dag_profile, device_durations)
            minimum_duration = min(resource_durations)
            operation_values = (
                _log1p(minimum_duration),
                _log1p(_mean(resource_durations)),
                _log1p(max(resource_durations)),
                _fraction(busy_slots, minimum_duration),
                _log1p(device_ranks[decision.operation_id]),
                _log1p(
                    device_ranks[decision.operation_id]
                    - device_durations[decision.operation_id]),
                _log1p(operation_profile.predecessor_count),
                _log1p(operation_profile.successor_count),
                float(operation_profile.source),
                float(operation_profile.sink),
                _log1p(operation_profile.resource_support_count),
                _fraction(
                    operation_profile.resource_support_count,
                    dag_profile.n_resources),
            )
        rows.append((
            float(isinstance(decision, PlacementDecision)),
            float(isinstance(decision, OperationDecision)),
            float(origin == target),
            _log1p(max(view.time - job.arrival_time, 0)),
            _signed_log1p(slack),
            _log1p(job.absolute_deadline - job.arrival_time),
            _log1p(job.input_bits),
            _log1p(job.output_bits),
            math.log(job.cpu_work_multiplier),
            math.log(job.gpu_work_multiplier),
            math.log(job.memory_multiplier),
            float(job.phase == JobPhase.UNPLACED),
            float(job.phase in transfer_phases),
            float(job.phase == JobPhase.READY),
            float(job.phase == JobPhase.RUNNING),
            _log1p(len(job.ready_operations)),
            _log1p(len(job.running_operations)),
            _log1p(len(job.completed_operations)),
            observation.load.lambda_i[origin] / observation.load.lambda_ref,
            observation.load.lambda_i[target] / observation.load.lambda_ref,
            ready_ratio,
            compute_busy,
            target_memory_used,
            target_memory_used,
            _fraction(job_peak_memory_demand, target_capacity),
            _log1p(view.battery[target]),
            _log1p(view.spent_energy[target]),
            *input_link,
            *return_link,
            _log1p(busy_slots),
            _log1p(operation_memory_demand),
            selected_headroom,
            _log1p(selected_compute_energy),
            _log1p(resources),
            _signed_log1p(slack_per_busy),
            _log1p(job_work[0]),
            _log1p(job_work[1]),
            _log1p(job_work[2]),
            _log1p(job_work[3]),
            job_work[4],
            _log1p(dag_profile.n_operations),
            _log1p(dag_profile.max_fanin),
            *operation_values,
            _fraction(len(target_available_rates), resources),
            selected_resource_available,
            _log1p(selected_compute_rate),
            _mean(_log1p(value) for value in target_available_rates),
            _mean(_log1p(value) for value in target_available_energy),
            _log1p(selected_compute_energy_per_slot),
            _log1p(target_capacity),
            float(view.memory_bandwidth is not None),
            _log1p(target_memory_bandwidth),
            _log1p(view.battery_capacity[target]),
            _log1p(view.energy_arrival_per_slot[target]),
            target_cpu_available,
            target_gpu_available,
            _log1p(target_cpu_rate),
            _log1p(target_gpu_rate),
            _log1p(target_cpu_energy),
            _log1p(target_gpu_energy),
        ))

    result = np.asarray(rows, dtype=np.float32).reshape(
        len(rows), CANDIDATE_FEATURE_DIM)
    if not np.isfinite(result).all():
        raise RLContractError("candidate feature construction produced non-finite values")
    return result


def pack_observation(
        observation: RLObservation,
        context: E4FeatureContext) -> PackedRLState:
    """Drop exact identity handles and return the numeric learning state."""

    if observation.controllable and not observation.candidates:
        raise RLContractError("controllable observation has no candidates")
    if not isinstance(context, E4FeatureContext):
        raise TypeError("pack_observation requires an E4FeatureContext")
    return PackedRLState(
        state_features=_state_features(observation, context),
        candidate_features=_candidate_features(observation, context),
        candidate_job_groups=np.asarray(
            [candidate.job_group for candidate in observation.candidates]
            if observation.controllable else (), dtype=np.int64),
        candidate_operation_groups=np.asarray(
            [candidate.operation_group for candidate in observation.candidates]
            if observation.controllable else (), dtype=np.int64),
        stage=observation.stage,
        candidate_digest=observation.candidate_digest,
    )


def batch_packed_states(
        states: Sequence[PackedRLState],
        device: torch.device | str) -> RaggedCandidateBatch:
    """Concatenate variable candidate sets without a padded action dimension."""

    if not states:
        raise ValueError("cannot batch zero packed states")
    counts = [state.num_candidates for state in states]
    offsets = np.zeros(len(states) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(counts, dtype=np.int64)
    state_values = np.stack([state.state_features for state in states], axis=0)
    if offsets[-1]:
        candidate_values = np.concatenate(
            [state.candidate_features for state in states], axis=0)
        owners = np.repeat(np.arange(len(states), dtype=np.int64), counts)
        job_groups = np.concatenate(
            [state.candidate_job_groups for state in states], axis=0)
        operation_groups = np.concatenate(
            [state.candidate_operation_groups for state in states], axis=0)
    else:
        candidate_values = np.empty(
            (0, CANDIDATE_FEATURE_DIM), dtype=np.float32)
        owners = np.empty((0,), dtype=np.int64)
        job_groups = np.empty((0,), dtype=np.int64)
        operation_groups = np.empty((0,), dtype=np.int64)
    return RaggedCandidateBatch(
        state_features=torch.as_tensor(
            state_values, dtype=torch.float32, device=device),
        candidate_features=torch.as_tensor(
            candidate_values, dtype=torch.float32, device=device),
        candidate_owners=torch.as_tensor(
            owners, dtype=torch.long, device=device),
        candidate_offsets=torch.as_tensor(
            offsets, dtype=torch.long, device=device),
        candidate_job_groups=torch.as_tensor(
            job_groups, dtype=torch.long, device=device),
        candidate_operation_groups=torch.as_tensor(
            operation_groups, dtype=torch.long, device=device),
    )


__all__ = [
    "CANDIDATE_FEATURE_DIM",
    "CANDIDATE_FEATURE_NAMES",
    "DAGStructuralProfile",
    "E4_RL_FEATURE_FORMAT",
    "E4_RL_FEATURE_SCHEMA_SHA256",
    "E4FeatureContext",
    "OperationStructuralProfile",
    "PackedRLState",
    "RaggedCandidateBatch",
    "STATE_FEATURE_DIM",
    "STATE_FEATURE_NAMES",
    "batch_packed_states",
    "pack_observation",
]
