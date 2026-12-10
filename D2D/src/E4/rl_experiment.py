"""Algorithm-neutral episode execution and audit for E4 RL baselines."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import time
from typing import Any, Callable, Optional

import numpy as np

from .model import E4Environment, E4Error, OperationDecision, PlacementDecision
from .rl_adapter import (
    E4RLAdapter,
    RLEventDelta,
    RLObservation,
    RLStage,
    RLTransition,
)


RL_EPISODE_AUDIT_FORMAT = "e4-rl-episode-audit-v3"
JOB_QOS_AUDIT_FORMAT = "e4-job-qos-audit-v1"

_RESPONSE_PERCENTILES = (
    (50.0, "p50"),
    (90.0, "p90"),
    (95.0, "p95"),
    (99.0, "p99"),
    (99.5, "p99_5"),
)
_SLACK_PERCENTILES = (
    (0.5, "p0_5"),
    (1.0, "p1"),
    (5.0, "p5"),
    (10.0, "p10"),
    (50.0, "p50"),
)
_SLO_BUDGET_FRACTIONS = (0.50, 0.75, 0.90, 0.95, 0.99, 1.00)


@dataclass(frozen=True)
class RLEpisodeAudit:
    format: str
    closed: bool
    controllable_decisions: int
    placement_decisions: int
    operation_decisions: int
    zero_time_decisions: int
    elapsed_slots: int
    discounted_return: float
    event_net: float
    events: dict[str, Any]
    accounting: dict[str, Any]
    metrics: dict[str, Any]
    utilization: Optional[dict[str, Any]]
    placement_matrix: tuple[tuple[int, ...], ...]
    action_trace_sha256: str
    candidate_count_min: int
    candidate_count_mean: float
    candidate_count_p95: float
    candidate_count_p99: float
    candidate_count_max: int
    decision_latency_ms_p50: float
    decision_latency_ms_p95: float
    decision_latency_ms_p99: float
    decision_latency_ms_max: float
    runtime_seconds: float
    last_candidate_digest: str
    last_state_digest: str
    job_qos: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if self.job_qos is None:
            payload.pop("job_qos")
        return payload


@dataclass(frozen=True)
class RLEpisodeRun:
    observation: RLObservation
    audit: RLEpisodeAudit


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("ascii")


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), percentile))


def _distribution_payload(
        values: list[float],
        percentiles: tuple[tuple[float, str], ...]) -> dict[str, Any]:
    if not values:
        return {
            "sample_count": 0,
            "mean": None,
            "min": None,
            "max": None,
            "percentiles": {label: None for _, label in percentiles},
        }
    array = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise RuntimeError("job QoS distribution contains a non-finite value")
    return {
        "sample_count": int(array.size),
        "mean": float(np.mean(array)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
        "percentiles": {
            label: float(np.percentile(array, percentile, method="linear"))
            for percentile, label in percentiles
        },
    }


def build_job_qos_audit(env: E4Environment) -> dict[str, Any]:
    """Build a per-Job QoS ledger from one closed evaluation episode."""

    if not env.closed:
        raise E4Error("job QoS audit requires a closed evaluation environment")
    accounting = env.accounting()
    snapshot = env.snapshot()
    outcomes: list[dict[str, Any]] = []
    response_times: list[float] = []
    normalized_response_times: list[float] = []
    completion_slacks: list[float] = []
    normalized_completion_slacks: list[float] = []
    status_counts = {"completed": 0, "violated": 0, "pending": 0}

    for item in snapshot["jobs"]:
        offer = item["offer"]
        arrival_time = int(offer["tick"])
        deadline_budget = int(offer["deadline_budget"])
        absolute_deadline = arrival_time + deadline_budget
        phase = str(item["phase"])
        status = phase if phase in {"completed", "violated"} else "pending"
        status_counts[status] += 1

        terminal_value = item["terminal_time"]
        terminal_time = None if terminal_value is None else int(terminal_value)
        elapsed_to_terminal = (
            None if terminal_time is None else terminal_time - arrival_time)
        response_time = None
        normalized_response_time = None
        completion_slack = None
        normalized_completion_slack = None
        if status == "completed":
            if terminal_time is None:
                raise RuntimeError("completed Job lacks a terminal time")
            response_time = terminal_time - arrival_time
            completion_slack = absolute_deadline - terminal_time
            if response_time < 0 or completion_slack < 0:
                raise RuntimeError("completed Job has invalid QoS timing")
            normalized_response_time = response_time / deadline_budget
            normalized_completion_slack = completion_slack / deadline_budget
            response_times.append(float(response_time))
            normalized_response_times.append(float(normalized_response_time))
            completion_slacks.append(float(completion_slack))
            normalized_completion_slacks.append(
                float(normalized_completion_slack))
        elif status == "violated" and terminal_time is None:
            raise RuntimeError("violated Job lacks a terminal time")

        outcomes.append({
            "arrival_sequence": int(offer["sequence"]),
            "dag_id": str(offer["dag_id"]),
            "origin_device": int(offer["origin_device"]),
            "execution_device": (
                None if item["execution_device"] is None
                else int(item["execution_device"])),
            "arrival_time": arrival_time,
            "deadline_budget": deadline_budget,
            "absolute_deadline": absolute_deadline,
            "input_bits": int(offer["input_bits"]),
            "output_bits": int(offer["output_bits"]),
            "outcome": status,
            "terminal_time": terminal_time,
            "terminal_reason": item["terminal_reason"],
            "elapsed_to_terminal_slots": elapsed_to_terminal,
            "response_time_slots": response_time,
            "normalized_response_time": normalized_response_time,
            "deadline_slack_slots": completion_slack,
            "normalized_deadline_slack": normalized_completion_slack,
        })

    expected_counts = {
        "completed": accounting.completed,
        "violated": accounting.violated,
        "pending": accounting.pending,
    }
    if status_counts != expected_counts or len(outcomes) != accounting.admitted:
        raise RuntimeError("job QoS ledger disagrees with E4 accounting")

    offered = accounting.offered
    admitted = accounting.admitted
    budget_attainment = []
    for fraction in _SLO_BUDGET_FRACTIONS:
        completed_count = sum(
            value <= fraction + 1e-12
            for value in normalized_response_times)
        budget_attainment.append({
            "budget_fraction": fraction,
            "completed_count": completed_count,
            "rate_offered": completed_count / offered if offered else 0.0,
            "rate_admitted": completed_count / admitted if admitted else 0.0,
        })

    return {
        "format": JOB_QOS_AUDIT_FORMAT,
        "cohort": "all admitted Jobs in the closed evaluation episode",
        "percentile_method": "numpy.percentile(method='linear')",
        "accounting": {
            "offered": offered,
            "admitted": admitted,
            "rejected": accounting.rejected,
            "completed": accounting.completed,
            "violated": accounting.violated,
            "pending": accounting.pending,
        },
        "deadline_rates": {
            "success_rate_offered": (
                accounting.completed / offered if offered else 0.0),
            "success_rate_admitted": (
                accounting.completed / admitted if admitted else 0.0),
            "miss_rate_offered": (
                accounting.violated / offered if offered else 0.0),
            "miss_rate_admitted": (
                accounting.violated / admitted if admitted else 0.0),
            "pending_rate_offered": (
                accounting.pending / offered if offered else 0.0),
            "pending_rate_admitted": (
                accounting.pending / admitted if admitted else 0.0),
            "rejection_rate_offered": (
                accounting.rejected / offered if offered else 0.0),
        },
        "completion_distributions": {
            "response_time_slots": _distribution_payload(
                response_times, _RESPONSE_PERCENTILES),
            "normalized_response_time": _distribution_payload(
                normalized_response_times, _RESPONSE_PERCENTILES),
            "deadline_slack_slots": _distribution_payload(
                completion_slacks, _SLACK_PERCENTILES),
            "normalized_deadline_slack": _distribution_payload(
                normalized_completion_slacks, _SLACK_PERCENTILES),
        },
        "slo_budget_attainment": budget_attainment,
        "outcomes": outcomes,
    }


def _event_payload(events: RLEventDelta) -> dict[str, Any]:
    return {
        "offered": events.offered,
        "admitted": events.admitted,
        "rejected": events.rejected,
        "completed": events.completed,
        "violated": events.violated,
        "pending_delta": events.pending,
        "energy": list(events.energy),
    }


def _event_delta(before, after, energy_before, energy_after) -> RLEventDelta:
    if len(energy_before) != len(energy_after):
        raise RuntimeError("episode energy dimension changed")
    return RLEventDelta(
        offered=after.offered - before.offered,
        admitted=after.admitted - before.admitted,
        rejected=after.rejected - before.rejected,
        completed=after.completed - before.completed,
        violated=after.violated - before.violated,
        pending=after.pending - before.pending,
        energy=tuple(end - start for start, end in zip(
            energy_before, energy_after)),
    )


def _action_accounting_snapshot(adapter: E4RLAdapter) -> Optional[dict[str, int]]:
    snapshot = getattr(adapter, "action_accounting", None)
    if not callable(snapshot):
        return None
    payload = snapshot()
    if not isinstance(payload, dict):
        raise RuntimeError("adapter action accounting must be a dictionary")
    required = (
        "environment_decisions",
        "policy_invocations",
        "forced_advance_actions",
        "forced_singleton_actions",
        "forced_placement_actions",
        "forced_operation_actions",
    )
    values = {name: int(payload.get(name, -1)) for name in required}
    if min(values.values(), default=0) < 0:
        raise RuntimeError("adapter action accounting contains a negative count")
    expected = (
        values["policy_invocations"]
        + values["forced_advance_actions"]
        + values["forced_singleton_actions"])
    if values["environment_decisions"] != expected:
        raise RuntimeError(
            "adapter environment-decision accounting does not reconcile")
    return values


def _utilization_payload(adapter: E4RLAdapter) -> Optional[dict[str, Any]]:
    try:
        report = adapter.env.utilization(require_complete=adapter.env.closed)
    except E4Error:
        return None
    compute = tuple(tuple(float(value) for value in row) for row in report.compute)
    memory = tuple(float(value) for value in report.memory)
    links = tuple((int(source), int(target), float(value))
                  for source, target, value in report.links)
    return {
        "warmup_slots": report.warmup_slots,
        "measurement_slots": report.measurement_slots,
        "recorded_measurement_slots": report.recorded_measurement_slots,
        "compute": compute,
        "memory": memory,
        "links": links,
        "rho_compute": float(report.rho_compute),
        "rho_memory": float(report.rho_memory),
        "rho_link": float(report.rho_link),
        "rho_sys": float(report.rho_sys),
    }


def run_rl_episode(
        adapter: E4RLAdapter,
        select_action: Callable[[RLObservation], int], *,
        on_transition: Optional[Callable[[RLTransition], None]] = None,
        max_decisions: Optional[int] = None,
        initial_observation: Optional[RLObservation] = None,
        record_job_qos: bool = False,
        trusted_observations: bool = False) -> RLEpisodeRun:
    """Run exact E4 decisions until closeout or an explicit decision budget.

    A finite ``max_decisions`` may return an open adapter at an exact decision
    boundary.  Pass that observation back as ``initial_observation`` to resume
    without reopening the current boundary.

    ``record_job_qos`` is evaluation-only.  It emits a terminal Job ledger
    after a closed episode and remains ``None`` for open rollout chunks.

    ``trusted_observations`` is reserved for deterministic internal rollouts
    whose observations are emitted and consumed by the same adapter.  The
    default path retains full stale-state validation.
    """

    if max_decisions is not None and int(max_decisions) < 0:
        raise ValueError("max_decisions must be non-negative when set")
    budget = None if max_decisions is None else int(max_decisions)
    started = time.perf_counter()
    initial_time = int(adapter.env.time)
    action_accounting_before = _action_accounting_snapshot(adapter)
    initial_accounting = adapter.env.accounting()
    initial_metrics = adapter.env.metrics()
    if initial_observation is None:
        observation = adapter.reset()
        events = _event_delta(
            initial_accounting, adapter.env.accounting(),
            initial_metrics.spent_energy, adapter.env.metrics().spent_energy)
        prefix_elapsed = int(adapter.env.time) - initial_time
    else:
        if trusted_observations:
            if (initial_observation.epoch != adapter.env.epoch
                    or initial_observation.view.time != adapter.env.time):
                raise ValueError("trusted initial_observation is stale")
        else:
            current = adapter.observe()
            if (initial_observation.candidate_digest != current.candidate_digest
                    or initial_observation.state_digest != current.state_digest
                    or initial_observation.stage != current.stage):
                raise ValueError(
                    "initial_observation does not match the adapter state")
        observation = initial_observation
        events = RLEventDelta(
            energy=tuple(0.0 for _ in adapter.env.battery))
        prefix_elapsed = 0
    if prefix_elapsed < 0:
        raise RuntimeError("episode prefix moved environment time backwards")
    if observation.stage == RLStage.ADVANCE:
        observation, prelude = adapter.advance_to_decision()
        events = events + prelude
    trace = hashlib.sha256()
    candidates_seen: list[float] = []
    latencies_ms: list[float] = []
    placement_matrix = [
        [0 for _ in range(adapter.env.config.n_devices)]
        for _ in range(adapter.env.config.n_devices)]
    decisions = 0
    placements = 0
    operations = 0
    zero_time = 0
    elapsed = prefix_elapsed
    discounted_return = 0.0
    return_discount = 1.0

    while observation.controllable and (budget is None or decisions < budget):
        candidate_count = len(observation.candidates)
        if candidate_count <= 0:
            raise RuntimeError("controllable E4 observation has no candidates")
        candidates_seen.append(float(candidate_count))
        decision_started = time.perf_counter()
        action_index = int(select_action(observation))
        latencies_ms.append((time.perf_counter() - decision_started) * 1000.0)
        if not 0 <= action_index < candidate_count:
            raise ValueError("policy selected an action outside the legal support")
        candidate = observation.candidates[action_index]
        decision = candidate.exact_decision
        if isinstance(decision, PlacementDecision):
            placement_matrix[decision.origin_device][decision.execution_device] += 1
            placements += 1
        elif isinstance(decision, OperationDecision):
            operations += 1
        else:
            raise RuntimeError("controllable candidate lacks an exact E4 decision")

        trace.update(_canonical_bytes({
            "stage": observation.stage.value,
            "candidate_digest": observation.candidate_digest,
            "action_index": action_index,
            "action_key": list(candidate.stable_key),
        }))
        trace.update(b"\n")
        transition = (
            adapter.step_to_decision_trusted(observation, action_index)
            if trusted_observations else
            adapter.step_to_decision(observation, action_index))
        if transition.delta_t == 0:
            zero_time += 1
        elapsed += transition.delta_t
        discounted_return += return_discount * transition.reward
        return_discount *= transition.discount
        events = events + transition.events
        if on_transition is not None:
            on_transition(transition)
        observation = transition.next_observation
        decisions += 1

    if observation.stage == RLStage.ADVANCE:
        raise RuntimeError("decision-boundary stepping leaked a forced advance")
    accounting = adapter.env.accounting()
    metrics = adapter.env.metrics()
    action_accounting_after = _action_accounting_snapshot(adapter)
    action_accounting_delta: Optional[dict[str, int]] = None
    if action_accounting_before is not None or action_accounting_after is not None:
        if action_accounting_before is None or action_accounting_after is None:
            raise RuntimeError("adapter action accounting appeared during an episode")
        action_accounting_delta = {
            name: action_accounting_after[name] - action_accounting_before[name]
            for name in action_accounting_before
        }
        if min(action_accounting_delta.values(), default=0) < 0:
            raise RuntimeError("adapter action accounting decreased during an episode")
    if not accounting.reconciled:
        raise RuntimeError("E4 accounting failed to reconcile")
    if metrics.invalid_actions != initial_metrics.invalid_actions:
        raise RuntimeError("RL episode attempted an invalid or stale E4 action")
    placement_delta = (
        metrics.local_placements + metrics.remote_placements
        - initial_metrics.local_placements - initial_metrics.remote_placements)
    forced_placements = (
        0 if action_accounting_delta is None
        else action_accounting_delta["forced_placement_actions"])
    if placement_delta != placements + forced_placements:
        raise RuntimeError("placement audit disagrees with E4 metrics")
    if events.completed > accounting.completed or events.violated > accounting.violated:
        raise RuntimeError("event deltas exceed cumulative terminal accounting")
    event_net = float(events.completed) - adapter.violation_penalty * float(
        events.violated)
    if not math.isfinite(discounted_return) or not math.isfinite(event_net):
        raise RuntimeError("episode return is non-finite")

    candidate_ints = [int(value) for value in candidates_seen]
    job_qos = (
        build_job_qos_audit(adapter.env)
        if record_job_qos and adapter.env.closed else None)
    runtime = time.perf_counter() - started
    audit_metrics = {
        "local_placements": metrics.local_placements,
        "remote_placements": metrics.remote_placements,
        "input_transfers_started": metrics.input_transfers_started,
        "result_transfers_started": metrics.result_transfers_started,
        "invalid_actions": metrics.invalid_actions,
        "spent_energy": list(metrics.spent_energy),
    }
    if action_accounting_delta is not None:
        audit_metrics["decision_bearing_action_accounting"] = (
            action_accounting_delta)
    audit = RLEpisodeAudit(
        format=RL_EPISODE_AUDIT_FORMAT,
        closed=adapter.env.closed,
        controllable_decisions=decisions,
        placement_decisions=placements,
        operation_decisions=operations,
        zero_time_decisions=zero_time,
        elapsed_slots=elapsed,
        discounted_return=discounted_return,
        event_net=event_net,
        events=_event_payload(events),
        accounting=asdict(accounting),
        metrics=audit_metrics,
        utilization=_utilization_payload(adapter),
        placement_matrix=tuple(tuple(row) for row in placement_matrix),
        action_trace_sha256=trace.hexdigest(),
        candidate_count_min=min(candidate_ints, default=0),
        candidate_count_mean=(
            sum(candidate_ints) / len(candidate_ints) if candidate_ints else 0.0),
        candidate_count_p95=_percentile(candidates_seen, 95.0),
        candidate_count_p99=_percentile(candidates_seen, 99.0),
        candidate_count_max=max(candidate_ints, default=0),
        decision_latency_ms_p50=_percentile(latencies_ms, 50.0),
        decision_latency_ms_p95=_percentile(latencies_ms, 95.0),
        decision_latency_ms_p99=_percentile(latencies_ms, 99.0),
        decision_latency_ms_max=max(latencies_ms, default=0.0),
        runtime_seconds=runtime,
        last_candidate_digest=observation.candidate_digest,
        last_state_digest=observation.state_digest,
        job_qos=job_qos,
    )
    return RLEpisodeRun(observation=observation, audit=audit)


__all__ = [
    "JOB_QOS_AUDIT_FORMAT",
    "RLEpisodeAudit",
    "RLEpisodeRun",
    "RL_EPISODE_AUDIT_FORMAT",
    "build_job_qos_audit",
    "run_rl_episode",
]
