"""Deterministic Petri-net graph projection for the E4 runtime.

The E4 environment remains the only owner of executable state.  This module
projects an immutable :class:`RLObservation` into a compact structural-resource
graph for neural encoders; it never advances time, consumes a token, reserves a
resource, or reconstructs an action from numeric features.

Opaque Job IDs are intentionally confined to ``PNCandidateBinding`` metadata.
They are never converted to a number or written into a NumPy/Torch feature.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np

from .model import (
    DAGSpec,
    E4Config,
    effective_operation_busy_slots,
    JobPhase,
    OperationDecision,
    PlacementDecision,
)
from .reference_load import capacity_allows
from .rl_adapter import (
    candidate_support_digest,
    RLCandidate,
    RLObservation,
    RLStage,
)
from .rl_features import (
    CANDIDATE_FEATURE_DIM,
    CANDIDATE_FEATURE_NAMES,
    E4FeatureContext,
    E4_RL_FEATURE_SCHEMA_SHA256,
    pack_observation,
)


E4_PN_GRAPH_FORMAT = "e4-pn-structural-resource-graph-v4"

PN_NODE_TYPES = (
    "global",
    "device",
    "resource",
    "link",
    "operation",
    "dependency",
    "placement_transition",
    "operation_transition",
)

PN_EDGE_TYPES = (
    "self",
    "global_device",
    "global_dag",
    "device_resource",
    "link_source",
    "link_target",
    "dependency_source",
    "dependency_target",
    "placement_origin",
    "placement_target",
    "placement_link",
    "placement_dag",
    "operation_template",
    "operation_device",
    "operation_resource",
)

PN_NODE_VALUE_FEATURES = (
    "bias",
    "enabled",
    "population_log1p",
    "time_log1p",
    "slack_min_signed_log1p",
    "slack_mean_signed_log1p",
    "capacity_log1p",
    "available_log1p",
    "utilization",
    "busy_fraction",
    "queue_log1p",
    "rate_log1p",
    "latency_log1p",
    "duration_min_log1p",
    "duration_mean_log1p",
    "duration_max_log1p",
    "memory_demand_log1p",
    "energy_log1p",
    "battery_fraction",
    "spent_energy_log1p",
    "indegree_log1p",
    "outdegree_log1p",
    "source_flag",
    "sink_flag",
    "local_flag",
    "candidate_count_log1p",
    "token_count_log1p",
    "ready_fraction",
    "running_fraction",
    "completed_fraction",
    "lambda_over_reference",
    "eta",
    "link_busy_fraction",
    "memory_pressure",
    "deadline_budget_log1p",
    "compute_rate_log1p",
    "resource_available",
    "memory_bandwidth_enabled",
    "memory_bandwidth_log1p",
    "battery_capacity_log1p",
    "energy_arrival_log1p",
)

PN_EDGE_VALUE_FEATURES = (
    "bias",
    "enabled",
    "busy",
    "queue_log1p",
    "rate_log1p",
    "latency_log1p",
    "duration_log1p",
    "memory_demand_log1p",
    "token_count_log1p",
)

PN_NODE_FEATURE_NAMES = tuple(
    f"node_type_{name}" for name in PN_NODE_TYPES) + PN_NODE_VALUE_FEATURES
PN_EDGE_FEATURE_NAMES = tuple(
    f"edge_type_{name}" for name in PN_EDGE_TYPES) + PN_EDGE_VALUE_FEATURES
PN_CANDIDATE_ROLE_NAMES = (
    "transition",
    "origin_device",
    "execution_device",
    "resource",
    "operation",
    "input_link",
    "result_link",
)

PN_JOB_PROFILE_CANDIDATE_FEATURE_NAMES = (
    "job_cpu_work_multiplier_log",
    "job_gpu_work_multiplier_log",
    "job_memory_multiplier_log",
)
if not set(PN_JOB_PROFILE_CANDIDATE_FEATURE_NAMES).issubset(
        CANDIDATE_FEATURE_NAMES):
    raise RuntimeError("PN candidate schema must expose all causal Job multipliers")

PN_NODE_FEATURE_DIM = len(PN_NODE_FEATURE_NAMES)
PN_EDGE_FEATURE_DIM = len(PN_EDGE_FEATURE_NAMES)
PN_CANDIDATE_ROLE_COUNT = len(PN_CANDIDATE_ROLE_NAMES)


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False).encode("ascii")


def _sha256_text(name: str, value: Any) -> str:
    result = str(value)
    if len(result) != 64 or result.lower() != result:
        raise ValueError(f"{name} must be a lowercase SHA256")
    try:
        int(result, 16)
    except ValueError as exc:
        raise ValueError(f"{name} must be a lowercase SHA256") from exc
    return result


E4_PN_GRAPH_SCHEMA_SHA256 = hashlib.sha256(_canonical_bytes({
    "format": E4_PN_GRAPH_FORMAT,
    "memory_pool": "device-shared-bandwidth-aware-float64[D]-v4",
    "node_types": PN_NODE_TYPES,
    "edge_types": PN_EDGE_TYPES,
    "node_features": PN_NODE_FEATURE_NAMES,
    "edge_features": PN_EDGE_FEATURE_NAMES,
    "candidate_roles": PN_CANDIDATE_ROLE_NAMES,
    "job_profile_candidate_features": PN_JOB_PROFILE_CANDIDATE_FEATURE_NAMES,
    "candidate_feature_schema_sha256": E4_RL_FEATURE_SCHEMA_SHA256,
})).hexdigest()


class PNProjectionError(RuntimeError):
    """The observation cannot be represented by its frozen graph schema."""


def _readonly(value: Any, dtype: np.dtype[Any]) -> np.ndarray:
    result = np.asarray(value, dtype=dtype).copy()
    result.setflags(write=False)
    return result


def _log1p(value: float) -> float:
    return math.log1p(max(float(value), 0.0))


def _signed_log1p(value: float) -> float:
    value = float(value)
    return math.copysign(math.log1p(abs(value)), value)


def _fraction(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def _mean(values: Sequence[float]) -> float:
    return sum(float(value) for value in values) / len(values) if values else 0.0


def _node_key(kind: str, *parts: Any) -> tuple[Any, ...]:
    return (kind, *parts)


def _decision_stable_key(
        decision: PlacementDecision | OperationDecision) -> tuple[Any, ...]:
    if isinstance(decision, PlacementDecision):
        return (
            "placement",
            decision.arrival_sequence,
            decision.execution_device,
        )
    return (
        "operation",
        decision.arrival_sequence,
        decision.operation_id,
        decision.execution_device,
        decision.resource_id,
    )


@dataclass(frozen=True)
class PNStaticTopology:
    """Immutable, cacheable node/edge index for one E4 configuration."""

    node_keys: tuple[tuple[Any, ...], ...]
    node_type_indices: np.ndarray
    edge_sources: np.ndarray
    edge_targets: np.ndarray
    edge_type_indices: np.ndarray
    node_index: Mapping[tuple[Any, ...], int]
    topology_sha256: str
    graph_schema_sha256: str = E4_PN_GRAPH_SCHEMA_SHA256

    def __post_init__(self) -> None:
        node_types = _readonly(self.node_type_indices, np.int64)
        sources = _readonly(self.edge_sources, np.int64)
        targets = _readonly(self.edge_targets, np.int64)
        edge_types = _readonly(self.edge_type_indices, np.int64)
        if node_types.shape != (len(self.node_keys),):
            raise ValueError("node_type_indices must have shape [N]")
        if not (sources.shape == targets.shape == edge_types.shape):
            raise ValueError("edge topology arrays must have equal shape")
        if sources.ndim != 1:
            raise ValueError("edge topology arrays must be one-dimensional")
        if sources.size and (
                int(sources.min()) < 0 or int(targets.min()) < 0
                or int(sources.max()) >= len(self.node_keys)
                or int(targets.max()) >= len(self.node_keys)):
            raise ValueError("edge endpoint is outside the node table")
        if len(self.node_index) != len(self.node_keys):
            raise ValueError("node index does not cover the node table")
        topology_sha256 = _sha256_text(
            "topology_sha256", self.topology_sha256)
        graph_schema_sha256 = _sha256_text(
            "graph_schema_sha256", self.graph_schema_sha256)
        if graph_schema_sha256 != E4_PN_GRAPH_SCHEMA_SHA256:
            raise ValueError("unsupported PN graph schema")
        object.__setattr__(self, "node_type_indices", node_types)
        object.__setattr__(self, "edge_sources", sources)
        object.__setattr__(self, "edge_targets", targets)
        object.__setattr__(self, "edge_type_indices", edge_types)
        object.__setattr__(self, "node_index", MappingProxyType(dict(self.node_index)))
        object.__setattr__(self, "topology_sha256", topology_sha256)
        object.__setattr__(self, "graph_schema_sha256", graph_schema_sha256)

    @property
    def num_nodes(self) -> int:
        return len(self.node_keys)

    @property
    def num_edges(self) -> int:
        return int(self.edge_sources.shape[0])

    def index(self, kind: str, *parts: Any) -> int:
        key = _node_key(kind, *parts)
        try:
            return int(self.node_index[key])
        except KeyError as exc:
            raise PNProjectionError(f"graph schema lacks node {key!r}") from exc


@dataclass(frozen=True)
class PNCandidateBinding:
    """Non-tensor binding from one numeric row to one exact E4 action."""

    candidate_index: int
    stable_key: tuple[Any, ...]
    exact_decision: PlacementDecision | OperationDecision
    role_node_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        if int(self.candidate_index) < 0:
            raise ValueError("candidate_index must be non-negative")
        if not isinstance(
                self.exact_decision, (PlacementDecision, OperationDecision)):
            raise ValueError("candidate binding requires an exact E4 decision")
        if len(self.role_node_indices) != PN_CANDIDATE_ROLE_COUNT:
            raise ValueError("candidate role binding width is invalid")


@dataclass(frozen=True)
class PNProjectedState:
    """One immutable graph/candidate projection ready for ragged batching."""

    topology: PNStaticTopology
    node_features: np.ndarray
    edge_features: np.ndarray
    candidate_features: np.ndarray
    candidate_node_indices: np.ndarray
    candidate_job_groups: np.ndarray
    candidate_operation_groups: np.ndarray
    candidate_bindings: tuple[PNCandidateBinding, ...]
    candidate_digest: str
    state_digest: str
    stage: RLStage
    graph_schema_sha256: str = E4_PN_GRAPH_SCHEMA_SHA256

    def __post_init__(self) -> None:
        nodes = _readonly(self.node_features, np.float32)
        edges = _readonly(self.edge_features, np.float32)
        candidates = _readonly(self.candidate_features, np.float32)
        roles = _readonly(self.candidate_node_indices, np.int64)
        jobs = _readonly(self.candidate_job_groups, np.int64)
        operations = _readonly(self.candidate_operation_groups, np.int64)
        count = len(self.candidate_bindings)
        if nodes.shape != (self.topology.num_nodes, PN_NODE_FEATURE_DIM):
            raise ValueError("node_features have the wrong graph schema shape")
        if edges.shape != (self.topology.num_edges, PN_EDGE_FEATURE_DIM):
            raise ValueError("edge_features have the wrong graph schema shape")
        if candidates.shape != (count, CANDIDATE_FEATURE_DIM):
            raise ValueError("candidate_features have the wrong schema shape")
        if roles.shape != (count, PN_CANDIDATE_ROLE_COUNT):
            raise ValueError("candidate_node_indices have the wrong shape")
        if jobs.shape != (count,) or operations.shape != (count,):
            raise ValueError("candidate group arrays have the wrong shape")
        if count and (int(roles.min()) < 0
                      or int(roles.max()) >= self.topology.num_nodes):
            raise ValueError("candidate role references an unknown graph node")
        binding_indices = tuple(
            binding.candidate_index for binding in self.candidate_bindings)
        if binding_indices != tuple(range(count)):
            raise ValueError("candidate bindings must be ordered one-to-one")
        if len({binding.stable_key for binding in self.candidate_bindings}) != count:
            raise ValueError("candidate stable keys must be unique")
        graph_schema_sha256 = _sha256_text(
            "graph_schema_sha256", self.graph_schema_sha256)
        candidate_digest = _sha256_text(
            "candidate_digest", self.candidate_digest)
        state_digest = _sha256_text("state_digest", self.state_digest)
        if graph_schema_sha256 != E4_PN_GRAPH_SCHEMA_SHA256:
            raise ValueError("unsupported PN projected graph schema")
        if graph_schema_sha256 != self.topology.graph_schema_sha256:
            raise ValueError("projected graph schema does not match its topology")
        if not np.isfinite(nodes).all() or not np.isfinite(edges).all():
            raise ValueError("PN graph features must be finite")
        if not np.isfinite(candidates).all():
            raise ValueError("candidate features must be finite")
        object.__setattr__(self, "node_features", nodes)
        object.__setattr__(self, "edge_features", edges)
        object.__setattr__(self, "candidate_features", candidates)
        object.__setattr__(self, "candidate_node_indices", roles)
        object.__setattr__(self, "candidate_job_groups", jobs)
        object.__setattr__(self, "candidate_operation_groups", operations)
        object.__setattr__(self, "stage", RLStage(self.stage))
        object.__setattr__(self, "candidate_digest", candidate_digest)
        object.__setattr__(self, "state_digest", state_digest)
        object.__setattr__(self, "graph_schema_sha256", graph_schema_sha256)

    @property
    def num_candidates(self) -> int:
        return len(self.candidate_bindings)


class _TopologyBuilder:
    def __init__(self) -> None:
        self.node_keys: list[tuple[Any, ...]] = []
        self.node_types: list[int] = []
        self.node_index: dict[tuple[Any, ...], int] = {}
        self.edges: set[tuple[int, int, int]] = set()

    def add_node(self, kind: str, *parts: Any) -> int:
        key = _node_key(kind, *parts)
        if key in self.node_index:
            return self.node_index[key]
        try:
            type_index = PN_NODE_TYPES.index(kind)
        except ValueError as exc:
            raise ValueError(f"unknown PN node type: {kind}") from exc
        index = len(self.node_keys)
        self.node_keys.append(key)
        self.node_types.append(type_index)
        self.node_index[key] = index
        return index

    def connect(self, left: int, right: int, relation: str) -> None:
        relation_index = PN_EDGE_TYPES.index(relation)
        self.edges.add((int(left), int(right), relation_index))
        self.edges.add((int(right), int(left), relation_index))

    def freeze(self) -> PNStaticTopology:
        self_type = PN_EDGE_TYPES.index("self")
        for index in range(len(self.node_keys)):
            self.edges.add((index, index, self_type))
        rows = tuple(sorted(self.edges, key=lambda item: (item[0], item[1], item[2])))
        payload = {
            "format": E4_PN_GRAPH_FORMAT,
            "schema_sha256": E4_PN_GRAPH_SCHEMA_SHA256,
            "node_keys": self.node_keys,
            "node_types": self.node_types,
            "edges": rows,
        }
        return PNStaticTopology(
            node_keys=tuple(self.node_keys),
            node_type_indices=np.asarray(self.node_types, dtype=np.int64),
            edge_sources=np.asarray([row[0] for row in rows], dtype=np.int64),
            edge_targets=np.asarray([row[1] for row in rows], dtype=np.int64),
            edge_type_indices=np.asarray([row[2] for row in rows], dtype=np.int64),
            node_index=self.node_index,
            topology_sha256=hashlib.sha256(_canonical_bytes(payload)).hexdigest(),
        )


def _device_accepts_dag(
        config: E4Config, dag: DAGSpec, device: int) -> bool:
    # Job memory multipliers have no positive global lower bound.  Capacity is
    # therefore a dynamic mask, not a safe static-topology pruning rule.
    return config.ready_queue_capacity[device] >= len(dag.sources)


@lru_cache(maxsize=128)
def _compile_static_topology(
        config: E4Config, dags: tuple[DAGSpec, ...]) -> PNStaticTopology:
    builder = _TopologyBuilder()
    global_node = builder.add_node("global")

    for device in range(config.n_devices):
        device_node = builder.add_node("device", device)
        builder.connect(global_node, device_node, "global_device")
    for device in range(config.n_devices):
        for resource in range(config.n_resources):
            resource_node = builder.add_node("resource", device, resource)
            builder.connect(
                builder.add_node("device", device), resource_node,
                "device_resource")
    for source in range(config.n_devices):
        for target in range(config.n_devices):
            if source == target or config.link_bits_per_slot[source][target] <= 0.0:
                continue
            link_node = builder.add_node("link", source, target)
            builder.connect(
                builder.add_node("device", source), link_node, "link_source")
            builder.connect(
                link_node, builder.add_node("device", target), "link_target")

    for dag in dags:
        operation_nodes = []
        for operation in range(dag.n_operations):
            node = builder.add_node("operation", dag.dag_id, operation)
            operation_nodes.append(node)
            builder.connect(global_node, node, "global_dag")
        for source, target in dag.edges:
            dependency = builder.add_node(
                "dependency", dag.dag_id, source, target)
            builder.connect(
                operation_nodes[source], dependency, "dependency_source")
            builder.connect(
                dependency, operation_nodes[target], "dependency_target")
        for origin in range(config.n_devices):
            for target in config.feasible_devices(origin):
                if not _device_accepts_dag(config, dag, target):
                    continue
                transition = builder.add_node(
                    "placement_transition", dag.dag_id, origin, target)
                builder.connect(
                    transition, builder.add_node("device", origin),
                    "placement_origin")
                builder.connect(
                    transition, builder.add_node("device", target),
                    "placement_target")
                for source_operation in dag.sources:
                    builder.connect(
                        transition, operation_nodes[source_operation],
                        "placement_dag")
                if origin != target:
                    for source, destination in ((origin, target), (target, origin)):
                        key = _node_key("link", source, destination)
                        if key in builder.node_index:
                            builder.connect(
                                transition, builder.node_index[key],
                                "placement_link")
        for operation, slots in enumerate(dag.operation_slots):
            for device in range(config.n_devices):
                for resource, busy_slots in enumerate(slots):
                    if busy_slots is None:
                        continue
                    transition = builder.add_node(
                        "operation_transition", dag.dag_id, operation,
                        device, resource)
                    builder.connect(
                        transition, operation_nodes[operation],
                        "operation_template")
                    builder.connect(
                        transition, builder.add_node("device", device),
                        "operation_device")
                    builder.connect(
                        transition, builder.add_node("resource", device, resource),
                        "operation_resource")
    return builder.freeze()


def static_topology_cache_info() -> Any:
    """Expose cache statistics for profiling/tests without exposing mutation."""

    return _compile_static_topology.cache_info()


def clear_static_topology_cache() -> None:
    """Clear the bounded topology cache; intended for isolated tests only."""

    _compile_static_topology.cache_clear()


class PNGraphProjector:
    """Pure E4 observation -> deterministic PN graph projection."""

    def __init__(self, config: E4Config, dags: Sequence[DAGSpec]) -> None:
        rows = tuple(sorted(tuple(dags), key=lambda item: item.dag_id))
        if not rows or len({dag.dag_id for dag in rows}) != len(rows):
            raise ValueError("PNGraphProjector requires unique DAG specifications")
        if any(dag.n_resources != config.n_resources for dag in rows):
            raise ValueError("DAG resources must match E4Config")
        self.config = config
        self.dags = rows
        self._dag_by_id = MappingProxyType({dag.dag_id: dag for dag in rows})
        self.feature_context = E4FeatureContext.from_dags(rows)
        self.topology = _compile_static_topology(config, rows)

    @classmethod
    def from_environment(cls, env: Any) -> "PNGraphProjector":
        return cls(env.config, tuple(env.dags.values()))

    def _validate_view(self, observation: RLObservation) -> None:
        view = observation.view
        devices = self.config.n_devices
        resources = self.config.n_resources
        if len(view.battery) != devices or len(view.compute_busy) != devices:
            raise PNProjectionError("observation device count changed")
        if any(len(row) != resources for row in view.compute_busy):
            raise PNProjectionError("observation resource count changed")
        if (view.link_rates != self.config.link_bits_per_slot
                or view.link_latency_slots
                != (self.config.link_latency_slots or ())):
            raise PNProjectionError("observation network profile changed")
        if (len(view.compute_rate) != devices
                or any(len(row) != resources for row in view.compute_rate)):
            raise PNProjectionError("observation compute-rate shape changed")
        if (len(view.resource_available) != devices
                or any(len(row) != resources
                       for row in view.resource_available)):
            raise PNProjectionError("observation availability shape changed")
        if view.compute_rate != self.config.compute_rate:
            raise PNProjectionError("observation compute rates changed")
        if view.resource_available != self.config.resource_available:
            raise PNProjectionError("observation resource availability changed")
        if view.resource_types != self.config.resource_types:
            raise PNProjectionError("observation resource metadata changed")
        if view.memory_bandwidth != self.config.memory_bandwidth:
            raise PNProjectionError("observation memory bandwidth changed")
        if view.battery_capacity != self.config.battery_capacity:
            raise PNProjectionError("observation battery capacity changed")
        if (view.energy_arrival_per_slot
                != self.config.energy_arrival_per_slot):
            raise PNProjectionError("observation energy-arrival profile changed")
        if len(view.memory_capacity) != devices or len(view.memory_available) != devices:
            raise PNProjectionError("observation memory device count changed")
        for device, (capacity, available) in enumerate(zip(
                view.memory_capacity, view.memory_available)):
            try:
                capacity = float(capacity)
                available = float(available)
            except (TypeError, ValueError) as exc:
                raise PNProjectionError(
                    "observation memory state must have shape [D]") from exc
            configured = (self.config.memory_capacity or ())[device]
            if not (
                    capacity_allows(configured, capacity)
                    and capacity_allows(capacity, configured)):
                raise PNProjectionError(
                    f"observation memory capacity changed for device {device}")
            if not capacity_allows(capacity, 0.0) or capacity <= 0.0:
                raise PNProjectionError(
                    f"observation memory capacity is invalid for device {device}")
            if (not capacity_allows(available, 0.0)
                    or not capacity_allows(capacity, available)):
                raise PNProjectionError(
                    f"observation shared-memory state is invalid for device {device}")
        if len(observation.load.lambda_i) != devices:
            raise PNProjectionError("load vector does not match the graph")

    def _candidate_binding(
            self, observation: RLObservation, candidate: RLCandidate,
            candidate_index: int, jobs: Mapping[str, Any]) -> PNCandidateBinding:
        decision = candidate.exact_decision
        if not isinstance(decision, (PlacementDecision, OperationDecision)):
            raise PNProjectionError("controllable candidate lacks an exact decision")
        if candidate.forced:
            raise PNProjectionError("controllable candidate cannot be forced")
        if tuple(candidate.stable_key) != _decision_stable_key(decision):
            raise PNProjectionError(
                "candidate stable key does not match its exact decision")
        try:
            job = jobs[decision.job_id]
        except KeyError as exc:
            raise PNProjectionError("candidate references an unknown Job") from exc
        topology = self.topology
        global_node = topology.index("global")
        origin = int(job.origin_device)
        target = int(decision.execution_device)
        if isinstance(decision, PlacementDecision):
            transition = topology.index(
                "placement_transition", job.dag_id, origin, target)
            resource = global_node
            operation = global_node
            if origin == target:
                input_link = result_link = global_node
            else:
                input_link = topology.index("link", origin, target)
                result_link = topology.index("link", target, origin)
        else:
            transition = topology.index(
                "operation_transition", job.dag_id, decision.operation_id,
                target, decision.resource_id)
            resource = topology.index(
                "resource", target, decision.resource_id)
            operation = topology.index(
                "operation", job.dag_id, decision.operation_id)
            input_link = result_link = global_node
        roles = (
            transition,
            topology.index("device", origin),
            topology.index("device", target),
            resource,
            operation,
            input_link,
            result_link,
        )
        return PNCandidateBinding(
            candidate_index=candidate_index,
            stable_key=tuple(candidate.stable_key),
            exact_decision=decision,
            role_node_indices=roles,
        )

    def project(self, observation: RLObservation) -> PNProjectedState:
        if not isinstance(observation, RLObservation):
            raise TypeError("project requires an RLObservation")
        try:
            supplied_digest = candidate_support_digest(
                observation.stage,
                observation.epoch,
                observation.candidates,
            )
        except (AttributeError, IndexError, TypeError, ValueError) as exc:
            raise PNProjectionError(
                "observation candidate support is malformed"
            ) from exc
        if supplied_digest != observation.candidate_digest:
            raise PNProjectionError(
                "observation candidate digest does not authenticate its support")
        self._validate_view(observation)
        packed = pack_observation(observation, self.feature_context)
        jobs = {job.job_id: job for job in observation.view.jobs}
        if len(jobs) != len(observation.view.jobs):
            raise PNProjectionError("observation contains duplicate Job IDs")
        bindings = tuple(
            self._candidate_binding(observation, candidate, index, jobs)
            for index, candidate in enumerate(observation.candidates)
        ) if observation.controllable else ()
        if len(bindings) != packed.num_candidates:
            raise PNProjectionError("candidate packing and exact support diverged")
        transition_counts: dict[int, int] = {}
        for binding in bindings:
            transition = binding.role_node_indices[0]
            transition_counts[transition] = transition_counts.get(transition, 0) + 1
        node_features = self._node_features(observation, transition_counts)
        edge_features = self._edge_features(node_features)
        return PNProjectedState(
            topology=self.topology,
            node_features=node_features,
            edge_features=edge_features,
            candidate_features=packed.candidate_features,
            candidate_node_indices=np.asarray(
                [binding.role_node_indices for binding in bindings],
                dtype=np.int64).reshape(-1, PN_CANDIDATE_ROLE_COUNT),
            candidate_job_groups=packed.candidate_job_groups,
            candidate_operation_groups=packed.candidate_operation_groups,
            candidate_bindings=bindings,
            candidate_digest=observation.candidate_digest,
            state_digest=observation.state_digest,
            stage=observation.stage,
        )

    def _node_features(
            self, observation: RLObservation,
            transition_counts: Mapping[int, int]) -> np.ndarray:
        view = observation.view
        topology = self.topology
        result = np.zeros(
            (topology.num_nodes, PN_NODE_FEATURE_DIM), dtype=np.float32)
        result[np.arange(topology.num_nodes), topology.node_type_indices] = 1.0
        value_offset = len(PN_NODE_TYPES)
        column = {name: value_offset + index
                  for index, name in enumerate(PN_NODE_VALUE_FEATURES)}
        result[:, column["bias"]] = 1.0
        result[:, column["time_log1p"]] = _log1p(view.time)

        live_jobs = tuple(job for job in view.jobs if job.live_token)
        jobs_by_dag = {
            dag.dag_id: tuple(job for job in live_jobs if job.dag_id == dag.dag_id)
            for dag in self.dags
        }
        all_slacks = [job.absolute_deadline - view.time for job in live_jobs]
        global_index = topology.index("global")
        accounting = view.accounting
        global_values = {
            "enabled": 1.0,
            "population_log1p": _log1p(len(live_jobs)),
            "slack_min_signed_log1p": _signed_log1p(min(all_slacks)) if all_slacks else 0.0,
            "slack_mean_signed_log1p": _signed_log1p(_mean(all_slacks)),
            "capacity_log1p": _log1p(accounting.admitted),
            "available_log1p": _log1p(accounting.pending),
            "utilization": _fraction(
                accounting.completed + accounting.violated,
                accounting.admitted),
            "candidate_count_log1p": _log1p(len(observation.candidates)),
            "ready_fraction": _fraction(
                sum(bool(job.ready_operations) for job in live_jobs), len(live_jobs)),
            "running_fraction": _fraction(
                sum(bool(job.running_operations) for job in live_jobs), len(live_jobs)),
            "completed_fraction": _fraction(accounting.completed, accounting.admitted),
            "eta": observation.load.eta,
            "deadline_budget_log1p": _log1p(_mean([
                job.absolute_deadline - job.arrival_time for job in live_jobs])),
        }
        self._write_values(result, global_index, column, global_values)

        for device in range(self.config.n_devices):
            index = topology.index("device", device)
            related = tuple(job for job in live_jobs if (
                job.origin_device == device or job.execution_device == device))
            slacks = [job.absolute_deadline - view.time for job in related]
            memory_pressure = 1.0 - _fraction(
                view.memory_available[device], view.memory_capacity[device])
            outgoing_links = [target for target in range(self.config.n_devices)
                              if self.config.link_bits_per_slot[device][target] > 0.0]
            values = {
                "enabled": 1.0,
                "population_log1p": _log1p(len(related)),
                "slack_min_signed_log1p": _signed_log1p(min(slacks)) if slacks else 0.0,
                "slack_mean_signed_log1p": _signed_log1p(_mean(slacks)),
                "capacity_log1p": _log1p(self.config.battery_capacity[device]),
                "available_log1p": _log1p(view.battery[device]),
                "utilization": 1.0 - _fraction(
                    view.battery[device], self.config.battery_capacity[device]),
                "busy_fraction": _mean([
                    float(value) for value, enabled in zip(
                        view.compute_busy[device],
                        view.resource_available[device]) if enabled]),
                "queue_log1p": _log1p(view.ready_queue_lengths[device]),
                "battery_fraction": _fraction(
                    view.battery[device], self.config.battery_capacity[device]),
                "spent_energy_log1p": _log1p(view.spent_energy[device]),
                "candidate_count_log1p": _log1p(sum(
                    count for node, count in transition_counts.items()
                    if self._transition_targets_device(
                        topology.node_keys[node], device))),
                "lambda_over_reference": (
                    observation.load.lambda_i[device] / observation.load.lambda_ref),
                "eta": observation.load.eta,
                "link_busy_fraction": _mean([
                    float(view.link_busy[device][target]) for target in outgoing_links]),
                "memory_pressure": memory_pressure,
                "memory_bandwidth_enabled": float(
                    view.memory_bandwidth is not None),
                "memory_bandwidth_log1p": _log1p(
                    0.0 if view.memory_bandwidth is None
                    else view.memory_bandwidth[device]),
                "battery_capacity_log1p": _log1p(
                    view.battery_capacity[device]),
                "energy_arrival_log1p": _log1p(
                    view.energy_arrival_per_slot[device]),
            }
            self._write_values(result, index, column, values)

        for device in range(self.config.n_devices):
            for resource in range(self.config.n_resources):
                index = topology.index("resource", device, resource)
                capacity = view.memory_capacity[device]
                available = view.memory_available[device]
                self._write_values(result, index, column, {
                    "enabled": float(
                        view.resource_available[device][resource]
                        and not view.compute_busy[device][resource]
                        and capacity_allows(available, 0.0)),
                    "capacity_log1p": _log1p(capacity),
                    "available_log1p": _log1p(available),
                    "utilization": 1.0 - _fraction(available, capacity),
                    "busy_fraction": float(view.compute_busy[device][resource]),
                    "energy_log1p": _log1p(
                        view.compute_energy_per_slot[device][resource]),
                    "battery_fraction": _fraction(
                        view.battery[device], self.config.battery_capacity[device]),
                    "lambda_over_reference": (
                        observation.load.lambda_i[device] / observation.load.lambda_ref),
                    "eta": observation.load.eta,
                    "memory_pressure": 1.0 - _fraction(available, capacity),
                    "compute_rate_log1p": _log1p(
                        view.compute_rate[device][resource]),
                    "resource_available": float(
                        view.resource_available[device][resource]),
                    "memory_bandwidth_enabled": float(
                        view.memory_bandwidth is not None),
                    "memory_bandwidth_log1p": _log1p(
                        0.0 if view.memory_bandwidth is None
                        else view.memory_bandwidth[device]),
                    "battery_capacity_log1p": _log1p(
                        view.battery_capacity[device]),
                    "energy_arrival_log1p": _log1p(
                        view.energy_arrival_per_slot[device]),
                })

        for source in range(self.config.n_devices):
            for target in range(self.config.n_devices):
                key = _node_key("link", source, target)
                if key not in topology.node_index:
                    continue
                index = topology.node_index[key]
                self._write_values(result, index, column, {
                    "enabled": float(not view.link_busy[source][target]),
                    "capacity_log1p": _log1p(1.0),
                    "available_log1p": float(not view.link_busy[source][target]),
                    "utilization": float(view.link_busy[source][target]),
                    "busy_fraction": float(view.link_busy[source][target]),
                    "queue_log1p": _log1p(view.link_queue_lengths[source][target]),
                    "rate_log1p": _log1p(view.link_rates[source][target]),
                    "latency_log1p": _log1p(
                        view.link_latency_slots[source][target]),
                    "energy_log1p": _log1p(
                        self.config.tx_energy_per_slot[source][target]
                        + (self.config.rx_energy_per_slot or ())[source][target]),
                    "lambda_over_reference": (
                        observation.load.lambda_i[source] / observation.load.lambda_ref),
                    "eta": observation.load.eta,
                    "link_busy_fraction": float(view.link_busy[source][target]),
                })

        for dag in self.dags:
            dag_jobs = jobs_by_dag[dag.dag_id]
            dag_slacks = [job.absolute_deadline - view.time for job in dag_jobs]
            for operation, slots in enumerate(dag.operation_slots):
                index = topology.index("operation", dag.dag_id, operation)
                supported = [float(value) for value in slots if value is not None]
                ready = sum(operation in job.ready_operations for job in dag_jobs)
                running = sum(operation in job.running_operations for job in dag_jobs)
                completed = sum(operation in job.completed_operations for job in dag_jobs)
                predecessors = dag.predecessors[operation]
                successors = dag.successors[operation]
                self._write_values(result, index, column, {
                    "enabled": float(bool(ready)),
                    "population_log1p": _log1p(len(dag_jobs)),
                    "slack_min_signed_log1p": (
                        _signed_log1p(min(dag_slacks)) if dag_slacks else 0.0),
                    "slack_mean_signed_log1p": _signed_log1p(_mean(dag_slacks)),
                    "duration_min_log1p": _log1p(min(supported)),
                    "duration_mean_log1p": _log1p(_mean(supported)),
                    "duration_max_log1p": _log1p(max(supported)),
                    "memory_demand_log1p": _log1p(dag.memory_demand[operation]),
                    "indegree_log1p": _log1p(len(predecessors)),
                    "outdegree_log1p": _log1p(len(successors)),
                    "source_flag": float(not predecessors),
                    "sink_flag": float(not successors),
                    "candidate_count_log1p": _log1p(sum(
                        count for node, count in transition_counts.items()
                        if topology.node_keys[node][:3] == (
                            "operation_transition", dag.dag_id, operation))),
                    "ready_fraction": _fraction(ready, len(dag_jobs)),
                    "running_fraction": _fraction(running, len(dag_jobs)),
                    "completed_fraction": _fraction(completed, len(dag_jobs)),
                    "eta": observation.load.eta,
                    "deadline_budget_log1p": _log1p(_mean([
                        job.absolute_deadline - job.arrival_time for job in dag_jobs])),
                })
            for source, target in dag.edges:
                index = topology.index("dependency", dag.dag_id, source, target)
                tokens = sum((source, target) in job.edge_tokens for job in dag_jobs)
                self._write_values(result, index, column, {
                    "enabled": float(bool(tokens)),
                    "population_log1p": _log1p(len(dag_jobs)),
                    "token_count_log1p": _log1p(tokens),
                    "ready_fraction": _fraction(sum(
                        target in job.ready_operations for job in dag_jobs), len(dag_jobs)),
                    "running_fraction": _fraction(sum(
                        target in job.running_operations for job in dag_jobs), len(dag_jobs)),
                    "completed_fraction": _fraction(sum(
                        target in job.completed_operations for job in dag_jobs), len(dag_jobs)),
                    "eta": observation.load.eta,
                })

        for index, key in enumerate(topology.node_keys):
            kind = key[0]
            count = int(transition_counts.get(index, 0))
            if kind == "placement_transition":
                _, dag_id, origin, target = key
                dag = self._dag_by_id[dag_id]
                dag_jobs = tuple(job for job in jobs_by_dag[dag_id]
                                 if job.origin_device == origin
                                 and job.phase == JobPhase.UNPLACED)
                slacks = [job.absolute_deadline - view.time for job in dag_jobs]
                capacity = view.memory_capacity[target]
                available = view.memory_available[target]
                target_memory_pressure = 1.0 - _fraction(available, capacity)
                effective_durations = []
                profile_compute_feasible = True
                for operation, row in enumerate(dag.operation_slots):
                    options = [
                        effective_operation_busy_slots(
                            self.config,
                            device=target,
                            resource=resource,
                            base_slots=base_slots,
                            memory_demand=dag.memory_demand[operation])
                        for resource, base_slots in enumerate(row)
                        if (base_slots is not None
                            and view.resource_available[target][resource])]
                    if not options:
                        profile_compute_feasible = False
                        break
                    effective_durations.append(min(options))
                self._write_values(result, index, column, {
                    "enabled": float(
                        bool(count)
                        and profile_compute_feasible),
                    "population_log1p": _log1p(len(dag_jobs)),
                    "slack_min_signed_log1p": (
                        _signed_log1p(min(slacks)) if slacks else 0.0),
                    "slack_mean_signed_log1p": _signed_log1p(_mean(slacks)),
                    "busy_fraction": _mean([
                        float(busy) for busy, available in zip(
                            view.compute_busy[target],
                            view.resource_available[target])
                        if available]),
                    "queue_log1p": _log1p(view.ready_queue_lengths[target]),
                    "capacity_log1p": _log1p(capacity),
                    "available_log1p": _log1p(available),
                    "utilization": target_memory_pressure,
                    "duration_min_log1p": _log1p(sum(effective_durations)),
                    "memory_demand_log1p": _log1p(max(dag.memory_demand)),
                    "local_flag": float(origin == target),
                    "candidate_count_log1p": _log1p(count),
                    "lambda_over_reference": (
                        observation.load.lambda_i[target] / observation.load.lambda_ref),
                    "eta": observation.load.eta,
                    "memory_pressure": target_memory_pressure,
                })
            elif kind == "operation_transition":
                _, dag_id, operation, device, resource = key
                dag = self._dag_by_id[dag_id]
                base_duration = dag.operation_slots[operation][resource]
                if base_duration is None:
                    raise PNProjectionError("operation transition has no duration")
                resource_available = view.resource_available[device][resource]
                duration = (
                    effective_operation_busy_slots(
                        self.config,
                        device=device,
                        resource=resource,
                        base_slots=base_duration,
                        memory_demand=dag.memory_demand[operation])
                    if resource_available else 0)
                capacity = view.memory_capacity[device]
                available = view.memory_available[device]
                self._write_values(result, index, column, {
                    "enabled": float(bool(count)),
                    "capacity_log1p": _log1p(capacity),
                    "available_log1p": _log1p(available),
                    "utilization": 1.0 - _fraction(available, capacity),
                    "busy_fraction": float(view.compute_busy[device][resource]),
                    "duration_min_log1p": _log1p(duration),
                    "duration_mean_log1p": _log1p(duration),
                    "duration_max_log1p": _log1p(duration),
                    "memory_demand_log1p": _log1p(dag.memory_demand[operation]),
                    "energy_log1p": _log1p(
                        duration * view.compute_energy_per_slot[device][resource]),
                    "candidate_count_log1p": _log1p(count),
                    "lambda_over_reference": (
                        observation.load.lambda_i[device] / observation.load.lambda_ref),
                    "eta": observation.load.eta,
                    "memory_pressure": 1.0 - _fraction(available, capacity),
                    "compute_rate_log1p": _log1p(
                        view.compute_rate[device][resource]),
                    "resource_available": float(
                        resource_available),
                    "memory_bandwidth_enabled": float(
                        view.memory_bandwidth is not None),
                    "memory_bandwidth_log1p": _log1p(
                        0.0 if view.memory_bandwidth is None
                        else view.memory_bandwidth[device]),
                })
        return result

    @staticmethod
    def _transition_targets_device(
            key: tuple[Any, ...], device: int) -> bool:
        if key[0] == "placement_transition":
            return int(key[2]) == device or int(key[3]) == device
        if key[0] == "operation_transition":
            return int(key[3]) == device
        return False

    @staticmethod
    def _write_values(
            result: np.ndarray, row: int, columns: Mapping[str, int],
            values: Mapping[str, float]) -> None:
        for name, value in values.items():
            result[row, columns[name]] = float(value)

    def _edge_features(self, node_features: np.ndarray) -> np.ndarray:
        topology = self.topology
        result = np.zeros(
            (topology.num_edges, PN_EDGE_FEATURE_DIM), dtype=np.float32)
        result[np.arange(topology.num_edges), topology.edge_type_indices] = 1.0
        offset = len(PN_EDGE_TYPES)
        columns = {name: offset + index
                   for index, name in enumerate(PN_EDGE_VALUE_FEATURES)}
        result[:, columns["bias"]] = 1.0
        node_offset = len(PN_NODE_TYPES)
        node_columns = {name: node_offset + index
                        for index, name in enumerate(PN_NODE_VALUE_FEATURES)}
        for edge, (source, target) in enumerate(zip(
                topology.edge_sources, topology.edge_targets)):
            source = int(source)
            target = int(target)
            result[edge, columns["enabled"]] = min(
                node_features[source, node_columns["enabled"]],
                node_features[target, node_columns["enabled"]])
            for edge_name, node_name in (
                    ("busy", "busy_fraction"),
                    ("queue_log1p", "queue_log1p"),
                    ("rate_log1p", "rate_log1p"),
                    ("latency_log1p", "latency_log1p"),
                    ("duration_log1p", "duration_mean_log1p"),
                    ("memory_demand_log1p", "memory_demand_log1p"),
                    ("token_count_log1p", "token_count_log1p")):
                result[edge, columns[edge_name]] = max(
                    node_features[source, node_columns[node_name]],
                    node_features[target, node_columns[node_name]])
        return result


__all__ = [
    "E4_PN_GRAPH_FORMAT",
    "E4_PN_GRAPH_SCHEMA_SHA256",
    "PN_CANDIDATE_ROLE_COUNT",
    "PN_CANDIDATE_ROLE_NAMES",
    "PN_JOB_PROFILE_CANDIDATE_FEATURE_NAMES",
    "PN_EDGE_FEATURE_DIM",
    "PN_EDGE_FEATURE_NAMES",
    "PN_EDGE_TYPES",
    "PN_NODE_FEATURE_DIM",
    "PN_NODE_FEATURE_NAMES",
    "PN_NODE_TYPES",
    "PNCandidateBinding",
    "PNGraphProjector",
    "PNProjectedState",
    "PNProjectionError",
    "PNStaticTopology",
    "clear_static_topology_cache",
    "static_topology_cache_info",
]
