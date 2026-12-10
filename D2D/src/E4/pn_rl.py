"""Shared encoder contract for E4 learned policies.

The environment and :mod:`rl_adapter` remain the owners of exact decisions.
This module only selects the numeric representation stored by rollouts/replay:
the historical flat MLP features or the deterministic PN graph projection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
import torch

from .pn_graph import (
    E4_PN_GRAPH_SCHEMA_SHA256,
    PN_EDGE_FEATURE_DIM,
    PN_EDGE_TYPES,
    PN_EDGE_VALUE_FEATURES,
    PN_NODE_TYPES,
    PN_NODE_VALUE_FEATURES,
    PNGraphProjector,
    PNProjectedState,
)
from .pn_gat import PNGraphTensorBatch, batch_projected_states
from .rl_adapter import RLObservation, RLStage, RLTransition
from .rl_features import (
    E4FeatureContext,
    PackedRLState,
    RaggedCandidateBatch,
    batch_packed_states,
    pack_observation,
)


E4_LEARNED_ENCODERS = ("pn-gat", "mlp")
E4_DEFAULT_FORMAL_ENCODER = "pn-gat"
E4_ENCODER_CONTRACT_FORMAT = "e4-learned-encoder-contract-v1"
COMPACT_PN_STATE_METADATA_BUDGET_BYTES = 4096

@dataclass(frozen=True)
class CompactPNTopology:
    num_nodes: int
    edge_sources: np.ndarray
    edge_targets: np.ndarray
    edge_type_indices: np.ndarray
    topology_sha256: str
    graph_schema_sha256: str

    @property
    def num_edges(self) -> int:
        return int(self.edge_sources.shape[0])


_COMPACT_TOPOLOGY_CACHE: dict[str, CompactPNTopology] = {}


def _compact_topology(value: object) -> CompactPNTopology:
    digest = str(getattr(value, "topology_sha256"))
    cached = _COMPACT_TOPOLOGY_CACHE.get(digest)
    if cached is not None:
        return cached
    readonly = []
    for name in ("edge_sources", "edge_targets", "edge_type_indices"):
        array = np.asarray(getattr(value, name), dtype=np.int64).copy()
        array.setflags(write=False)
        readonly.append(array)
    compact = CompactPNTopology(
        num_nodes=int(getattr(value, "num_nodes")),
        edge_sources=readonly[0],
        edge_targets=readonly[1],
        edge_type_indices=readonly[2],
        topology_sha256=digest,
        graph_schema_sha256=str(getattr(value, "graph_schema_sha256")),
    )
    _COMPACT_TOPOLOGY_CACHE[digest] = compact
    return compact


@dataclass(frozen=True)
class CompactPNState:
    """Replay-safe PN state with derived edge features omitted.

    Static topology objects are cache-shared between states. Dynamic edge
    features are deterministic functions of topology and node features. Exact
    candidate bindings remain on the online :class:`PNProjectedState`; replay
    needs only the numeric candidate rows and their opaque support digests.
    """

    topology: CompactPNTopology
    node_features: np.ndarray
    candidate_features: np.ndarray
    candidate_node_indices: np.ndarray
    candidate_job_groups: np.ndarray
    candidate_operation_groups: np.ndarray
    candidate_digest: str
    state_digest: str
    stage: RLStage
    graph_schema_sha256: str = E4_PN_GRAPH_SCHEMA_SHA256

    @classmethod
    def from_projected(cls, value: PNProjectedState) -> "CompactPNState":
        return cls(
            topology=_compact_topology(value.topology),
            node_features=value.node_features,
            candidate_features=value.candidate_features,
            candidate_node_indices=value.candidate_node_indices,
            candidate_job_groups=value.candidate_job_groups,
            candidate_operation_groups=value.candidate_operation_groups,
            candidate_digest=value.candidate_digest,
            state_digest=value.state_digest,
            stage=value.stage,
            graph_schema_sha256=value.graph_schema_sha256,
        )

    @property
    def num_candidates(self) -> int:
        return int(self.candidate_features.shape[0])

    @property
    def compact_nbytes(self) -> int:
        array_bytes = int(sum(value.nbytes for value in (
            self.node_features,
            self.candidate_features,
            self.candidate_node_indices,
            self.candidate_job_groups,
            self.candidate_operation_groups,
        )))
        # This is a conservative budget estimate, not allocator-specific RSS.
        # Candidate payloads are entirely array-backed; the fixed allowance
        # covers ndarray headers, dataclass fields, digests, and enum metadata.
        return array_bytes + COMPACT_PN_STATE_METADATA_BUDGET_BYTES

    @property
    def topology_nbytes(self) -> int:
        return int(sum(value.nbytes for value in (
            self.topology.edge_sources,
            self.topology.edge_targets,
            self.topology.edge_type_indices,
        )))

    @property
    def edge_features(self) -> np.ndarray:
        """Reconstruct derived dynamic edge rows only for the current batch."""
        topology = self.topology
        result = np.zeros(
            (topology.num_edges, PN_EDGE_FEATURE_DIM), dtype=np.float32)
        result[np.arange(topology.num_edges), topology.edge_type_indices] = 1.0
        edge_offset = len(PN_EDGE_TYPES)
        edge_columns = {
            name: edge_offset + index
            for index, name in enumerate(PN_EDGE_VALUE_FEATURES)}
        result[:, edge_columns["bias"]] = 1.0
        node_offset = len(PN_NODE_TYPES)
        node_columns = {
            name: node_offset + index
            for index, name in enumerate(PN_NODE_VALUE_FEATURES)}
        sources = topology.edge_sources
        targets = topology.edge_targets
        result[:, edge_columns["enabled"]] = np.minimum(
            self.node_features[sources, node_columns["enabled"]],
            self.node_features[targets, node_columns["enabled"]])
        for edge_name, node_name in (
                ("busy", "busy_fraction"),
                ("queue_log1p", "queue_log1p"),
                ("rate_log1p", "rate_log1p"),
                ("duration_log1p", "duration_mean_log1p"),
                ("memory_demand_log1p", "memory_demand_log1p"),
                ("token_count_log1p", "token_count_log1p")):
            result[:, edge_columns[edge_name]] = np.maximum(
                self.node_features[sources, node_columns[node_name]],
                self.node_features[targets, node_columns[node_name]])
        return result


LearnedRLState: TypeAlias = PackedRLState | PNProjectedState | CompactPNState
LearnedTensorBatch: TypeAlias = RaggedCandidateBatch | PNGraphTensorBatch


def normalize_encoder(value: str) -> str:
    encoder = str(value).strip().lower()
    if encoder not in E4_LEARNED_ENCODERS:
        raise ValueError(
            f"encoder must be one of {E4_LEARNED_ENCODERS}, got {value!r}")
    return encoder


def project_observation(
        observation: RLObservation, feature_context: E4FeatureContext, *,
        encoder: str,
        pn_projector: PNGraphProjector | None = None) -> LearnedRLState:
    """Return the exact numeric state for one frozen observation.

    The PN projector retains opaque Job IDs only in non-tensor candidate
    bindings.  ``pack_observation`` and the PN projection share the same
    candidate feature schema and exact candidate order.
    """

    resolved = normalize_encoder(encoder)
    if resolved == "mlp":
        return pack_observation(observation, feature_context)
    if pn_projector is None:
        raise ValueError("pn-gat encoding requires a PNGraphProjector")
    projected = pn_projector.project(observation)
    if projected.graph_schema_sha256 != E4_PN_GRAPH_SCHEMA_SHA256:
        raise ValueError("PN projection uses an unknown graph schema")
    return CompactPNState.from_projected(projected)


def batch_learned_states(
        states: tuple[LearnedRLState, ...] | list[LearnedRLState],
        device: torch.device | str) -> LearnedTensorBatch:
    rows = tuple(states)
    if not rows:
        raise ValueError("cannot batch zero learned states")
    if all(isinstance(state, PackedRLState) for state in rows):
        return batch_packed_states(rows, device)
    if all(isinstance(state, (PNProjectedState, CompactPNState)) for state in rows):
        return batch_projected_states(rows, device)
    raise TypeError("one learned batch cannot mix mlp and pn-gat states")


def encoder_contract(
        encoder: str, *, topology_sha256: tuple[str, ...] = ()) -> dict[str, object]:
    resolved = normalize_encoder(encoder)
    topologies = tuple(sorted(set(str(value) for value in topology_sha256)))
    if resolved == "pn-gat":
        if not topologies:
            raise ValueError("pn-gat contract requires at least one topology SHA256")
        if any(len(value) != 64 for value in topologies):
            raise ValueError("PN topology identifiers must be SHA256 values")
    elif topologies:
        raise ValueError("mlp encoder contract cannot contain PN topologies")
    return {
        "format": E4_ENCODER_CONTRACT_FORMAT,
        "encoder": resolved,
        "pn_graph_schema_sha256": (
            E4_PN_GRAPH_SCHEMA_SHA256 if resolved == "pn-gat" else None),
        "topology_sha256": list(topologies),
    }


def compact_state_nbytes(state: LearnedRLState) -> int:
    if isinstance(state, CompactPNState):
        return state.compact_nbytes
    if isinstance(state, PNProjectedState):
        return int(sum(value.nbytes for value in (
            state.node_features, state.edge_features,
            state.candidate_features, state.candidate_node_indices,
            state.candidate_job_groups, state.candidate_operation_groups)))
    return int(sum(value.nbytes for value in (
        state.state_features, state.candidate_features,
        state.candidate_job_groups, state.candidate_operation_groups)))


def project_transition_states(
        transition: RLTransition, feature_context: E4FeatureContext, *,
        encoder: str, pn_projector: PNGraphProjector | None,
        previous_next_state: LearnedRLState | None,
        previous_next_digest: str | None,
        ) -> tuple[LearnedRLState, LearnedRLState]:
    current = previous_next_state
    if (current is None
            or previous_next_digest != transition.observation.state_digest
            or current.candidate_digest != transition.observation.candidate_digest):
        current = project_observation(
            transition.observation, feature_context,
            encoder=encoder, pn_projector=pn_projector)
    following = project_observation(
        transition.next_observation, feature_context,
        encoder=encoder, pn_projector=pn_projector)
    return current, following


def replay_memory_upper_bound(
        *, replay_capacity: int, maximum_state_nbytes: int,
        topology_nbytes: int = 0, transition_overhead_bytes: int = 512) -> int:
    """Fail-closed replay estimate for the configured capacity.

    The implementation reuses adjacent states, but episode boundaries and
    checkpoint sessions can interrupt that chain.  The gate therefore budgets
    two states per transition; actual residency is normally close to ``C+1``.
    Candidate high-water marks are rechecked before every insertion.
    """
    capacity = int(replay_capacity)
    state_bytes = int(maximum_state_nbytes)
    if capacity <= 0 or state_bytes < 0:
        raise ValueError("replay memory estimate inputs are invalid")
    return int(
        2 * capacity * state_bytes
        + capacity * int(transition_overhead_bytes)
        + int(topology_nbytes))


def replay_memory_adjacent_reuse_estimate(
        *, replay_capacity: int, maximum_state_nbytes: int,
        topology_nbytes: int = 0, transition_overhead_bytes: int = 512) -> int:
    capacity = int(replay_capacity)
    state_bytes = int(maximum_state_nbytes)
    if capacity <= 0 or state_bytes < 0:
        raise ValueError("replay memory estimate inputs are invalid")
    return int(
        (capacity + 1) * state_bytes
        + capacity * int(transition_overhead_bytes)
        + int(topology_nbytes))


__all__ = [
    "E4_DEFAULT_FORMAL_ENCODER",
    "E4_ENCODER_CONTRACT_FORMAT",
    "E4_LEARNED_ENCODERS",
    "COMPACT_PN_STATE_METADATA_BUDGET_BYTES",
    "CompactPNState",
    "CompactPNTopology",
    "LearnedRLState",
    "LearnedTensorBatch",
    "batch_learned_states",
    "compact_state_nbytes",
    "encoder_contract",
    "normalize_encoder",
    "project_observation",
    "project_transition_states",
    "replay_memory_upper_bound",
    "replay_memory_adjacent_reuse_estimate",
]
