"""Stage-generic bounded Job-choice headroom primitives for G3.

This module owns only replay-safe oracle mechanics.  A runner remains
responsible for data-family construction, sampling, multiprocessing, admission,
and aggregate reporting.

At every placement or operation boundary, the privileged support contains one
exact PEAR-lower representative per legal Job.  The anchor and all terminal
continuations use :class:`ShortestServicePearPolicy`.  Horizons count
consecutive Job-level decisions across both stages.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .pn_graph import PNGraphProjector, PNProjectedState
from .policies import PearHierarchicalPolicy, ShortestServicePearPolicy
from .rl_adapter import E4RLAdapter, RLObservation, RLStage, RL_ADAPTER_FORMAT
from .rl_experiment import JOB_QOS_AUDIT_FORMAT, run_rl_episode


G3_JOB_SUPPORT_FORMAT = "pear-g3-job-support-v1"
G3_PN_VISIBLE_SIGNATURE_FORMAT = "pear-g3-pn-visible-signature-v1"
G3_ORACLE_ROOT_FORMAT = "pear-g3-oracle-root-v1"
G3_TERMINAL_SIGNATURE_FORMAT = "pear-g3-terminal-signature-v1"
G3_TERMINAL_OUTCOME_FORMAT = "pear-g3-terminal-outcome-v1"
G3_ORACLE_BRANCH_FORMAT = "pear-g3-oracle-branch-v1"
G3_HORIZON_RESULT_FORMAT = "pear-g3-horizon-result-v1"
G3_ORACLE_RESULT_FORMAT = "pear-g3-oracle-result-v1"
G3_HORIZONS = (1, 2, 3, 4)


AdapterFactory = Callable[[], E4RLAdapter]


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def semantic_sha256(value: Any) -> str:
    """Return the canonical JSON semantic SHA256 used by G3 artifacts."""

    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _canonical_mapping(value: Mapping[str, Any]) -> dict[str, Any]:
    payload = json.loads(_canonical_bytes(dict(value)).decode("ascii"))
    if not isinstance(payload, dict):
        raise TypeError("canonical mapping did not produce a JSON object")
    return payload


def _validate_sha(name: str, value: str) -> str:
    digest = str(value)
    if len(digest) != 64 or digest.lower() != digest:
        raise ValueError(f"{name} must be a lowercase SHA256")
    int(digest, 16)
    return digest


def _float_array_payload(value: Any) -> dict[str, Any]:
    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.floating):
        raise TypeError("PN floating array has a non-floating dtype")
    if not np.isfinite(array).all():
        raise ValueError("PN floating array contains a non-finite value")
    return {
        "dtype": str(array.dtype),
        "shape": list(array.shape),
        "values_hex": [float(item).hex() for item in array.reshape(-1)],
    }


def _integer_array_payload(value: Any) -> dict[str, Any]:
    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.integer):
        raise TypeError("PN integer array has a non-integer dtype")
    return {
        "dtype": str(array.dtype),
        "shape": list(array.shape),
        "values": [int(item) for item in array.reshape(-1)],
    }


@dataclass(frozen=True)
class G3JobSupport:
    """One PEAR-lower representative per legal Job at one exact boundary."""

    stage: RLStage
    factor: str
    indices: tuple[int, ...]
    anchor_action: int
    group_keys: tuple[tuple[int, ...], ...]
    stable_keys: tuple[tuple[Any, ...], ...]
    candidate_digest: str
    digest: str

    def __post_init__(self) -> None:
        stage = RLStage(self.stage)
        expected_factor = (
            "placement-job" if stage == RLStage.PLACEMENT
            else "operation-job" if stage == RLStage.OPERATION
            else None)
        if expected_factor is None or self.factor != expected_factor:
            raise ValueError("G3 Job support does not match its decision stage")
        indices = tuple(int(value) for value in self.indices)
        groups = tuple(tuple(int(value) for value in row) for row in self.group_keys)
        stable = tuple(tuple(row) for row in self.stable_keys)
        if (not indices or len(indices) != len(set(indices))
                or len(indices) != len(groups) or len(indices) != len(stable)):
            raise ValueError("G3 Job support rows are empty, repeated, or misaligned")
        anchor = int(self.anchor_action)
        if anchor not in indices:
            raise ValueError("G3 Job support anchor escaped its support")
        object.__setattr__(self, "stage", stage)
        object.__setattr__(self, "indices", indices)
        object.__setattr__(self, "anchor_action", anchor)
        object.__setattr__(self, "group_keys", groups)
        object.__setattr__(self, "stable_keys", stable)
        _validate_sha("candidate_digest", self.candidate_digest)
        _validate_sha("support digest", self.digest)
        if semantic_sha256(self.semantic_payload()) != self.digest:
            raise ValueError("G3 Job support digest does not match its payload")

    def semantic_payload(self) -> dict[str, Any]:
        return {
            "format": G3_JOB_SUPPORT_FORMAT,
            "policy": "shortest-service-pear",
            "lower_coordinator": "pear-hierarchical",
            "stage": self.stage.value,
            "factor": self.factor,
            "indices": list(self.indices),
            "anchor_action": self.anchor_action,
            "group_keys": [list(row) for row in self.group_keys],
            "stable_keys": [list(row) for row in self.stable_keys],
            "candidate_digest": self.candidate_digest,
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self.semantic_payload(), "semantic_sha256": self.digest}


@dataclass(frozen=True)
class G3PNVisibleSignature:
    """Identity-free numeric PN observation plus anonymous Job labels."""

    payload: Mapping[str, Any]
    candidate_labels: tuple[str, ...]
    semantic_sha256: str

    def __post_init__(self) -> None:
        payload = _canonical_mapping(self.payload)
        if payload.get("format") != G3_PN_VISIBLE_SIGNATURE_FORMAT:
            raise ValueError("unsupported G3 PN-visible signature format")
        labels = tuple(
            _validate_sha("anonymous candidate label", value)
            for value in self.candidate_labels)
        count = int(payload.get("candidate_count", -1))
        if count != len(labels):
            raise ValueError("PN-visible candidate labels do not cover candidates")
        digest = _validate_sha("PN-visible signature", self.semantic_sha256)
        if semantic_sha256(payload) != digest:
            raise ValueError("PN-visible signature digest does not match its payload")
        object.__setattr__(self, "payload", payload)
        object.__setattr__(self, "candidate_labels", labels)
        object.__setattr__(self, "semantic_sha256", digest)

    def to_dict(self) -> dict[str, Any]:
        return {
            "payload": dict(self.payload),
            "candidate_labels": list(self.candidate_labels),
            "semantic_sha256": self.semantic_sha256,
        }


@dataclass(frozen=True)
class G3OracleRoot:
    """A replay-authenticated sampled Job-choice boundary."""

    root_id: str
    metadata: Mapping[str, Any]
    stage: RLStage
    candidate_digest: str
    state_digest: str
    support: G3JobSupport
    pn_visible: G3PNVisibleSignature
    prefix_completed: int
    prefix_violated: int
    prefix_net: float
    adapter_state: Mapping[str, Any]
    adapter_state_sha256: str
    environment_snapshot_sha256: str
    semantic_sha256: str

    def __post_init__(self) -> None:
        if not str(self.root_id):
            raise ValueError("G3 oracle root requires a non-empty root_id")
        metadata = _canonical_mapping(self.metadata)
        state = _canonical_mapping(self.adapter_state)
        stage = RLStage(self.stage)
        if stage not in {RLStage.PLACEMENT, RLStage.OPERATION}:
            raise ValueError("G3 oracle root must be controllable")
        if self.support.stage != stage:
            raise ValueError("G3 oracle root support stage changed")
        candidate_digest = _validate_sha(
            "root candidate digest", self.candidate_digest)
        state_digest = _validate_sha("root state digest", self.state_digest)
        adapter_sha = _validate_sha(
            "root adapter state", self.adapter_state_sha256)
        environment_sha = _validate_sha(
            "root environment snapshot", self.environment_snapshot_sha256)
        if (state.get("candidate_digest") != candidate_digest
                or state.get("state_digest") != state_digest
                or state.get("environment_snapshot_sha256") != environment_sha
                or semantic_sha256(state) != adapter_sha
                or semantic_sha256(state.get("environment")) != environment_sha):
            raise ValueError("G3 oracle root checkpoint authentication failed")
        completed = int(self.prefix_completed)
        violated = int(self.prefix_violated)
        prefix_net = float(self.prefix_net)
        if min(completed, violated) < 0 or not math.isfinite(prefix_net):
            raise ValueError("G3 oracle root prefix accounting is invalid")
        digest = _validate_sha("G3 oracle root", self.semantic_sha256)
        object.__setattr__(self, "metadata", metadata)
        object.__setattr__(self, "adapter_state", state)
        object.__setattr__(self, "stage", stage)
        object.__setattr__(self, "candidate_digest", candidate_digest)
        object.__setattr__(self, "state_digest", state_digest)
        object.__setattr__(self, "adapter_state_sha256", adapter_sha)
        object.__setattr__(self, "environment_snapshot_sha256", environment_sha)
        object.__setattr__(self, "prefix_completed", completed)
        object.__setattr__(self, "prefix_violated", violated)
        object.__setattr__(self, "prefix_net", prefix_net)
        object.__setattr__(self, "semantic_sha256", digest)
        if semantic_sha256(self.semantic_payload()) != digest:
            raise ValueError("G3 oracle root digest does not match its payload")

    def semantic_payload(self) -> dict[str, Any]:
        return {
            "format": G3_ORACLE_ROOT_FORMAT,
            "root_id": self.root_id,
            "metadata": dict(self.metadata),
            "stage": self.stage.value,
            "candidate_digest": self.candidate_digest,
            "state_digest": self.state_digest,
            "support": self.support.to_dict(),
            "pn_visible": self.pn_visible.to_dict(),
            "prefix_completed": self.prefix_completed,
            "prefix_violated": self.prefix_violated,
            "prefix_net": self.prefix_net,
            "adapter_state": dict(self.adapter_state),
            "adapter_state_sha256": self.adapter_state_sha256,
            "environment_snapshot_sha256": self.environment_snapshot_sha256,
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self.semantic_payload(), "semantic_sha256": self.semantic_sha256}


@dataclass(frozen=True)
class G3OracleStep:
    """One privileged Job-level decision in an oracle path."""

    stage: RLStage
    support_digest: str
    action_index: int
    stable_key: tuple[Any, ...]
    anonymous_label: str
    anchor: bool

    def __post_init__(self) -> None:
        stage = RLStage(self.stage)
        if stage not in {RLStage.PLACEMENT, RLStage.OPERATION}:
            raise ValueError("G3 oracle step must be controllable")
        action = int(self.action_index)
        if action < 0:
            raise ValueError("G3 oracle step action must be non-negative")
        object.__setattr__(self, "stage", stage)
        object.__setattr__(self, "action_index", action)
        object.__setattr__(self, "stable_key", tuple(self.stable_key))
        _validate_sha("oracle support digest", self.support_digest)
        _validate_sha("oracle anonymous label", self.anonymous_label)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage.value,
            "support_digest": self.support_digest,
            "action_index": self.action_index,
            "stable_key": list(self.stable_key),
            "anonymous_label": self.anonymous_label,
            "anchor": bool(self.anchor),
        }


@dataclass(frozen=True)
class G3TerminalOutcome:
    """Validated closed continuation and its exact physical signature."""

    audit: Mapping[str, Any]
    environment_snapshot_sha256: str
    physical_signature: Mapping[str, Any]
    physical_signature_sha256: str
    event_net: float
    cumulative_net: float

    def __post_init__(self) -> None:
        audit = _canonical_mapping(self.audit)
        signature = _canonical_mapping(self.physical_signature)
        environment_sha = _validate_sha(
            "terminal environment snapshot", self.environment_snapshot_sha256)
        physical_sha = _validate_sha(
            "physical terminal signature", self.physical_signature_sha256)
        if (signature.get("format") != G3_TERMINAL_SIGNATURE_FORMAT
                or signature.get("environment_snapshot_sha256") != environment_sha
                or semantic_sha256(signature) != physical_sha):
            raise ValueError("physical terminal signature authentication failed")
        event_net = float(self.event_net)
        cumulative_net = float(self.cumulative_net)
        if not math.isfinite(event_net) or not math.isfinite(cumulative_net):
            raise ValueError("terminal Net values must be finite")
        object.__setattr__(self, "audit", audit)
        object.__setattr__(self, "physical_signature", signature)
        object.__setattr__(self, "environment_snapshot_sha256", environment_sha)
        object.__setattr__(self, "physical_signature_sha256", physical_sha)
        object.__setattr__(self, "event_net", event_net)
        object.__setattr__(self, "cumulative_net", cumulative_net)

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": G3_TERMINAL_OUTCOME_FORMAT,
            "audit": dict(self.audit),
            "environment_snapshot_sha256": self.environment_snapshot_sha256,
            "physical_signature": dict(self.physical_signature),
            "physical_signature_sha256": self.physical_signature_sha256,
            "event_net": self.event_net,
            "cumulative_net": self.cumulative_net,
        }


@dataclass(frozen=True)
class G3OracleBranch:
    """One evaluated H-step path followed by shortest-service continuation."""

    horizon: int
    path: tuple[G3OracleStep, ...]
    path_event_net: float
    continuation_event_net: float
    whole_episode_net: float
    child_adapter_state_sha256: str
    child_environment_snapshot_sha256: str
    terminal: G3TerminalOutcome
    carried_terminal: bool
    semantic_sha256: str

    def __post_init__(self) -> None:
        horizon = int(self.horizon)
        path = tuple(self.path)
        if horizon not in G3_HORIZONS or not path or len(path) > horizon:
            raise ValueError("G3 oracle branch has an invalid horizon/path")
        if len(path) < horizon and not self.carried_terminal:
            raise ValueError("short oracle paths must be carried terminal branches")
        for name in (
                "path_event_net", "continuation_event_net",
                "whole_episode_net"):
            if not math.isfinite(float(getattr(self, name))):
                raise ValueError(f"{name} must be finite")
        object.__setattr__(self, "horizon", horizon)
        object.__setattr__(self, "path", path)
        _validate_sha("child adapter state", self.child_adapter_state_sha256)
        _validate_sha(
            "child environment snapshot", self.child_environment_snapshot_sha256)
        digest = _validate_sha("oracle branch", self.semantic_sha256)
        if semantic_sha256(self.semantic_payload()) != digest:
            raise ValueError("oracle branch digest does not match its payload")

    @property
    def first_action_label(self) -> str:
        return self.path[0].anonymous_label

    @property
    def first_action_stage(self) -> RLStage:
        return self.path[0].stage

    @property
    def root_anchor(self) -> bool:
        return bool(self.path[0].anchor)

    def semantic_payload(self) -> dict[str, Any]:
        return {
            "format": G3_ORACLE_BRANCH_FORMAT,
            "horizon": self.horizon,
            "privileged_job_choices": len(self.path),
            "path": [row.to_dict() for row in self.path],
            "first_action_label": self.first_action_label,
            "first_action_stage": self.first_action_stage.value,
            "root_anchor": self.root_anchor,
            "path_event_net": float(self.path_event_net),
            "continuation_event_net": float(self.continuation_event_net),
            "whole_episode_net": float(self.whole_episode_net),
            "child_adapter_state_sha256": self.child_adapter_state_sha256,
            "child_environment_snapshot_sha256": (
                self.child_environment_snapshot_sha256),
            "physical_terminal_signature_sha256": (
                self.terminal.physical_signature_sha256),
            "carried_terminal": bool(self.carried_terminal),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.semantic_payload(),
            "terminal": self.terminal.to_dict(),
            "semantic_sha256": self.semantic_sha256,
        }


@dataclass(frozen=True)
class G3BeamNode:
    """Transient exact continuation checkpoint retained by the bounded beam."""

    adapter_state: Mapping[str, Any]
    adapter_state_sha256: str
    environment_snapshot_sha256: str
    path: tuple[G3OracleStep, ...]
    path_event_net: float
    score: float
    closed: bool
    branch: G3OracleBranch
    semantic_sha256: str

    def __post_init__(self) -> None:
        state = _canonical_mapping(self.adapter_state)
        adapter_sha = _validate_sha("beam adapter state", self.adapter_state_sha256)
        environment_sha = _validate_sha(
            "beam environment snapshot", self.environment_snapshot_sha256)
        if (semantic_sha256(state) != adapter_sha
                or state.get("environment_snapshot_sha256") != environment_sha
                or semantic_sha256(state.get("environment")) != environment_sha):
            raise ValueError("beam checkpoint authentication failed")
        if tuple(self.path) != self.branch.path:
            raise ValueError("beam node path disagrees with its public branch")
        if not math.isfinite(float(self.path_event_net)) or not math.isfinite(
                float(self.score)):
            raise ValueError("beam Net values must be finite")
        digest = _validate_sha("beam node", self.semantic_sha256)
        if digest != self.branch.semantic_sha256:
            raise ValueError("beam node tie digest must equal its branch digest")
        object.__setattr__(self, "adapter_state", state)
        object.__setattr__(self, "adapter_state_sha256", adapter_sha)
        object.__setattr__(self, "environment_snapshot_sha256", environment_sha)
        object.__setattr__(self, "path", tuple(self.path))
        object.__setattr__(self, "semantic_sha256", digest)

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_state": dict(self.adapter_state),
            "adapter_state_sha256": self.adapter_state_sha256,
            "environment_snapshot_sha256": self.environment_snapshot_sha256,
            "path": [row.to_dict() for row in self.path],
            "path_event_net": float(self.path_event_net),
            "score": float(self.score),
            "closed": bool(self.closed),
            "branch": self.branch.to_dict(),
            "semantic_sha256": self.semantic_sha256,
        }


@dataclass(frozen=True)
class G3HorizonResult:
    """All evaluated public branches and the deduplicated next beam."""

    horizon: int
    beam_width: int
    evaluated_candidates: int
    unique_environment_snapshots: int
    deduplicated_environment_snapshots: int
    kept_beam_members: int
    physical_terminal_signatures: int
    best_branch_sha256: str
    beam_member_sha256: tuple[str, ...]
    branches: tuple[G3OracleBranch, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": G3_HORIZON_RESULT_FORMAT,
            "horizon": int(self.horizon),
            "beam_width": int(self.beam_width),
            "evaluated_candidates": int(self.evaluated_candidates),
            "unique_environment_snapshots": int(
                self.unique_environment_snapshots),
            "deduplicated_environment_snapshots": int(
                self.deduplicated_environment_snapshots),
            "kept_beam_members": int(self.kept_beam_members),
            "physical_terminal_signatures": int(
                self.physical_terminal_signatures),
            "non_equivalent_terminal_support": (
                int(self.physical_terminal_signatures) > 1),
            "best_branch_sha256": self.best_branch_sha256,
            "beam_member_sha256": list(self.beam_member_sha256),
            "branches": [row.to_dict() for row in self.branches],
        }


@dataclass(frozen=True)
class G3OracleResult:
    """Complete H=1..4 result for one sampled root."""

    root_id: str
    root_semantic_sha256: str
    anchor_terminal: G3TerminalOutcome
    anchor_whole_episode_net: float
    continuation_evaluations: int
    continuation_cache_hits: int
    horizons: tuple[G3HorizonResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": G3_ORACLE_RESULT_FORMAT,
            "root_id": self.root_id,
            "root_semantic_sha256": self.root_semantic_sha256,
            "anchor_terminal": self.anchor_terminal.to_dict(),
            "anchor_whole_episode_net": float(self.anchor_whole_episode_net),
            "continuation_cache": {
                "evaluated": int(self.continuation_evaluations),
                "hits": int(self.continuation_cache_hits),
                "unique_adapter_states": int(self.continuation_evaluations),
            },
            "horizons": [row.to_dict() for row in self.horizons],
        }


def _decision_index(observation: RLObservation, decision: Any) -> int:
    matches = [
        index for index, candidate in enumerate(observation.candidates)
        if candidate.exact_decision == decision]
    if len(matches) != 1:
        raise RuntimeError("exact policy decision did not map uniquely to support")
    return int(matches[0])


def select_shortest_service_action(
        adapter: E4RLAdapter, observation: RLObservation,
        policy: ShortestServicePearPolicy | None = None) -> int:
    """Map the deterministic shortest-service decision to one exact index."""

    selected_policy = policy or ShortestServicePearPolicy()
    selected = selected_policy.select(adapter.env)
    if selected is None:
        raise RuntimeError("shortest-service returned no controllable action")
    return _decision_index(observation, selected.decision)


def resolve_job_support(
        adapter: E4RLAdapter, observation: RLObservation,
        policy: ShortestServicePearPolicy | None = None) -> G3JobSupport:
    """Resolve one PEAR-lower representative per Job for either RL stage.

    ``ShortestServicePearPolicy`` supplies the anchor Job.  The exported PEAR
    structural support supplies the same lower decision for every legal Job.
    This avoids exposing operation/device alternatives to the privileged oracle.
    """

    if observation.stage not in {RLStage.PLACEMENT, RLStage.OPERATION}:
        raise ValueError("G3 Job support requires a controllable observation")
    selected_policy = policy or ShortestServicePearPolicy()
    selected = selected_policy.select(adapter.env)
    if selected is None:
        raise RuntimeError("shortest-service returned no action for Job support")

    supports = PearHierarchicalPolicy().select_structural_factor_supports(
        adapter.env)
    if supports is None:
        raise RuntimeError("PEAR lower coordinator returned no structural support")
    factor = (
        "placement-job" if observation.stage == RLStage.PLACEMENT
        else "operation-job")
    matches = [row for row in supports if row.factor == factor]
    if len(matches) != 1:
        raise RuntimeError("PEAR lower coordinator omitted the stage Job factor")
    structural = matches[0]
    indices = tuple(
        _decision_index(observation, decision)
        for decision in structural.decisions)
    anchor_action = _decision_index(observation, selected.decision)
    if anchor_action not in indices:
        raise RuntimeError(
            "shortest-service anchor is not a PEAR-lower Job representative")
    job_groups = tuple(
        int(observation.candidates[index].job_group) for index in indices)
    all_job_groups = {
        int(candidate.job_group) for candidate in observation.candidates}
    if (len(set(job_groups)) != len(job_groups)
            or set(job_groups) != all_job_groups):
        raise RuntimeError("G3 Job support does not cover each Job exactly once")
    stable_keys = tuple(
        tuple(observation.candidates[index].stable_key) for index in indices)
    payload = {
        "format": G3_JOB_SUPPORT_FORMAT,
        "policy": selected_policy.name,
        "lower_coordinator": "pear-hierarchical",
        "stage": observation.stage.value,
        "factor": factor,
        "indices": list(indices),
        "anchor_action": anchor_action,
        "group_keys": [list(row) for row in structural.group_keys],
        "stable_keys": [list(row) for row in stable_keys],
        "candidate_digest": observation.candidate_digest,
    }
    return G3JobSupport(
        stage=observation.stage,
        factor=factor,
        indices=indices,
        anchor_action=anchor_action,
        group_keys=tuple(structural.group_keys),
        stable_keys=stable_keys,
        candidate_digest=observation.candidate_digest,
        digest=semantic_sha256(payload),
    )


def pn_visible_signature(
        observation: RLObservation,
        projector: PNGraphProjector) -> G3PNVisibleSignature:
    """Hash exactly the numeric PN-GAT observation, excluding exact bindings.

    The payload includes static numeric topology, dynamic node/edge features,
    candidate rows, candidate role-node indices, and both grouping arrays.  It
    deliberately excludes ``candidate_bindings``, stable keys, exact decisions,
    opaque Job IDs, and identity-inclusive adapter state digests.
    """

    projected = projector.project(observation)
    if not isinstance(projected, PNProjectedState):
        raise TypeError("PN projector returned an unsupported state")
    group_rows: dict[int, list[dict[str, Any]]] = {}
    for index, raw_group in enumerate(projected.candidate_job_groups):
        row = {
            "candidate_features": _float_array_payload(
                projected.candidate_features[index]),
            "candidate_role_indices": _integer_array_payload(
                projected.candidate_node_indices[index]),
            "operation_group": int(
                projected.candidate_operation_groups[index]),
        }
        group_rows.setdefault(int(raw_group), []).append(row)
    label_by_group = {
        group: semantic_sha256({
            "format": "pear-g3-anonymous-job-label-v1",
            "stage": observation.stage.value,
            "topology_sha256": projected.topology.topology_sha256,
            "rows": sorted(rows, key=_canonical_bytes),
        }) for group, rows in group_rows.items()
    }
    labels = tuple(
        label_by_group[int(group)]
        for group in projected.candidate_job_groups)
    payload = {
        "format": G3_PN_VISIBLE_SIGNATURE_FORMAT,
        "stage": observation.stage.value,
        "graph_schema_sha256": projected.graph_schema_sha256,
        "topology_sha256": projected.topology.topology_sha256,
        "candidate_count": projected.num_candidates,
        "topology": {
            "node_type_indices": _integer_array_payload(
                projected.topology.node_type_indices),
            "edge_sources": _integer_array_payload(
                projected.topology.edge_sources),
            "edge_targets": _integer_array_payload(
                projected.topology.edge_targets),
            "edge_type_indices": _integer_array_payload(
                projected.topology.edge_type_indices),
        },
        "node_features": _float_array_payload(projected.node_features),
        "edge_features": _float_array_payload(projected.edge_features),
        "candidate_features": _float_array_payload(
            projected.candidate_features),
        "candidate_role_indices": _integer_array_payload(
            projected.candidate_node_indices),
        "candidate_job_groups": _integer_array_payload(
            projected.candidate_job_groups),
        "candidate_operation_groups": _integer_array_payload(
            projected.candidate_operation_groups),
    }
    return G3PNVisibleSignature(
        payload=payload,
        candidate_labels=labels,
        semantic_sha256=semantic_sha256(payload),
    )


def capture_oracle_root(
        adapter: E4RLAdapter, observation: RLObservation, *, root_id: str,
        metadata: Mapping[str, Any] | None = None,
        policy: ShortestServicePearPolicy | None = None,
        projector: PNGraphProjector | None = None) -> G3OracleRoot:
    """Capture one exact boundary with its identity-free PN observation."""

    support = resolve_job_support(adapter, observation, policy)
    active_projector = projector or PNGraphProjector.from_environment(adapter.env)
    visible = pn_visible_signature(observation, active_projector)
    state = _canonical_mapping(adapter.state_dict())
    if (state.get("candidate_digest") != observation.candidate_digest
            or state.get("state_digest") != observation.state_digest):
        raise RuntimeError("captured adapter checkpoint changed the observation")
    accounting = adapter.env.accounting()
    prefix_net = (
        float(accounting.completed)
        - adapter.violation_penalty * float(accounting.violated))
    fields = {
        "format": G3_ORACLE_ROOT_FORMAT,
        "root_id": str(root_id),
        "metadata": {} if metadata is None else dict(metadata),
        "stage": observation.stage.value,
        "candidate_digest": observation.candidate_digest,
        "state_digest": observation.state_digest,
        "support": support.to_dict(),
        "pn_visible": visible.to_dict(),
        "prefix_completed": int(accounting.completed),
        "prefix_violated": int(accounting.violated),
        "prefix_net": prefix_net,
        "adapter_state": state,
        "adapter_state_sha256": semantic_sha256(state),
        "environment_snapshot_sha256": state[
            "environment_snapshot_sha256"],
    }
    return G3OracleRoot(
        root_id=str(root_id),
        metadata=fields["metadata"],
        stage=observation.stage,
        candidate_digest=observation.candidate_digest,
        state_digest=observation.state_digest,
        support=support,
        pn_visible=visible,
        prefix_completed=int(accounting.completed),
        prefix_violated=int(accounting.violated),
        prefix_net=prefix_net,
        adapter_state=state,
        adapter_state_sha256=fields["adapter_state_sha256"],
        environment_snapshot_sha256=fields[
            "environment_snapshot_sha256"],
        semantic_sha256=semantic_sha256(fields),
    )


def oracle_root_from_dict(value: Mapping[str, Any]) -> G3OracleRoot:
    """Strictly reconstruct and authenticate one serialized oracle root."""

    def require_mapping(
            name: str, raw: Any, expected_keys: Sequence[str],
    ) -> dict[str, Any]:
        if not isinstance(raw, Mapping):
            raise TypeError(f"{name} must be a mapping")
        payload = dict(raw)
        expected = set(expected_keys)
        actual = set(payload)
        if actual != expected:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            raise ValueError(
                f"{name} fields changed: missing={missing}, extra={extra}")
        return payload

    def require_rows(name: str, raw: Any) -> tuple[tuple[Any, ...], ...]:
        if not isinstance(raw, (list, tuple)):
            raise TypeError(f"{name} must be a sequence")
        rows: list[tuple[Any, ...]] = []
        for index, row in enumerate(raw):
            if not isinstance(row, (list, tuple)):
                raise TypeError(f"{name}[{index}] must be a sequence")
            rows.append(tuple(row))
        return tuple(rows)

    root = require_mapping(
        "G3 oracle root",
        value,
        (
            "format", "root_id", "metadata", "stage", "candidate_digest",
            "state_digest", "support", "pn_visible", "prefix_completed",
            "prefix_violated", "prefix_net", "adapter_state",
            "adapter_state_sha256", "environment_snapshot_sha256",
            "semantic_sha256",
        ),
    )
    if root["format"] != G3_ORACLE_ROOT_FORMAT:
        raise ValueError("unsupported G3 oracle root format")

    support_value = require_mapping(
        "G3 Job support",
        root["support"],
        (
            "format", "policy", "lower_coordinator", "stage", "factor",
            "indices", "anchor_action", "group_keys", "stable_keys",
            "candidate_digest", "semantic_sha256",
        ),
    )
    if support_value["format"] != G3_JOB_SUPPORT_FORMAT:
        raise ValueError("unsupported G3 Job support format")
    if (support_value["policy"] != "shortest-service-pear"
            or support_value["lower_coordinator"] != "pear-hierarchical"):
        raise ValueError("G3 Job support policy contract changed")
    indices_value = support_value["indices"]
    if not isinstance(indices_value, (list, tuple)):
        raise TypeError("G3 Job support indices must be a sequence")
    support = G3JobSupport(
        stage=RLStage(support_value["stage"]),
        factor=str(support_value["factor"]),
        indices=tuple(int(item) for item in indices_value),
        anchor_action=int(support_value["anchor_action"]),
        group_keys=tuple(
            tuple(int(item) for item in row)
            for row in require_rows(
                "G3 Job support group_keys", support_value["group_keys"])),
        stable_keys=require_rows(
            "G3 Job support stable_keys", support_value["stable_keys"]),
        candidate_digest=str(support_value["candidate_digest"]),
        digest=str(support_value["semantic_sha256"]),
    )

    visible_value = require_mapping(
        "G3 PN-visible signature",
        root["pn_visible"],
        ("payload", "candidate_labels", "semantic_sha256"),
    )
    visible_payload = require_mapping(
        "G3 PN-visible payload",
        visible_value["payload"],
        (
            "format", "stage", "graph_schema_sha256", "topology_sha256",
            "candidate_count", "topology", "node_features", "edge_features",
            "candidate_features", "candidate_role_indices",
            "candidate_job_groups", "candidate_operation_groups",
        ),
    )
    require_mapping(
        "G3 PN-visible topology",
        visible_payload["topology"],
        (
            "node_type_indices", "edge_sources", "edge_targets",
            "edge_type_indices",
        ),
    )
    for name in ("node_features", "edge_features", "candidate_features"):
        require_mapping(
            f"G3 PN-visible {name}",
            visible_payload[name],
            ("dtype", "shape", "values_hex"),
        )
    for name in (
            "candidate_role_indices", "candidate_job_groups",
            "candidate_operation_groups"):
        require_mapping(
            f"G3 PN-visible {name}",
            visible_payload[name],
            ("dtype", "shape", "values"),
        )
    for name in (
            "node_type_indices", "edge_sources", "edge_targets",
            "edge_type_indices"):
        require_mapping(
            f"G3 PN-visible topology {name}",
            visible_payload["topology"][name],
            ("dtype", "shape", "values"),
        )
    labels_value = visible_value["candidate_labels"]
    if not isinstance(labels_value, (list, tuple)):
        raise TypeError("G3 PN-visible candidate_labels must be a sequence")
    visible = G3PNVisibleSignature(
        payload=visible_payload,
        candidate_labels=tuple(str(item) for item in labels_value),
        semantic_sha256=str(visible_value["semantic_sha256"]),
    )

    if not isinstance(root["metadata"], Mapping):
        raise TypeError("G3 oracle root metadata must be a mapping")
    adapter_state = require_mapping(
        "G3 oracle root adapter_state",
        root["adapter_state"],
        (
            "format", "load", "arrival_horizon", "closeout_horizon",
            "gamma_time", "violation_penalty", "max_forced_advances",
            "environment", "environment_snapshot_sha256", "candidate_digest",
            "state_digest",
        ),
    )
    if adapter_state["format"] != RL_ADAPTER_FORMAT:
        raise ValueError("unsupported G3 oracle root adapter checkpoint format")
    if not isinstance(adapter_state["load"], Mapping):
        raise TypeError("G3 oracle root adapter load must be a mapping")
    if not isinstance(adapter_state["environment"], Mapping):
        raise TypeError("G3 oracle root environment must be a mapping")
    root_stage = RLStage(root["stage"])
    candidate_count = int(visible.payload["candidate_count"])
    if (support.candidate_digest != str(root["candidate_digest"])
            or visible.payload["stage"] != root_stage.value
            or any(index >= candidate_count for index in support.indices)):
        raise ValueError("G3 oracle root nested decision contracts disagree")
    return G3OracleRoot(
        root_id=str(root["root_id"]),
        metadata=root["metadata"],
        stage=root_stage,
        candidate_digest=str(root["candidate_digest"]),
        state_digest=str(root["state_digest"]),
        support=support,
        pn_visible=visible,
        prefix_completed=int(root["prefix_completed"]),
        prefix_violated=int(root["prefix_violated"]),
        prefix_net=float(root["prefix_net"]),
        adapter_state=adapter_state,
        adapter_state_sha256=str(root["adapter_state_sha256"]),
        environment_snapshot_sha256=str(
            root["environment_snapshot_sha256"]),
        semantic_sha256=str(root["semantic_sha256"]),
    )


def restore_oracle_root(
        adapter: E4RLAdapter, root: G3OracleRoot, *,
        policy: ShortestServicePearPolicy | None = None,
        projector: PNGraphProjector | None = None) -> RLObservation:
    """Restore and re-authenticate a sampled root on a fresh exact adapter."""

    observation = adapter.load_state_dict(root.adapter_state)
    if (observation.stage != root.stage
            or observation.candidate_digest != root.candidate_digest
            or observation.state_digest != root.state_digest):
        raise RuntimeError("restored G3 root changed its exact observation")
    support = resolve_job_support(adapter, observation, policy)
    if support != root.support:
        raise RuntimeError("restored G3 root changed its Job support")
    active_projector = projector or PNGraphProjector.from_environment(adapter.env)
    visible = pn_visible_signature(observation, active_projector)
    if (visible.semantic_sha256 != root.pn_visible.semantic_sha256
            or visible.candidate_labels != root.pn_visible.candidate_labels):
        raise RuntimeError("restored G3 root changed its PN-visible observation")
    return observation


def _validate_terminal_audit(
        audit: Mapping[str, Any], violation_penalty: float) -> dict[str, Any]:
    payload = _canonical_mapping(audit)
    accounting = payload.get("accounting", {})
    qos = payload.get("job_qos")
    reconciled = (
        int(accounting.get("offered", -1))
        == int(accounting.get("admitted", -2))
        + int(accounting.get("rejected", -3))
        and int(accounting.get("admitted", -1))
        == int(accounting.get("completed", -2))
        + int(accounting.get("violated", -3))
        + int(accounting.get("pending", -4)))
    if (not bool(payload.get("closed")) or not reconciled
            or int(accounting.get("pending", -1)) != 0
            or int(payload.get("metrics", {}).get("invalid_actions", -1)) != 0
            or not isinstance(qos, Mapping)
            or qos.get("format") != JOB_QOS_AUDIT_FORMAT):
        raise RuntimeError("G3 terminal audit failed closed accounting integrity")
    qos_accounting = qos.get("accounting", {})
    names = (
        "offered", "admitted", "rejected", "completed", "violated",
        "pending")
    if (any(int(qos_accounting.get(name, -1)) != int(accounting[name])
            for name in names)
            or len(qos.get("outcomes", ())) != int(accounting["admitted"])):
        raise RuntimeError("G3 terminal QoS ledger disagrees with accounting")
    events = payload.get("events", {})
    expected_event_net = (
        float(events.get("completed", 0))
        - float(violation_penalty) * float(events.get("violated", 0)))
    if not math.isclose(
            expected_event_net, float(payload.get("event_net", math.nan)),
            rel_tol=1e-12, abs_tol=1e-12):
        raise RuntimeError("G3 terminal event Net failed reconciliation")
    return payload


def run_shortest_service_continuation(
        adapter: E4RLAdapter, observation: RLObservation, *,
        policy: ShortestServicePearPolicy | None = None) -> G3TerminalOutcome:
    """Run the shortest-service policy from one exact boundary to closeout."""

    selected_policy = policy or ShortestServicePearPolicy()
    result = run_rl_episode(
        adapter,
        lambda current: select_shortest_service_action(
            adapter, current, selected_policy),
        initial_observation=observation,
        record_job_qos=True,
        trusted_observations=True,
    )
    audit = _validate_terminal_audit(
        result.audit.to_dict(), adapter.violation_penalty)
    environment = adapter.env.snapshot()
    environment_sha = semantic_sha256(environment)
    accounting = audit["accounting"]
    cumulative_net = (
        float(accounting["completed"])
        - adapter.violation_penalty * float(accounting["violated"]))
    signature = {
        "format": G3_TERMINAL_SIGNATURE_FORMAT,
        "closed": True,
        "environment_snapshot_sha256": environment_sha,
        "accounting": accounting,
        "metrics": audit["metrics"],
        "utilization": audit["utilization"],
        "last_candidate_digest": audit["last_candidate_digest"],
        "last_state_digest": audit["last_state_digest"],
        "job_qos": audit["job_qos"],
    }
    return G3TerminalOutcome(
        audit=audit,
        environment_snapshot_sha256=environment_sha,
        physical_signature=signature,
        physical_signature_sha256=semantic_sha256(signature),
        event_net=float(audit["event_net"]),
        cumulative_net=cumulative_net,
    )


def _transition_net(adapter: E4RLAdapter, events: Any) -> float:
    return (
        float(events.completed)
        - adapter.violation_penalty * float(events.violated))


def _build_branch(
        *, horizon: int, path: Sequence[G3OracleStep], path_event_net: float,
        continuation: G3TerminalOutcome, whole_episode_net: float,
        child_adapter_state_sha256: str,
        child_environment_snapshot_sha256: str,
        carried_terminal: bool) -> G3OracleBranch:
    path_rows = tuple(path)
    fields = {
        "format": G3_ORACLE_BRANCH_FORMAT,
        "horizon": int(horizon),
        "privileged_job_choices": len(path_rows),
        "path": [row.to_dict() for row in path_rows],
        "first_action_label": path_rows[0].anonymous_label,
        "first_action_stage": path_rows[0].stage.value,
        "root_anchor": bool(path_rows[0].anchor),
        "path_event_net": float(path_event_net),
        "continuation_event_net": float(continuation.event_net),
        "whole_episode_net": float(whole_episode_net),
        "child_adapter_state_sha256": child_adapter_state_sha256,
        "child_environment_snapshot_sha256": (
            child_environment_snapshot_sha256),
        "physical_terminal_signature_sha256": (
            continuation.physical_signature_sha256),
        "carried_terminal": bool(carried_terminal),
    }
    return G3OracleBranch(
        horizon=int(horizon),
        path=path_rows,
        path_event_net=float(path_event_net),
        continuation_event_net=float(continuation.event_net),
        whole_episode_net=float(whole_episode_net),
        child_adapter_state_sha256=child_adapter_state_sha256,
        child_environment_snapshot_sha256=(
            child_environment_snapshot_sha256),
        terminal=continuation,
        carried_terminal=bool(carried_terminal),
        semantic_sha256=semantic_sha256(fields),
    )


def _best_branch(rows: Sequence[G3OracleBranch]) -> G3OracleBranch:
    if not rows:
        raise RuntimeError("G3 horizon produced no oracle branches")
    return min(rows, key=lambda row: (
        -float(row.whole_episode_net), row.semantic_sha256))


def _rank_and_deduplicate(
        nodes: Sequence[G3BeamNode], beam_width: int,
) -> tuple[tuple[G3BeamNode, ...], dict[str, int]]:
    ordered = sorted(nodes, key=lambda row: (
        -float(row.score), row.semantic_sha256))
    snapshots: dict[str, Mapping[str, Any]] = {}
    unique: list[G3BeamNode] = []
    for node in ordered:
        digest = node.environment_snapshot_sha256
        environment = node.adapter_state["environment"]
        if digest in snapshots:
            if snapshots[digest] != environment:
                raise RuntimeError("G3 environment snapshot SHA collision")
            continue
        snapshots[digest] = environment
        unique.append(node)
    kept = tuple(unique[:int(beam_width)])
    return kept, {
        "evaluated_candidates": len(ordered),
        "unique_environment_snapshots": len(unique),
        "deduplicated_environment_snapshots": len(ordered) - len(unique),
        "kept_beam_members": len(kept),
    }


def run_h1_h4_oracle(
        root: G3OracleRoot, adapter_factory: AdapterFactory, *,
        beam_width: int = 8,
        horizons: Sequence[int] = G3_HORIZONS) -> G3OracleResult:
    """Evaluate an H1-H4 prefix of Job decisions with an exact bounded beam.

    Each expanded action is one placement-Job or operation-Job choice.  PEAR
    fixes the lower placement/operation/resource representative, and the same
    shortest-service policy completes every branch.  Beam ranking uses whole
    suffix Net and canonical semantic-SHA tie breaks.  Canary callers may use
    a non-empty prefix such as ``(1, 2)``; formal evaluation uses the default
    complete ``(1, 2, 3, 4)`` contract.
    """

    width = int(beam_width)
    if width <= 0:
        raise ValueError("G3 beam_width must be positive")
    requested_horizons = tuple(int(value) for value in horizons)
    if (not requested_horizons
            or requested_horizons
            != G3_HORIZONS[:len(requested_horizons)]):
        raise ValueError("G3 horizons must be a non-empty H1-H4 prefix")
    adapter = adapter_factory()
    if not isinstance(adapter, E4RLAdapter):
        raise TypeError("G3 adapter_factory must return E4RLAdapter")
    policy = ShortestServicePearPolicy()
    projector = PNGraphProjector.from_environment(adapter.env)

    root_observation = restore_oracle_root(
        adapter, root, policy=policy, projector=projector)
    anchor_terminal = run_shortest_service_continuation(
        adapter, root_observation, policy=policy)
    anchor_whole_net = root.prefix_net + anchor_terminal.event_net
    if not math.isclose(
            anchor_whole_net, anchor_terminal.cumulative_net,
            rel_tol=1e-12, abs_tol=1e-12):
        raise RuntimeError("shortest-service root prefix/suffix Net did not reconcile")

    initial_state = root.adapter_state
    frontier: tuple[G3BeamNode, ...] = ()
    horizon_results: list[G3HorizonResult] = []
    continuation_cache: dict[
        str, tuple[Mapping[str, Any], G3TerminalOutcome]] = {}
    continuation_evaluations = 0
    continuation_cache_hits = 0

    for horizon in requested_horizons:
        candidate_nodes: list[G3BeamNode] = []
        public_branches: list[G3OracleBranch] = []
        parents: tuple[G3BeamNode | None, ...] = (
            (None,) if horizon == 1 else tuple(frontier))
        if not parents:
            raise RuntimeError("G3 beam became empty before H=4")

        for parent in parents:
            if parent is not None and parent.closed:
                carried = _build_branch(
                    horizon=horizon,
                    path=parent.path,
                    path_event_net=parent.path_event_net,
                    continuation=parent.branch.terminal,
                    whole_episode_net=parent.branch.whole_episode_net,
                    child_adapter_state_sha256=parent.adapter_state_sha256,
                    child_environment_snapshot_sha256=(
                        parent.environment_snapshot_sha256),
                    carried_terminal=True,
                )
                candidate_nodes.append(G3BeamNode(
                    adapter_state=parent.adapter_state,
                    adapter_state_sha256=parent.adapter_state_sha256,
                    environment_snapshot_sha256=(
                        parent.environment_snapshot_sha256),
                    path=parent.path,
                    path_event_net=parent.path_event_net,
                    score=parent.score,
                    closed=True,
                    branch=carried,
                    semantic_sha256=carried.semantic_sha256,
                ))
                public_branches.append(carried)
                continue

            parent_state = initial_state if parent is None else parent.adapter_state
            observation = adapter.load_state_dict(parent_state)
            if observation.stage not in {RLStage.PLACEMENT, RLStage.OPERATION}:
                raise RuntimeError("G3 beam frontier is not controllable")
            support = resolve_job_support(adapter, observation, policy)
            visible = pn_visible_signature(observation, projector)
            parent_path = () if parent is None else parent.path
            parent_event_net = 0.0 if parent is None else parent.path_event_net

            for action_offset, action in enumerate(support.indices):
                if action_offset:
                    observation = adapter.load_state_dict(parent_state)
                if (observation.stage != support.stage
                        or observation.candidate_digest
                        != support.candidate_digest):
                    raise RuntimeError("G3 beam parent changed across restore")
                candidate = observation.candidates[action]
                step = G3OracleStep(
                    stage=observation.stage,
                    support_digest=support.digest,
                    action_index=action,
                    stable_key=tuple(candidate.stable_key),
                    anonymous_label=visible.candidate_labels[action],
                    anchor=action == support.anchor_action,
                )
                transition = adapter.step_to_decision_trusted(
                    observation, action)
                path_event_net = (
                    parent_event_net + _transition_net(adapter, transition.events))
                child_observation = transition.next_observation
                child_state = _canonical_mapping(adapter.state_dict())
                child_state_sha = semantic_sha256(child_state)
                child_environment_sha = str(
                    child_state["environment_snapshot_sha256"])
                cached = continuation_cache.get(child_state_sha)
                if cached is not None:
                    cached_state, continuation = cached
                    if cached_state != child_state:
                        raise RuntimeError("G3 adapter checkpoint SHA collision")
                    continuation_cache_hits += 1
                else:
                    continuation = run_shortest_service_continuation(
                        adapter, child_observation, policy=policy)
                    continuation_cache[child_state_sha] = (
                        child_state, continuation)
                    continuation_evaluations += 1
                path = (*parent_path, step)
                suffix_net = path_event_net + continuation.event_net
                whole_net = root.prefix_net + suffix_net
                if not math.isclose(
                        whole_net, continuation.cumulative_net,
                        rel_tol=1e-12, abs_tol=1e-12):
                    raise RuntimeError("G3 oracle prefix/suffix Net failed reconciliation")
                branch = _build_branch(
                    horizon=horizon,
                    path=path,
                    path_event_net=path_event_net,
                    continuation=continuation,
                    whole_episode_net=whole_net,
                    child_adapter_state_sha256=child_state_sha,
                    child_environment_snapshot_sha256=child_environment_sha,
                    carried_terminal=False,
                )
                candidate_nodes.append(G3BeamNode(
                    adapter_state=child_state,
                    adapter_state_sha256=child_state_sha,
                    environment_snapshot_sha256=child_environment_sha,
                    path=path,
                    path_event_net=path_event_net,
                    score=suffix_net,
                    closed=child_observation.closed,
                    branch=branch,
                    semantic_sha256=branch.semantic_sha256,
                ))
                public_branches.append(branch)

        frontier, dedup = _rank_and_deduplicate(candidate_nodes, width)
        best = _best_branch(public_branches)
        physical = {
            row.terminal.physical_signature_sha256 for row in public_branches}
        horizon_result = G3HorizonResult(
            horizon=horizon,
            beam_width=width,
            evaluated_candidates=dedup["evaluated_candidates"],
            unique_environment_snapshots=dedup[
                "unique_environment_snapshots"],
            deduplicated_environment_snapshots=dedup[
                "deduplicated_environment_snapshots"],
            kept_beam_members=dedup["kept_beam_members"],
            physical_terminal_signatures=len(physical),
            best_branch_sha256=best.semantic_sha256,
            beam_member_sha256=tuple(
                row.semantic_sha256 for row in frontier),
            branches=tuple(public_branches),
        )
        horizon_results.append(horizon_result)

        if horizon == 1:
            anchors = [row for row in public_branches if row.root_anchor]
            if len(anchors) != 1:
                raise RuntimeError("G3 H1 lacks exactly one shortest-service anchor")
            anchor = anchors[0]
            if (anchor.terminal.physical_signature_sha256
                    != anchor_terminal.physical_signature_sha256
                    or not math.isclose(
                        anchor.whole_episode_net, anchor_whole_net,
                        rel_tol=1e-12, abs_tol=1e-12)):
                raise RuntimeError("G3 H1 anchor changed from direct continuation")

    return G3OracleResult(
        root_id=root.root_id,
        root_semantic_sha256=root.semantic_sha256,
        anchor_terminal=anchor_terminal,
        anchor_whole_episode_net=anchor_whole_net,
        continuation_evaluations=continuation_evaluations,
        continuation_cache_hits=continuation_cache_hits,
        horizons=tuple(horizon_results),
    )


__all__ = [
    "AdapterFactory",
    "G3BeamNode",
    "G3HorizonResult",
    "G3JobSupport",
    "G3OracleBranch",
    "G3OracleResult",
    "G3OracleRoot",
    "G3OracleStep",
    "G3PNVisibleSignature",
    "G3TerminalOutcome",
    "G3_HORIZONS",
    "capture_oracle_root",
    "oracle_root_from_dict",
    "pn_visible_signature",
    "resolve_job_support",
    "restore_oracle_root",
    "run_h1_h4_oracle",
    "run_shortest_service_continuation",
    "select_shortest_service_action",
    "semantic_sha256",
]
