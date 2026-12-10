"""Pure-PyTorch GAT core for deterministic E4 PN projections.

The campus RTX 5090 runtime cannot use the historical DGL wheel.  This module
therefore implements the same ``EdgeFtLayer`` equations with ``edge_index`` and
PyTorch scatter operations.  Attention is normalized independently for every
feature over edges sharing a destination node, matching the legacy reduction.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch
from torch import Tensor, nn

from .pn_graph import (
    E4_PN_GRAPH_SCHEMA_SHA256,
    PN_CANDIDATE_ROLE_COUNT,
    PN_EDGE_FEATURE_DIM,
    PN_NODE_FEATURE_DIM,
    PNProjectedState,
)
from .rl_features import (
    CANDIDATE_FEATURE_DIM,
    E4_RL_FEATURE_SCHEMA_SHA256,
)


E4_PN_GAT_CHECKPOINT_FORMAT = "e4-pn-gat-checkpoint-v1"
SCATTER_GAT_MATH_FORMAT = "legacy-edge-ft-layer-dst-feature-softmax-v1"
SQRT_TWO = math.sqrt(2.0)


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False).encode("ascii")


@dataclass(frozen=True)
class E4PNGATConfig:
    """Versioned architecture widths for the shared PN-GAT core."""

    hidden_dim: int = 64
    latent_dim: int = 64
    message_layers: int = 2
    candidate_hidden_dim: int = 128
    value_hidden_dim: int = 128

    def __post_init__(self) -> None:
        for name in (
                "hidden_dim", "latent_dim", "message_layers",
                "candidate_hidden_dim", "value_hidden_dim"):
            value = int(getattr(self, name))
            if value <= 0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        return {
            "hidden_dim": self.hidden_dim,
            "latent_dim": self.latent_dim,
            "message_layers": self.message_layers,
            "candidate_hidden_dim": self.candidate_hidden_dim,
            "value_hidden_dim": self.value_hidden_dim,
            "node_feature_dim": PN_NODE_FEATURE_DIM,
            "edge_feature_dim": PN_EDGE_FEATURE_DIM,
            "candidate_feature_dim": CANDIDATE_FEATURE_DIM,
            "candidate_role_count": PN_CANDIDATE_ROLE_COUNT,
        }

    @property
    def semantic_sha256(self) -> str:
        return hashlib.sha256(_canonical_bytes({
            "format": E4_PN_GAT_CHECKPOINT_FORMAT,
            "math": SCATTER_GAT_MATH_FORMAT,
            "config": self.to_dict(),
        })).hexdigest()


@dataclass(frozen=True)
class PNGraphTensorBatch:
    """Concatenated variable-topology graphs and ragged candidate supports."""

    node_features: Tensor
    edge_features: Tensor
    edge_index: Tensor
    graph_owners: Tensor
    graph_node_offsets: Tensor
    candidate_features: Tensor
    candidate_node_indices: Tensor
    candidate_owners: Tensor
    candidate_offsets: Tensor
    candidate_slices: tuple[tuple[int, int], ...]
    candidate_job_groups: Tensor
    candidate_operation_groups: Tensor
    candidate_digests: tuple[str, ...]
    state_digests: tuple[str, ...]
    topology_sha256: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.node_features.ndim != 2 or self.node_features.shape[1] != PN_NODE_FEATURE_DIM:
            raise ValueError("batched node feature schema mismatch")
        if self.edge_features.ndim != 2 or self.edge_features.shape[1] != PN_EDGE_FEATURE_DIM:
            raise ValueError("batched edge feature schema mismatch")
        if self.edge_index.shape != (2, self.edge_features.shape[0]):
            raise ValueError("edge_index must have shape [2,E]")
        if self.graph_owners.shape != (self.node_features.shape[0],):
            raise ValueError("graph_owners must have shape [N]")
        batch_size = len(self.candidate_digests)
        if not (len(self.state_digests) == len(self.topology_sha256) == batch_size):
            raise ValueError("batch metadata lengths differ")
        if self.graph_node_offsets.shape != (batch_size + 1,):
            raise ValueError("graph_node_offsets must have shape [B+1]")
        candidate_count = self.candidate_features.shape[0]
        if (self.candidate_features.ndim != 2
                or self.candidate_features.shape[1] != CANDIDATE_FEATURE_DIM):
            raise ValueError("batched candidate feature schema mismatch")
        if self.candidate_node_indices.shape != (
                candidate_count, PN_CANDIDATE_ROLE_COUNT):
            raise ValueError("candidate node bindings have the wrong shape")
        if self.candidate_owners.shape != (candidate_count,):
            raise ValueError("candidate_owners must have shape [M]")
        if self.candidate_offsets.shape != (batch_size + 1,):
            raise ValueError("candidate_offsets must have shape [B+1]")
        if len(self.candidate_slices) != batch_size:
            raise ValueError("candidate_slices must have one row per graph")
        expected_start = 0
        for start, stop in self.candidate_slices:
            if int(start) != expected_start or int(stop) < int(start):
                raise ValueError("candidate_slices must be contiguous and ordered")
            expected_start = int(stop)
        if expected_start != candidate_count:
            raise ValueError("candidate_slices do not cover the candidate table")
        if self.candidate_job_groups.shape != (candidate_count,):
            raise ValueError("candidate Job groups must have shape [M]")
        if self.candidate_operation_groups.shape != (candidate_count,):
            raise ValueError("candidate operation groups must have shape [M]")
        if batch_size <= 0:
            raise ValueError("PN graph batch cannot be empty")

    @property
    def batch_size(self) -> int:
        return len(self.candidate_digests)

    @property
    def num_candidates(self) -> int:
        return int(self.candidate_features.shape[0])


def batch_projected_states(
        states: Sequence[PNProjectedState],
        device: torch.device | str) -> PNGraphTensorBatch:
    """Batch arbitrary graph sizes while retaining exact ragged boundaries."""

    rows = tuple(states)
    if not rows:
        raise ValueError("cannot batch zero projected PN states")
    if any(row.graph_schema_sha256 != E4_PN_GRAPH_SCHEMA_SHA256 for row in rows):
        raise ValueError("projected state uses an unknown PN graph schema")

    graph_node_offsets = np.zeros(len(rows) + 1, dtype=np.int64)
    graph_node_offsets[1:] = np.cumsum(
        [row.topology.num_nodes for row in rows], dtype=np.int64)
    candidate_offsets = np.zeros(len(rows) + 1, dtype=np.int64)
    candidate_offsets[1:] = np.cumsum(
        [row.num_candidates for row in rows], dtype=np.int64)
    candidate_slices = tuple(
        (int(candidate_offsets[index]), int(candidate_offsets[index + 1]))
        for index in range(len(rows)))

    node_features = np.concatenate(
        [row.node_features for row in rows], axis=0).astype(np.float32, copy=False)
    edge_features = np.concatenate(
        [row.edge_features for row in rows], axis=0).astype(np.float32, copy=False)
    sources = np.concatenate([
        row.topology.edge_sources + graph_node_offsets[index]
        for index, row in enumerate(rows)
    ]).astype(np.int64, copy=False)
    targets = np.concatenate([
        row.topology.edge_targets + graph_node_offsets[index]
        for index, row in enumerate(rows)
    ]).astype(np.int64, copy=False)
    graph_owners = np.repeat(
        np.arange(len(rows), dtype=np.int64),
        [row.topology.num_nodes for row in rows])

    if candidate_offsets[-1]:
        candidate_features = np.concatenate(
            [row.candidate_features for row in rows], axis=0).astype(
                np.float32, copy=False)
        candidate_nodes = np.concatenate([
            row.candidate_node_indices + graph_node_offsets[index]
            for index, row in enumerate(rows)
        ], axis=0).astype(np.int64, copy=False)
        candidate_owners = np.repeat(
            np.arange(len(rows), dtype=np.int64),
            [row.num_candidates for row in rows])
        candidate_jobs = np.concatenate(
            [row.candidate_job_groups for row in rows]).astype(
                np.int64, copy=False)
        candidate_operations = np.concatenate(
            [row.candidate_operation_groups for row in rows]).astype(
                np.int64, copy=False)
    else:
        candidate_features = np.empty(
            (0, CANDIDATE_FEATURE_DIM), dtype=np.float32)
        candidate_nodes = np.empty(
            (0, PN_CANDIDATE_ROLE_COUNT), dtype=np.int64)
        candidate_owners = np.empty((0,), dtype=np.int64)
        candidate_jobs = np.empty((0,), dtype=np.int64)
        candidate_operations = np.empty((0,), dtype=np.int64)

    target_device = torch.device(device)
    tensor = lambda value, dtype: torch.as_tensor(
        np.asarray(value).copy(), dtype=dtype, device=target_device)
    return PNGraphTensorBatch(
        node_features=tensor(node_features, torch.float32),
        edge_features=tensor(edge_features, torch.float32),
        edge_index=tensor(np.stack((sources, targets), axis=0), torch.long),
        graph_owners=tensor(graph_owners, torch.long),
        graph_node_offsets=tensor(graph_node_offsets, torch.long),
        candidate_features=tensor(candidate_features, torch.float32),
        candidate_node_indices=tensor(candidate_nodes, torch.long),
        candidate_owners=tensor(candidate_owners, torch.long),
        candidate_offsets=tensor(candidate_offsets, torch.long),
        candidate_slices=candidate_slices,
        candidate_job_groups=tensor(candidate_jobs, torch.long),
        candidate_operation_groups=tensor(candidate_operations, torch.long),
        candidate_digests=tuple(row.candidate_digest for row in rows),
        state_digests=tuple(row.state_digest for row in rows),
        topology_sha256=tuple(row.topology.topology_sha256 for row in rows),
    )


def _destination_feature_softmax(
        logits: Tensor, destinations: Tensor, num_nodes: int) -> Tensor:
    """Stable feature-wise softmax over incoming edges for each destination."""

    if logits.ndim != 2:
        raise ValueError("attention logits must have shape [E,F]")
    if destinations.shape != (logits.shape[0],):
        raise ValueError("destinations must have shape [E]")
    if int(num_nodes) <= 0:
        raise ValueError("num_nodes must be positive")
    if logits.shape[0] == 0:
        return logits.clone()
    expanded = destinations[:, None].expand(-1, logits.shape[1])
    maxima = torch.full(
        (int(num_nodes), logits.shape[1]), -torch.inf,
        dtype=logits.dtype, device=logits.device)
    maxima.scatter_reduce_(
        0, expanded, logits, reduce="amax", include_self=True)
    exponentials = torch.exp(logits - maxima[destinations].detach())
    denominators = torch.zeros_like(maxima)
    denominators.scatter_add_(0, expanded, exponentials)
    return exponentials / denominators[destinations].clamp_min(
        torch.finfo(logits.dtype).tiny)


class ScatterEdgeFtLayer(nn.Module):
    """``EdgeFtLayer`` equations without a graph-library runtime."""

    def __init__(
            self, node_input_dim: int, node_output_dim: int,
            edge_input_dim: int, edge_output_dim: int) -> None:
        super().__init__()
        self.v_in_dim = int(node_input_dim)
        self.v_out_dim = int(node_output_dim)
        self.e_in_dim = int(edge_input_dim)
        self.e_out_dim = int(edge_output_dim)
        if min(self.v_in_dim, self.v_out_dim, self.e_in_dim, self.e_out_dim) <= 0:
            raise ValueError("GAT feature dimensions must be positive")
        joined = 2 * self.v_in_dim + self.e_in_dim
        self.W_a = nn.Parameter(nn.init.xavier_normal_(
            torch.zeros((joined, self.v_out_dim)), gain=SQRT_TWO))
        self.W_T = nn.Parameter(nn.init.xavier_normal_(
            torch.zeros((joined, self.v_out_dim)), gain=SQRT_TWO))
        self.b_T = nn.Parameter(torch.zeros(self.v_out_dim))
        self.W_e = nn.Parameter(nn.init.xavier_normal_(
            torch.zeros((self.v_in_dim, self.e_out_dim)), gain=SQRT_TWO))
        self.W_ee = nn.Parameter(nn.init.xavier_normal_(
            torch.zeros((self.e_in_dim, self.e_out_dim)), gain=SQRT_TWO))
        self.prelu = nn.PReLU()

    def forward(
            self, node_features: Tensor, edge_features: Tensor,
            edge_index: Tensor) -> tuple[Tensor, Tensor]:
        if node_features.ndim != 2 or node_features.shape[1] != self.v_in_dim:
            raise ValueError("node feature width does not match ScatterEdgeFtLayer")
        if edge_features.ndim != 2 or edge_features.shape[1] != self.e_in_dim:
            raise ValueError("edge feature width does not match ScatterEdgeFtLayer")
        if edge_index.shape != (2, edge_features.shape[0]):
            raise ValueError("edge_index must have shape [2,E]")
        if edge_index.dtype != torch.long:
            raise ValueError("edge_index must use torch.long")
        sources, destinations = edge_index
        if sources.numel() == 0:
            nodes = self.b_T.expand(node_features.shape[0], -1).clone()
            edges = edge_features.new_empty((0, self.e_out_dim))
            return nodes, edges

        source_nodes = node_features[sources]
        destination_nodes = node_features[destinations]
        joined = torch.cat(
            (destination_nodes, edge_features, source_nodes), dim=1)
        attention_logits = self.prelu(joined @ self.W_a)
        unattended = joined @ self.W_T
        attention = _destination_feature_softmax(
            attention_logits, destinations, node_features.shape[0])
        new_nodes = node_features.new_zeros(
            (node_features.shape[0], self.v_out_dim))
        new_nodes.index_add_(0, destinations, attention * unattended)
        new_nodes = new_nodes + self.b_T

        # The historical layer updates edges from the pre-update node frame.
        new_edges = (
            source_nodes @ self.W_e
            + destination_nodes @ self.W_e
            + edge_features @ self.W_ee)
        return new_nodes, new_edges


class ScatterGATNodeEncoder(nn.Module):
    """Legacy-compatible GAT message passing followed by a node MLP."""

    def __init__(
            self, layer_features: Sequence[tuple[int, int]],
            latent_dim: int, output_dim: int) -> None:
        super().__init__()
        rows = tuple((int(node), int(edge)) for node, edge in layer_features)
        if len(rows) < 2:
            raise ValueError("layer_features must describe at least one GAT layer")
        self.n_dim, self.e_dim = zip(*rows)
        self.n_layers = len(rows) - 1
        self.output_dim = int(output_dim)
        self.embedding_layer = nn.ModuleList([
            ScatterEdgeFtLayer(
                self.n_dim[index], self.n_dim[index + 1],
                self.e_dim[index], self.e_dim[index + 1])
            for index in range(self.n_layers)
        ])
        final_node_dim = rows[-1][0]
        self.fc_layer = nn.ModuleList([
            nn.Linear(final_node_dim, int(latent_dim)),
            nn.Linear(int(latent_dim), int(latent_dim)),
        ])
        self.fc_out = nn.Linear(int(latent_dim), self.output_dim)

    def forward(
            self, node_features: Tensor, edge_features: Tensor,
            edge_index: Tensor) -> Tensor:
        nodes = node_features
        edges = edge_features
        for layer in self.embedding_layer:
            nodes, edges = layer(nodes, edges, edge_index)
            nodes = torch.relu(nodes)
            edges = torch.relu(edges)
        for layer in self.fc_layer:
            nodes = torch.relu(layer(nodes))
        return self.fc_out(nodes)


def _graph_mean_max(
        node_embeddings: Tensor, graph_owners: Tensor,
        batch_size: int) -> tuple[Tensor, Tensor]:
    if node_embeddings.ndim != 2:
        raise ValueError("node embeddings must have shape [N,F]")
    if graph_owners.shape != (node_embeddings.shape[0],):
        raise ValueError("graph_owners must have shape [N]")
    expanded = graph_owners[:, None].expand(-1, node_embeddings.shape[1])
    sums = node_embeddings.new_zeros((batch_size, node_embeddings.shape[1]))
    sums.scatter_add_(0, expanded, node_embeddings)
    counts = torch.bincount(graph_owners, minlength=batch_size).to(
        dtype=node_embeddings.dtype).clamp_min(1.0)
    means = sums / counts[:, None]
    maxima = torch.full_like(sums, -torch.inf)
    maxima.scatter_reduce_(
        0, expanded, node_embeddings, reduce="amax", include_self=True)
    return means, maxima


@dataclass(frozen=True)
class PNGATOutput:
    candidate_logits: Tensor
    state_values: Tensor
    node_embeddings: Tensor


class E4PNGATCore(nn.Module):
    """Shared node encoder, candidate scorer, and graph value head."""

    def __init__(self, config: Optional[E4PNGATConfig] = None) -> None:
        super().__init__()
        self.config = config or E4PNGATConfig()
        layer_features = (
            ((PN_NODE_FEATURE_DIM, PN_EDGE_FEATURE_DIM),)
            + ((self.config.hidden_dim, self.config.hidden_dim),)
            * self.config.message_layers)
        self.node_encoder = ScatterGATNodeEncoder(
            layer_features=layer_features,
            latent_dim=self.config.latent_dim,
            output_dim=self.config.latent_dim,
        )
        candidate_input = (
            CANDIDATE_FEATURE_DIM
            + PN_CANDIDATE_ROLE_COUNT * self.config.latent_dim)
        self.candidate_head = nn.Sequential(
            nn.Linear(candidate_input, self.config.candidate_hidden_dim),
            nn.ReLU(),
            nn.Linear(self.config.candidate_hidden_dim, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(2 * self.config.latent_dim, self.config.value_hidden_dim),
            nn.ReLU(),
            nn.Linear(self.config.value_hidden_dim, 1),
        )

    def forward(self, batch: PNGraphTensorBatch) -> PNGATOutput:
        if not isinstance(batch, PNGraphTensorBatch):
            raise TypeError("E4PNGATCore requires a PNGraphTensorBatch")
        embeddings = self.node_encoder(
            batch.node_features, batch.edge_features, batch.edge_index)
        means, maxima = _graph_mean_max(
            embeddings, batch.graph_owners, batch.batch_size)
        state_values = self.value_head(
            torch.cat((means, maxima), dim=1)).squeeze(-1)
        if batch.num_candidates:
            related = embeddings[batch.candidate_node_indices].reshape(
                batch.num_candidates,
                PN_CANDIDATE_ROLE_COUNT * self.config.latent_dim)
            candidate_logits = self.candidate_head(torch.cat(
                (batch.candidate_features, related), dim=1)).squeeze(-1)
        else:
            candidate_logits = embeddings.new_empty((0,))
        return PNGATOutput(
            candidate_logits=candidate_logits,
            state_values=state_values,
            node_embeddings=embeddings,
        )

    def checkpoint_spec(
            self, *, topology_sha256: Optional[str] = None) -> dict[str, Any]:
        spec = {
            "format": E4_PN_GAT_CHECKPOINT_FORMAT,
            "scatter_math": SCATTER_GAT_MATH_FORMAT,
            "graph_schema_sha256": E4_PN_GRAPH_SCHEMA_SHA256,
            "candidate_feature_schema_sha256": E4_RL_FEATURE_SCHEMA_SHA256,
            "architecture": self.config.to_dict(),
            "architecture_sha256": self.config.semantic_sha256,
            "topology_sha256": topology_sha256,
        }
        spec["spec_sha256"] = hashlib.sha256(_canonical_bytes(spec)).hexdigest()
        return spec

    def validate_checkpoint_spec(
            self, value: Mapping[str, Any], *,
            topology_sha256: Optional[str] = None) -> None:
        expected = self.checkpoint_spec(topology_sha256=topology_sha256)
        if dict(value) != expected:
            raise ValueError("PN-GAT checkpoint specification mismatch")


__all__ = [
    "E4_PN_GAT_CHECKPOINT_FORMAT",
    "E4PNGATConfig",
    "E4PNGATCore",
    "PNGATOutput",
    "PNGraphTensorBatch",
    "SCATTER_GAT_MATH_FORMAT",
    "ScatterEdgeFtLayer",
    "ScatterGATNodeEncoder",
    "batch_projected_states",
]
