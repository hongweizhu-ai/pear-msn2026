"""Deterministic Alibaba v2018 multi-DAG adapter for E4.

v2018 contributes real dependency edges and within-DAG structural shape.
v2020 contributes Job-level marginal profiles. Pairing is a reproducible
hash-based experimental assignment, never a row-level trace join.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import tempfile
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence


V2018_MULTI_DAG_FORMAT = "alibaba-v2018-multi-dag-adapter-v1"
V2018_PAIRING_FORMAT = "e4-v2018-v2020-independent-pairing-v1"
V2018_PAIRING_SEED_DOMAIN = "e4-v2018-v2020-pairing-v1"
V2018_TAPE_DAG_ASSIGNMENT_DOMAIN = "e4-v2018-tape-dag-assignment-v1"
V2018_H_DAG_SPLIT_FORMAT = "e4-v2018-topology-group-split-v1"
V2018_H_DAG_SPLIT_SEED = 570_106
V2018_H_DAG_SPLITS = ("train", "validation", "test")
_V2018_H_DAG_SPLIT_RANK_DOMAIN = "e4-v2018-hdag-topology-split-v1"
_V2018_H_DAG_STRATUM_RANK_DOMAIN = "e4-v2018-hdag-stratum-v1"
V2018_H_DAG_MAX_PER_STRATUM = 2
V2018_H_DAG_MINIMUM_SELECTED = {"validation": 6, "test": 6}
V2018_H_DAG_ACCEPTED_V4_CATALOG_FILE_SHA256 = (
    "c2d96a06eefa163273f54fb767692b6891523bdea83b94263dc84cfdd6982bcb")
V2018_H_DAG_ACCEPTED_V4_CATALOG_SEMANTIC_SHA256 = (
    "db390ecad9abc1ab9dd8bea1126c3261897b204484f2b821ac401176339586f2")
V2018_H_DAG_ACCEPTED_V4_TOPOLOGY_SHA256 = (
    "00100bf7c7da6286ced315731a281624d4c326fd228760b06af0f96ce6153ffd",
    "0fc163d46baab2365c99bdbd5547211bf57267977510cf2ac3bde10e0ad15351",
    "6f45e650dfcb8144a43c3ef21f20922b43cd757652f980b7aec364554497c772",
    "7ebaccc542d33fdfa28605388848dc724ba08317865c5974a8de9752d023ac7b",
    "8163bf5a9fa03fc8d19e47788f8a397155dd2a06249adcdff4a12a9a9d0585e6",
    "fc11d2f2a90b72e92b880d228560393c8f9ea0b5bc085f7a3690b0d456992fda",
    "fd9ab1e24cb447f38011767ac46fa28dd569101d3e1811cbbbc615c428b68b4a",
)
V2018_H_DAG_LEARNER_SPLIT_FORMAT = (
    "e5-hdag-learner-v2018-topology-split-manifest-v1")
V2018_H_DAG_LEARNER_SELECTION_FORMAT = (
    "e5-hdag-learner-v2018-topology-selection-v1")
V2018_H_DAG_LEARNER_SPLIT_SEED = 570_102
V2018_H_DAG_LEARNER_SPLIT_RANK_DOMAIN = (
    "e5-hdag-learner-v2018-topology-split-v1")


class V2018HDAGDataGateError(RuntimeError):
    """Raised when the frozen H-DAG source split cannot support the gate."""


class _SafeDAGLibUnpickler(pickle.Unpickler):
    """Read the plain built-in containers emitted by build_dag_lib.py only."""

    _ALLOWED_BUILTINS = {
        "bool", "dict", "float", "int", "list", "set", "str", "tuple",
    }

    def find_class(self, module: str, name: str) -> Any:
        if module == "builtins" and name in self._ALLOWED_BUILTINS:
            return getattr(__import__(module), name)
        raise ValueError(
            f"v2018 DAG library contains a non-built-in pickle global: "
            f"{module}.{name}")


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False).encode("ascii")


def _sha256_bytes(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _hash_uniform(domain: str, seed: int, identifier: str) -> float:
    seed = int(seed)
    if seed < 0:
        raise ValueError("seed must be non-negative")
    digest = hashlib.sha256(
        f"{domain}\0{seed}\0{identifier}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def _hash_rank(domain: str, seed: int, identifier: str) -> str:
    return hashlib.sha256(
        f"{domain}\0{int(seed)}\0{identifier}".encode("utf-8")).hexdigest()


def _validate_sha(name: str, value: str) -> str:
    result = str(value)
    if len(result) != 64 or result.lower() != result:
        raise ValueError(f"{name} must be a lowercase SHA256")
    int(result, 16)
    return result


def _positive_shape(values: Sequence[float], name: str) -> tuple[float, ...]:
    rows = tuple(float(value) for value in values)
    if not rows or any(not math.isfinite(value) or value <= 0.0 for value in rows):
        raise ValueError(f"{name} must contain positive finite values")
    mean = math.fsum(rows) / len(rows)
    return tuple(value / mean for value in rows)


def _topological_levels(
        n_nodes: int, edges: Sequence[tuple[int, int]]) -> tuple[int, ...]:
    successors = [[] for _ in range(n_nodes)]
    indegree = [0] * n_nodes
    for source, target in edges:
        successors[source].append(target)
        indegree[target] += 1
    frontier = [index for index, value in enumerate(indegree) if value == 0]
    level = [0] * n_nodes
    visited = 0
    while frontier:
        node = frontier.pop()
        visited += 1
        for target in successors[node]:
            level[target] = max(level[target], level[node] + 1)
            indegree[target] -= 1
            if indegree[target] == 0:
                frontier.append(target)
    if visited != n_nodes:
        raise ValueError("v2018 DAG contains a cycle")
    return tuple(level)


@dataclass(frozen=True)
class V2018DAGRecord:
    """One immutable record copied from the source DAG library."""

    dag_id: str
    edges: tuple[tuple[int, int], ...]
    plan_cpu: tuple[float, ...]
    plan_mem: tuple[float, ...]
    depth: int
    width: int
    fanin_max: int
    source_index: int
    topology_sha256: str

    def __post_init__(self) -> None:
        dag_id = str(self.dag_id)
        if not dag_id or len(dag_id.encode("utf-8")) > 128:
            raise ValueError("v2018 dag_id must be a short non-empty identifier")
        try:
            dag_id.encode("ascii")
        except UnicodeEncodeError as exc:
            raise ValueError("v2018 dag_id must be ASCII for E4 tape binding") from exc
        cpu = tuple(float(value) for value in self.plan_cpu)
        mem = tuple(float(value) for value in self.plan_mem)
        if not cpu or len(cpu) != len(mem):
            raise ValueError("v2018 plan vectors must be aligned and non-empty")
        if any(not math.isfinite(value) or value <= 0.0 for value in (*cpu, *mem)):
            raise ValueError("v2018 plan vectors must be positive finite values")
        n_nodes = len(cpu)
        edges = tuple(sorted({(int(source), int(target)) for source, target in self.edges}))
        if not edges:
            raise ValueError("multi-DAG adapter requires at least one real edge")
        if any(
                source < 0 or target < 0 or source >= n_nodes or target >= n_nodes
                or source == target or source >= target
                for source, target in edges):
            raise ValueError("v2018 edges must be unique topological u<v pairs")
        levels = _topological_levels(n_nodes, edges)
        indegrees = [0] * n_nodes
        for _, target in edges:
            indegrees[target] += 1
        depth = int(self.depth)
        width = int(self.width)
        fanin = int(self.fanin_max)
        expected_depth = max(levels) + 1
        expected_width = max(levels.count(value) for value in set(levels))
        expected_fanin = max(indegrees)
        if depth != expected_depth or width != expected_width or fanin != expected_fanin:
            raise ValueError("v2018 structural attributes disagree with real edges")
        topology_payload = {
            "n_operations": n_nodes,
            "edges": [list(edge) for edge in edges],
        }
        topology_sha = _validate_sha("topology_sha256", str(self.topology_sha256))
        if topology_sha != _sha256_bytes(topology_payload):
            raise ValueError("v2018 topology hash does not match real edges")
        object.__setattr__(self, "dag_id", dag_id)
        object.__setattr__(self, "edges", edges)
        object.__setattr__(self, "plan_cpu", cpu)
        object.__setattr__(self, "plan_mem", mem)
        object.__setattr__(self, "depth", depth)
        object.__setattr__(self, "width", width)
        object.__setattr__(self, "fanin_max", fanin)
        object.__setattr__(self, "source_index", int(self.source_index))
        object.__setattr__(self, "topology_sha256", topology_sha)

    @property
    def n_operations(self) -> int:
        return len(self.plan_cpu)

    @property
    def record_sha256(self) -> str:
        return _sha256_bytes({
            "dag_id": self.dag_id,
            "n_operations": self.n_operations,
            "edges": [list(edge) for edge in self.edges],
            "plan_cpu": list(self.plan_cpu),
            "plan_mem": list(self.plan_mem),
            "depth": self.depth,
            "width": self.width,
            "fanin_max": self.fanin_max,
        })

    @classmethod
    def from_record(
            cls, record: Mapping[str, Any], *, source_index: int,
    ) -> "V2018DAGRecord":
        dag_id = str(record.get("job_name", record.get("dag_id", "")))
        edges = tuple((int(edge[0]), int(edge[1])) for edge in record["edges"])
        cpu = tuple(float(value) for value in record["plan_cpu"])
        mem = tuple(float(value) for value in record["plan_mem"])
        levels = _topological_levels(len(cpu), edges)
        indegrees = [0] * len(cpu)
        for _, target in edges:
            indegrees[target] += 1
        topology_payload = {
            "n_operations": len(cpu),
            "edges": [list(edge) for edge in sorted(set(edges))],
        }
        depth = max(levels) + 1
        width = max(levels.count(value) for value in set(levels))
        fanin = max(indegrees)
        return cls(
            dag_id=dag_id,
            edges=tuple(tuple(edge) for edge in topology_payload["edges"]),
            plan_cpu=cpu,
            plan_mem=mem,
            depth=int(depth),
            width=int(width),
            fanin_max=int(fanin),
            source_index=int(source_index),
            topology_sha256=_sha256_bytes(topology_payload),
        )

    def to_dict(self) -> dict[str, Any]:
        manifest = {
            "format": V2018_MULTI_DAG_FORMAT,
            "dag_id": self.dag_id,
            "source_index": self.source_index,
            "n_operations": self.n_operations,
            "edges": [list(edge) for edge in self.edges],
            "plan_cpu": list(self.plan_cpu),
            "plan_mem": list(self.plan_mem),
            "depth": self.depth,
            "width": self.width,
            "fanin_max": self.fanin_max,
            "topology_sha256": self.topology_sha256,
            "record_sha256": self.record_sha256,
        }
        return manifest

    def to_e4_dag(
            self, *, base_cpu_slots: float = 4.0,
            base_gpu_slots: float = 4.0,
            base_memory: float = 4.0,
            global_cpu_scale: float = 1.0,
            global_gpu_scale: float = 1.0,
            memory_scale: float = 1.0,
    ) -> Any:
        """Map topology plus relative shapes into an E4 DAGSpec.

        Raw percentages never become E4 slots. Only within-DAG ratios are
        used, and all global scales are explicit experiment controls.
        """
        controls = {
            "base_cpu_slots": base_cpu_slots,
            "base_gpu_slots": base_gpu_slots,
            "base_memory": base_memory,
            "global_cpu_scale": global_cpu_scale,
            "global_gpu_scale": global_gpu_scale,
            "memory_scale": memory_scale,
        }
        if any(
                not math.isfinite(float(value)) or float(value) <= 0.0
                for value in controls.values()):
            raise ValueError("multi-DAG controlled scales must be positive")
        cpu_shape = _positive_shape(self.plan_cpu, "plan_cpu")
        mem_shape = _positive_shape(self.plan_mem, "plan_mem")
        operation_slots = tuple(
            (
                max(1, int(round(float(base_cpu_slots) * cpu_shape[index]
                                  * float(global_cpu_scale)))),
                max(1, int(round(float(base_gpu_slots) * mem_shape[index]
                                  * float(global_gpu_scale)))),
            )
            for index in range(self.n_operations)
        )
        memory = tuple(
            float(base_memory) * float(memory_scale) * mem_shape[index]
            for index in range(self.n_operations)
        )
        from src.E4.model import DAGSpec
        dag_id = f"v2018-{self.dag_id}"
        try:
            dag_id.encode("ascii")
        except UnicodeEncodeError:
            dag_id = f"v2018-{self.topology_sha256[:48]}"
        if len(dag_id) > 128:
            dag_id = f"v2018-{self.topology_sha256[:48]}"
        return DAGSpec(
            dag_id=dag_id,
            operation_slots=operation_slots,
            edges=self.edges,
            memory_demand=memory,
        )


@dataclass(frozen=True)
class V2018DAGStratum:
    """Pre-registered structural stratum used for transparent sampling."""

    label: str
    node_count_min: int
    node_count_max: int
    depth_min: int
    depth_max: int
    width_min: int
    width_max: int
    fanin_min: int
    fanin_max: int

    def __post_init__(self) -> None:
        if not str(self.label):
            raise ValueError("DAG stratum label must not be empty")
        bounds = (
            self.node_count_min, self.node_count_max, self.depth_min,
            self.depth_max, self.width_min, self.width_max, self.fanin_min,
            self.fanin_max,
        )
        if any(int(value) <= 0 for value in bounds) or any(
                int(bounds[index]) > int(bounds[index + 1])
                for index in range(0, len(bounds), 2)):
            raise ValueError("DAG stratum bounds are invalid")

    def matches(self, record: V2018DAGRecord) -> bool:
        return (
            self.node_count_min <= record.n_operations <= self.node_count_max
            and self.depth_min <= record.depth <= self.depth_max
            and self.width_min <= record.width <= self.width_max
            and self.fanin_min <= record.fanin_max <= self.fanin_max
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "node_count": [self.node_count_min, self.node_count_max],
            "depth": [self.depth_min, self.depth_max],
            "width": [self.width_min, self.width_max],
            "fanin": [self.fanin_min, self.fanin_max],
        }


DEFAULT_V2018_STRATA = (
    V2018DAGStratum("node-2-4", 2, 4, 2, 12, 1, 12, 1, 12),
    V2018DAGStratum("node-5-8", 5, 8, 2, 12, 1, 12, 1, 12),
    V2018DAGStratum("node-9-12", 9, 12, 2, 12, 1, 12, 1, 12),
    V2018DAGStratum("depth-shallow", 2, 12, 2, 3, 1, 12, 1, 12),
    V2018DAGStratum("depth-deep", 2, 12, 4, 12, 1, 12, 1, 12),
    V2018DAGStratum("width-wide", 2, 12, 2, 12, 4, 12, 1, 12),
    V2018DAGStratum("fanin-high", 2, 12, 2, 12, 1, 12, 3, 12),
)


@dataclass(frozen=True)
class V2018DAGPool:
    records: tuple[V2018DAGRecord, ...]
    source_path: str
    source_sha256: str
    source_manifest_path: Optional[str] = None
    source_manifest_sha256: Optional[str] = None

    def __post_init__(self) -> None:
        records = tuple(self.records)
        if not records:
            raise ValueError("v2018 DAG pool must not be empty")
        if len({row.dag_id for row in records}) != len(records):
            raise ValueError("v2018 DAG IDs must be unique")
        object.__setattr__(self, "records", records)
        object.__setattr__(self, "source_path", str(self.source_path))
        object.__setattr__(self, "source_sha256",
                           _validate_sha("source_sha256", self.source_sha256))
        if self.source_manifest_path is not None:
            object.__setattr__(
                self, "source_manifest_path", str(self.source_manifest_path))
        if self.source_manifest_sha256 is not None:
            object.__setattr__(
                self, "source_manifest_sha256",
                _validate_sha("source_manifest_sha256", self.source_manifest_sha256))

    @classmethod
    def from_pickle(
            cls, path: str | os.PathLike[str], *,
            manifest_path: str | os.PathLike[str] | None = None,
    ) -> "V2018DAGPool":
        source = Path(path).expanduser().resolve()
        with source.open("rb") as handle:
            payload = _SafeDAGLibUnpickler(handle).load()
        if not isinstance(payload, Mapping):
            raise ValueError("v2018 dag_lib.pkl must contain K-to-records mapping")
        records: list[V2018DAGRecord] = []
        source_index = 0
        for key in sorted(payload, key=lambda value: int(value)):
            bucket = payload[key]
            if not isinstance(bucket, Sequence):
                raise ValueError("v2018 DAG bucket must be a sequence")
            for row in bucket:
                if not isinstance(row, Mapping):
                    raise ValueError("v2018 DAG record must be an object")
                records.append(V2018DAGRecord.from_record(
                    row, source_index=source_index))
                source_index += 1
        manifest_sha = None
        manifest_source_path = None
        if manifest_path is not None:
            manifest_file = Path(manifest_path).expanduser().resolve()
            actual_source_sha = _sha256_file(source)
            with manifest_file.open("r", encoding="utf-8") as handle:
                manifest = json.load(handle)
            if not isinstance(manifest, Mapping):
                raise ValueError("v2018 source manifest must be a JSON object")
            declared = manifest.get("dag_lib_sha256")
            if declared is None:
                raise ValueError(
                    "v2018 source manifest must declare dag_lib_sha256")
            _validate_sha("dag_lib_sha256", str(declared))
            if str(declared) != actual_source_sha:
                raise ValueError("v2018 DAG library hash disagrees with manifest")
            manifest_source_path = str(manifest_file)
            manifest_sha = _sha256_file(manifest_file)
        return cls(
            records=tuple(records), source_path=str(source),
            source_sha256=_sha256_file(source),
            source_manifest_path=manifest_source_path,
            source_manifest_sha256=manifest_sha,
        )

    def select_stratified(
            self, *, strata: Sequence[V2018DAGStratum] = DEFAULT_V2018_STRATA,
            max_per_stratum: int | None = None,
            seed: int = 20_260_722,
    ) -> tuple[tuple[V2018DAGRecord, ...], dict[str, Any]]:
        if max_per_stratum is not None and int(max_per_stratum) <= 0:
            raise ValueError("max_per_stratum must be positive or None")
        selected: list[V2018DAGRecord] = []
        selected_ids: set[str] = set()
        summary: dict[str, Any] = {}
        for stratum in tuple(strata):
            candidates = [row for row in self.records if stratum.matches(row)]
            candidates.sort(key=lambda row: _hash_rank(
                "e4-v2018-stratum", int(seed), row.dag_id))
            if max_per_stratum is not None:
                candidates = candidates[:int(max_per_stratum)]
            rows = [row for row in candidates if row.dag_id not in selected_ids]
            selected.extend(rows)
            selected_ids.update(row.dag_id for row in rows)
            summary[stratum.label] = {
                "candidate_count": sum(
                    1 for row in self.records if stratum.matches(row)),
                "selected_count": len(rows),
                "stratum": stratum.to_dict(),
                "selection_method": "sha256-ranked-no-RL-filter-v1",
            }
        selected.sort(key=lambda row: row.dag_id)
        if not selected:
            raise ValueError("no v2018 DAGs matched the registered strata")
        return tuple(selected), {
            "format": V2018_MULTI_DAG_FORMAT,
            "seed": int(seed),
            "selected_count": len(selected),
            "source_record_count": len(self.records),
            "strata": summary,
            "rl_or_s_only_selection": False,
        }

    def topology_group_split(
            self, *, exclude_topologies: Sequence[str] = (
                V2018_H_DAG_ACCEPTED_V4_TOPOLOGY_SHA256),
    ) -> tuple[dict[str, tuple[V2018DAGRecord, ...]], dict[str, Any]]:
        """Freeze a topology-disjoint 2/3, 1/6, remainder split.

        The only rank seed is the protocol constant ``570106``.  Records with
        identical real-edge topology hashes are assigned as one indivisible
        group, before any structural-stratum selection is performed.
        """

        groups: dict[str, list[V2018DAGRecord]] = {}
        for record in self.records:
            groups.setdefault(record.topology_sha256, []).append(record)
        excluded = tuple(sorted({
            _validate_sha("exclude_topologies", str(topology))
            for topology in exclude_topologies
        }))
        unknown_exclusions = set(excluded) - set(groups)
        if unknown_exclusions:
            raise ValueError("excluded v2018 topology is absent from the source pool")
        active_groups = {
            topology: rows for topology, rows in groups.items()
            if topology not in set(excluded)
        }
        if not active_groups:
            raise ValueError("v2018 topology exclusions removed the entire pool")
        ranked = sorted(
            active_groups,
            key=lambda topology: (
                _hash_rank(
                    _V2018_H_DAG_SPLIT_RANK_DOMAIN,
                    V2018_H_DAG_SPLIT_SEED,
                    topology,
                ),
                topology,
            ),
        )
        group_count = len(ranked)
        train_count = (2 * group_count) // 3
        validation_count = group_count // 6
        cuts = (train_count, train_count + validation_count)
        topology_by_split = {
            "train": tuple(ranked[:cuts[0]]),
            "validation": tuple(ranked[cuts[0]:cuts[1]]),
            "test": tuple(ranked[cuts[1]:]),
        }
        split_by_topology = {
            topology: split
            for split in V2018_H_DAG_SPLITS
            for topology in topology_by_split[split]
        }
        rows_by_split: dict[str, tuple[V2018DAGRecord, ...]] = {}
        for split in V2018_H_DAG_SPLITS:
            rows_by_split[split] = tuple(sorted(
                (
                    record
                    for topology in topology_by_split[split]
                    for record in active_groups[topology]
                ),
                key=lambda record: (
                    record.topology_sha256, record.record_sha256,
                    record.dag_id),
            ))
        split_sets = {
            split: set(topology_by_split[split])
            for split in V2018_H_DAG_SPLITS
        }
        leakage = any(
            split_sets[left] & split_sets[right]
            for index, left in enumerate(V2018_H_DAG_SPLITS)
            for right in V2018_H_DAG_SPLITS[index + 1:]
        )
        if leakage or set(split_by_topology) != set(active_groups):
            raise RuntimeError("v2018 topology-group split failed disjoint coverage")
        manifest: dict[str, Any] = {
            "format": V2018_H_DAG_SPLIT_FORMAT,
            "seed": V2018_H_DAG_SPLIT_SEED,
            "rank_domain": _V2018_H_DAG_SPLIT_RANK_DOMAIN,
            "quota_rule": {
                "train": "floor(2*N/3)",
                "validation": "floor(N/6)",
                "test": "N-train-validation",
            },
            "source": {
                "dag_lib_sha256": self.source_sha256,
                "source_manifest_sha256": self.source_manifest_sha256,
            },
            "source_record_count": len(self.records),
            "source_topology_group_count": len(groups),
            "excluded_topology_sha256": list(excluded),
            "excluded_topology_group_count": len(excluded),
            "exclusion_stage": "before-topology-hash-rank-and-split-quota",
            "accepted_v4_catalog_file_sha256": (
                V2018_H_DAG_ACCEPTED_V4_CATALOG_FILE_SHA256),
            "accepted_v4_catalog_semantic_sha256": (
                V2018_H_DAG_ACCEPTED_V4_CATALOG_SEMANTIC_SHA256),
            "accepted_v4_exclusion_exact": (
                excluded == V2018_H_DAG_ACCEPTED_V4_TOPOLOGY_SHA256),
            "eligible_record_count": sum(
                len(rows) for rows in active_groups.values()),
            "topology_group_count": group_count,
            "split_topology_group_counts": {
                split: len(topology_by_split[split])
                for split in V2018_H_DAG_SPLITS
            },
            "split_record_counts": {
                split: len(rows_by_split[split])
                for split in V2018_H_DAG_SPLITS
            },
            "split_topology_sha256": {
                split: list(topology_by_split[split])
                for split in V2018_H_DAG_SPLITS
            },
            "ranked_topology_groups": [{
                "rank": rank,
                "rank_sha256": _hash_rank(
                    _V2018_H_DAG_SPLIT_RANK_DOMAIN,
                    V2018_H_DAG_SPLIT_SEED,
                    topology,
                ),
                "topology_sha256": topology,
                "split": split_by_topology[topology],
                "record_count": len(active_groups[topology]),
                "dag_ids": sorted(
                    record.dag_id for record in active_groups[topology]),
                "record_sha256": sorted(
                    record.record_sha256
                    for record in active_groups[topology]),
            } for rank, topology in enumerate(ranked)],
            "topology_group_leakage_count": 0,
            "topology_group_disjoint": True,
            "selection_before_split": False,
            "rl_or_s_only_selection": False,
        }
        manifest["semantic_sha256"] = _sha256_bytes(manifest)
        return rows_by_split, manifest

    def select_hdag_split(
            self, split: str, *,
            strata: Sequence[V2018DAGStratum] = DEFAULT_V2018_STRATA,
            max_per_stratum: int = V2018_H_DAG_MAX_PER_STRATUM,
            exclude_topologies: Sequence[str] = (
                V2018_H_DAG_ACCEPTED_V4_TOPOLOGY_SHA256),
    ) -> tuple[tuple[V2018DAGRecord, ...], dict[str, Any]]:
        """Select structural strata after split-local topology de-duplication."""

        split = str(split)
        if split not in V2018_H_DAG_SPLITS:
            raise ValueError(f"unsupported v2018 H-DAG split: {split}")
        if tuple(strata) != DEFAULT_V2018_STRATA:
            raise ValueError("H-DAG strata differ from the frozen declaration")
        if int(max_per_stratum) != V2018_H_DAG_MAX_PER_STRATUM:
            raise ValueError("H-DAG requires exactly two records per stratum")
        split_rows, split_manifest = self.topology_group_split(
            exclude_topologies=exclude_topologies)
        grouped: dict[str, list[V2018DAGRecord]] = {}
        for record in split_rows[split]:
            grouped.setdefault(record.topology_sha256, []).append(record)
        representatives = tuple(sorted((
            min(
                rows,
                key=lambda record: (
                    record.record_sha256,
                    record.dag_id,
                ),
            )
            for rows in grouped.values()
        ), key=lambda record: (record.topology_sha256, record.dag_id)))
        if not representatives:
            raise ValueError(f"v2018 H-DAG split is empty: {split}")
        selected: list[V2018DAGRecord] = []
        selected_topologies: set[str] = set()
        strata_summary: dict[str, Any] = {}
        for stratum in DEFAULT_V2018_STRATA:
            candidates = [
                row for row in representatives
                if row.topology_sha256 not in selected_topologies
                and stratum.matches(row)
            ]
            candidates.sort(key=lambda row: (
                _hash_rank(
                    _V2018_H_DAG_STRATUM_RANK_DOMAIN,
                    V2018_H_DAG_SPLIT_SEED,
                    row.topology_sha256,
                ),
                row.topology_sha256,
            ))
            chosen = candidates[:V2018_H_DAG_MAX_PER_STRATUM]
            selected.extend(chosen)
            selected_topologies.update(row.topology_sha256 for row in chosen)
            strata_summary[stratum.label] = {
                "candidate_count_after_prior_exclusion": len(candidates),
                "selected_count": len(chosen),
                "selected_topology_sha256": [
                    row.topology_sha256 for row in chosen],
                "stratum": stratum.to_dict(),
                "selection_method": (
                    "fixed-topology-sha256-rank-no-RL-filter-v1"),
            }
        selected_rows = tuple(sorted(selected, key=lambda row: row.dag_id))
        selection = {
            "seed": V2018_H_DAG_SPLIT_SEED,
            "selected_count": len(selected_rows),
            "source_record_count": len(representatives),
            "strata": strata_summary,
            "rl_or_s_only_selection": False,
        }
        if len({row.topology_sha256 for row in selected_rows}) != len(
                selected_rows):
            raise RuntimeError("H-DAG selection contains duplicate topology groups")
        allowed = set(split_manifest["split_topology_sha256"][split])
        if any(row.topology_sha256 not in allowed for row in selected_rows):
            raise RuntimeError("H-DAG selection crossed its topology split")
        minimum = V2018_H_DAG_MINIMUM_SELECTED.get(split)
        if minimum is not None and len(selected_rows) < minimum:
            raise V2018HDAGDataGateError(
                f"STOP_DATA_GATE: {split} selected {len(selected_rows)} unique "
                f"topologies, below the frozen minimum {minimum}")
        summary = {
            **selection,
            "format": V2018_H_DAG_SPLIT_FORMAT,
            "split": split,
            "split_seed": V2018_H_DAG_SPLIT_SEED,
            "split_manifest_semantic_sha256": split_manifest["semantic_sha256"],
            "excluded_topology_sha256": list(
                split_manifest["excluded_topology_sha256"]),
            "split_topology_group_count": len(grouped),
            "split_record_count": len(split_rows[split]),
            "deduplicated_topology_count": len(representatives),
            "representative_method": (
                "minimum-record-sha256-then-dag-id-v1"),
            "stratum_rank_domain": _V2018_H_DAG_STRATUM_RANK_DOMAIN,
            "max_per_stratum": V2018_H_DAG_MAX_PER_STRATUM,
            "topology_representatives": [{
                "topology_sha256": row.topology_sha256,
                "dag_id": row.dag_id,
                "record_sha256": row.record_sha256,
            } for row in representatives],
            "selected_topology_sha256": [
                row.topology_sha256 for row in selected_rows],
            "selected_records": [{
                "dag_id": row.dag_id,
                "topology_sha256": row.topology_sha256,
                "record_sha256": row.record_sha256,
            } for row in selected_rows],
            "topology_group_disjoint": True,
            "topology_deduplicated_before_stratified_selection": True,
            "seed_hunting_allowed": False,
        }
        summary["semantic_sha256"] = _sha256_bytes(summary)
        return selected_rows, summary

    def learner_nested_topology_split(
            self, *, exclude_topologies: Sequence[str] = (
                V2018_H_DAG_ACCEPTED_V4_TOPOLOGY_SHA256),
    ) -> tuple[dict[str, tuple[V2018DAGRecord, ...]], dict[str, Any]]:
        """Split the frozen outer-train topology groups for future learners."""

        outer_rows, outer_manifest = self.topology_group_split(
            exclude_topologies=exclude_topologies)
        groups: dict[str, list[V2018DAGRecord]] = {}
        for record in outer_rows["train"]:
            groups.setdefault(record.topology_sha256, []).append(record)
        ranked = sorted(groups, key=lambda topology: (
            _hash_rank(
                V2018_H_DAG_LEARNER_SPLIT_RANK_DOMAIN,
                V2018_H_DAG_LEARNER_SPLIT_SEED,
                topology,
            ),
            topology,
        ))
        group_count = len(ranked)
        train_count = (2 * group_count) // 3
        validation_count = group_count // 6
        cuts = (train_count, train_count + validation_count)
        topology_by_split = {
            "train": tuple(ranked[:cuts[0]]),
            "validation": tuple(ranked[cuts[0]:cuts[1]]),
            "test": tuple(ranked[cuts[1]:]),
        }
        rows_by_split = {
            split: tuple(sorted((
                record
                for topology in topology_by_split[split]
                for record in groups[topology]
            ), key=lambda row: (
                row.topology_sha256, row.record_sha256, row.dag_id)))
            for split in V2018_H_DAG_SPLITS
        }
        sets = {
            split: set(topology_by_split[split])
            for split in V2018_H_DAG_SPLITS
        }
        if (set().union(*sets.values()) != set(groups)
                or any(
                    sets[left] & sets[right]
                    for index, left in enumerate(V2018_H_DAG_SPLITS)
                    for right in V2018_H_DAG_SPLITS[index + 1:])):
            raise RuntimeError("learner nested v2018 split leaked topology groups")
        manifest: dict[str, Any] = {
            "format": V2018_H_DAG_LEARNER_SPLIT_FORMAT,
            "seed": V2018_H_DAG_LEARNER_SPLIT_SEED,
            "rank_domain": V2018_H_DAG_LEARNER_SPLIT_RANK_DOMAIN,
            "parent_outer_split": "train",
            "parent_outer_split_manifest_semantic_sha256": (
                outer_manifest["semantic_sha256"]),
            "source": dict(outer_manifest["source"]),
            "accepted_v4_exclusion_exact": outer_manifest[
                "accepted_v4_exclusion_exact"],
            "excluded_topology_sha256": list(
                outer_manifest["excluded_topology_sha256"]),
            "quota_rule": {
                "train": "floor(2*N/3)",
                "validation": "floor(N/6)",
                "test": "N-train-validation",
            },
            "slice_rule": "train-then-validation-then-test-ranked-slices",
            "topology_group_count": group_count,
            "split_topology_group_counts": {
                split: len(topology_by_split[split])
                for split in V2018_H_DAG_SPLITS
            },
            "split_record_counts": {
                split: len(rows_by_split[split])
                for split in V2018_H_DAG_SPLITS
            },
            "split_topology_sha256": {
                split: list(topology_by_split[split])
                for split in V2018_H_DAG_SPLITS
            },
            "ranked_topology_groups": [{
                "rank": rank,
                "rank_sha256": _hash_rank(
                    V2018_H_DAG_LEARNER_SPLIT_RANK_DOMAIN,
                    V2018_H_DAG_LEARNER_SPLIT_SEED,
                    topology,
                ),
                "topology_sha256": topology,
            } for rank, topology in enumerate(ranked)],
            "topology_group_disjoint": True,
            "topology_group_leakage_count": 0,
            "seed_hunting_allowed": False,
            "learner_test_opened": False,
        }
        manifest["semantic_sha256"] = _sha256_bytes(manifest)
        return rows_by_split, manifest

    def select_hdag_learner_nested_split(
            self, split: str = "validation", *,
            exclude_topologies: Sequence[str] = (
                V2018_H_DAG_ACCEPTED_V4_TOPOLOGY_SHA256),
    ) -> tuple[tuple[V2018DAGRecord, ...], dict[str, Any]]:
        """Select the frozen strata inside one outer-train learner split."""

        split = str(split)
        if split not in V2018_H_DAG_SPLITS:
            raise ValueError(f"unsupported learner nested v2018 split: {split}")
        rows_by_split, nested_manifest = self.learner_nested_topology_split(
            exclude_topologies=exclude_topologies)
        grouped: dict[str, list[V2018DAGRecord]] = {}
        for record in rows_by_split[split]:
            grouped.setdefault(record.topology_sha256, []).append(record)
        representatives = tuple(sorted((
            min(rows, key=lambda row: (row.record_sha256, row.dag_id))
            for rows in grouped.values()
        ), key=lambda row: (row.topology_sha256, row.dag_id)))
        if not representatives:
            raise V2018HDAGDataGateError(
                f"STOP_DATA_GATE: learner nested {split} topology split is empty")
        selected: list[V2018DAGRecord] = []
        selected_topologies: set[str] = set()
        strata_summary: dict[str, Any] = {}
        for stratum in DEFAULT_V2018_STRATA:
            candidates = [
                row for row in representatives
                if row.topology_sha256 not in selected_topologies
                and stratum.matches(row)
            ]
            candidates.sort(key=lambda row: (
                _hash_rank(
                    _V2018_H_DAG_STRATUM_RANK_DOMAIN,
                    V2018_H_DAG_SPLIT_SEED,
                    row.topology_sha256,
                ),
                row.topology_sha256,
            ))
            chosen = candidates[:V2018_H_DAG_MAX_PER_STRATUM]
            selected.extend(chosen)
            selected_topologies.update(row.topology_sha256 for row in chosen)
            strata_summary[stratum.label] = {
                "candidate_count_after_prior_exclusion": len(candidates),
                "selected_count": len(chosen),
                "selected_topology_sha256": [
                    row.topology_sha256 for row in chosen],
                "stratum": stratum.to_dict(),
            }
        selected_rows = tuple(sorted(selected, key=lambda row: row.dag_id))
        manifest: dict[str, Any] = {
            "format": V2018_H_DAG_LEARNER_SELECTION_FORMAT,
            "outer_split": "train",
            "nested_split": split,
            "nested_split_manifest_semantic_sha256": (
                nested_manifest["semantic_sha256"]),
            "representative_method": "minimum-record-sha256-then-dag-id-v1",
            "stratum_rank_domain": _V2018_H_DAG_STRATUM_RANK_DOMAIN,
            "stratum_seed": V2018_H_DAG_SPLIT_SEED,
            "max_per_stratum": V2018_H_DAG_MAX_PER_STRATUM,
            "strata": strata_summary,
            "selected_count": len(selected_rows),
            "selected_topology_sha256": [
                row.topology_sha256 for row in selected_rows],
            "selected_records": [{
                "dag_id": row.dag_id,
                "topology_sha256": row.topology_sha256,
                "record_sha256": row.record_sha256,
            } for row in selected_rows],
            "topology_group_disjoint": True,
            "seed_hunting_allowed": False,
            "learner_test_opened": split == "test",
        }
        manifest["semantic_sha256"] = _sha256_bytes(manifest)
        return selected_rows, manifest

    def manifest(
            self, selected: Sequence[V2018DAGRecord], *,
            seed: int, selection_summary: Mapping[str, Any],
    ) -> dict[str, Any]:
        rows = tuple(selected)
        manifest = {
            "format": V2018_MULTI_DAG_FORMAT,
            "source": {
                "path": self.source_path,
                "dag_lib_sha256": self.source_sha256,
                "manifest_path": self.source_manifest_path,
                "manifest_sha256": self.source_manifest_sha256,
            },
            "selection_seed": int(seed),
            "selection": dict(selection_summary),
            "dag_ids": [row.dag_id for row in rows],
            "topology_sha256": [row.topology_sha256 for row in rows],
            "record_sha256": [row.record_sha256 for row in rows],
            "selected_records": [row.to_dict() for row in rows],
            "real_edges_preserved": True,
            "plan_fields_role": "within-dag-relative-shape-only",
        }
        manifest["catalog_semantic_sha256"] = _sha256_bytes(manifest)
        return manifest


@dataclass(frozen=True)
class V2018V2020Pair:
    source_dag_id: str
    dag_id: str
    dag_topology_sha256: str
    job_id: str
    profile_id: str
    profile_split: str
    pairing_seed: int
    pairing_hash: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_dag_id", str(self.source_dag_id))
        object.__setattr__(self, "dag_id", str(self.dag_id))
        object.__setattr__(self, "job_id", str(self.job_id))
        object.__setattr__(self, "profile_id", str(self.profile_id))
        object.__setattr__(self, "profile_split", str(self.profile_split))
        if not self.source_dag_id or not self.dag_id:
            raise ValueError("pairing DAG IDs must not be empty")
        if len(self.job_id) != 64 or self.job_id.lower() != self.job_id:
            raise ValueError("pairing job_id must be a lowercase SHA256")
        int(self.job_id, 16)
        object.__setattr__(
            self, "dag_topology_sha256",
            _validate_sha("dag_topology_sha256", self.dag_topology_sha256))
        object.__setattr__(
            self, "pairing_hash", _validate_sha(
                "pairing_hash", self.pairing_hash))
        if int(self.pairing_seed) < 0:
            raise ValueError("pairing_seed must be non-negative")
        object.__setattr__(self, "pairing_seed", int(self.pairing_seed))
        if self.pairing_hash != _sha256_bytes({
                "source_dag_id": self.source_dag_id,
                "dag_id": self.dag_id,
                "dag_topology_sha256": self.dag_topology_sha256,
                "job_id": self.job_id,
                "profile_id": self.profile_id,
                "profile_split": self.profile_split,
                "pairing_seed": self.pairing_seed,
        }):
            raise ValueError("pairing hash does not match its assignment")

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_dag_id": self.source_dag_id,
            "dag_id": self.dag_id,
            "dag_topology_sha256": self.dag_topology_sha256,
            "job_id": self.job_id,
            "profile_id": self.profile_id,
            "profile_split": self.profile_split,
            "pairing_seed": self.pairing_seed,
            "pairing_hash": self.pairing_hash,
        }


def pair_dags_with_v2020_profiles(
        dags: Sequence[V2018DAGRecord],
        profiles: Sequence[Any],
        *, seed: int,
        job_ids: Sequence[str] | None = None,
    ) -> tuple[V2018V2020Pair, ...]:
    """Pair independent pools by hash; no source-row key is consulted."""

    dag_rows = tuple(dags)
    # Canonicalize the independently supplied profile pool so source-table
    # iteration order cannot alter the pairing assignment.
    profile_rows = tuple(sorted(
        tuple(profiles), key=lambda row: str(row.profile_id)))
    if not dag_rows or not profile_rows:
        raise ValueError("pairing requires non-empty DAG and Job pools")
    if job_ids is None:
        job_rows = tuple(hashlib.sha256(
            f"{V2018_PAIRING_SEED_DOMAIN}\0{int(seed)}\0job\0{index}".encode(
                "ascii")).hexdigest() for index in range(len(dag_rows)))
    else:
        job_rows = tuple(str(value) for value in job_ids)
        if len(job_rows) != len(dag_rows):
            raise ValueError("job_ids must align with selected DAGs")
    from src.E4.v2020_formal import V2020ProfileIndex
    profile_index = V2020ProfileIndex.from_profiles(profile_rows)
    ordered_dags = tuple(sorted(
        dag_rows, key=lambda row: _hash_rank(
            "e4-v2018-dag-order", int(seed), row.dag_id)))
    ordered_jobs = tuple(sorted(
        job_rows, key=lambda value: _hash_rank(
            "e4-v2020-job-order", int(seed), value)))
    pairs: list[V2018V2020Pair] = []
    for dag, job_id in zip(ordered_dags, ordered_jobs):
        sample = _hash_uniform(
            V2018_PAIRING_SEED_DOMAIN, int(seed), f"profile\0{job_id}")
        profile = profile_rows[profile_index.draw_index(sample)]
        executable_dag_id = dag.to_e4_dag().dag_id
        pair_payload = {
            "source_dag_id": dag.dag_id,
            "dag_id": executable_dag_id,
            "dag_topology_sha256": dag.topology_sha256,
            "job_id": job_id,
            "profile_id": str(profile.profile_id),
            "profile_split": str(profile.profile_split),
            "pairing_seed": int(seed),
        }
        pairs.append(V2018V2020Pair(
            source_dag_id=dag.dag_id,
            dag_id=executable_dag_id,
            dag_topology_sha256=dag.topology_sha256,
            job_id=job_id,
            profile_id=str(profile.profile_id),
            profile_split=str(profile.profile_split),
            pairing_seed=int(seed),
            pairing_hash=_sha256_bytes(pair_payload),
        ))
    return tuple(sorted(pairs, key=lambda row: row.source_dag_id))


def pair_tape_jobs_with_v2018_dags(
        dags: Sequence[V2018DAGRecord],
        profiles: Sequence[Any],
        *, seed: int,
        job_ids: Sequence[str],
    ) -> tuple[V2018V2020Pair, ...]:
    """Assign a bounded tape to a reusable DAG catalog by independent hash."""

    dag_rows = tuple(sorted(tuple(dags), key=lambda row: row.dag_id))
    profile_rows = tuple(profiles)
    jobs = tuple(str(value) for value in job_ids)
    if not dag_rows or not jobs or len(profile_rows) != len(jobs):
        raise ValueError("tape pairing requires DAGs and aligned Jobs/profiles")
    if len(set(jobs)) != len(jobs):
        raise ValueError("tape pairing job IDs must be unique")
    pairs = []
    for job_id, profile in zip(jobs, profile_rows):
        dag = dag_rows[v2018_tape_dag_index(
            job_id, seed=int(seed), dag_count=len(dag_rows))]
        executable_dag_id = dag.to_e4_dag().dag_id
        payload = {
            "source_dag_id": dag.dag_id,
            "dag_id": executable_dag_id,
            "dag_topology_sha256": dag.topology_sha256,
            "job_id": job_id,
            "profile_id": str(profile.profile_id),
            "profile_split": str(profile.profile_split),
            "pairing_seed": int(seed),
        }
        pairs.append(V2018V2020Pair(
            **payload, pairing_hash=_sha256_bytes(payload)))
    return tuple(pairs)


def v2018_tape_dag_index(job_id: str, *, seed: int, dag_count: int) -> int:
    """Replay the registered independent Job-to-DAG catalog index."""

    count = int(dag_count)
    if count <= 0:
        raise ValueError("dag_count must be positive")
    identifier = str(job_id)
    if not identifier:
        raise ValueError("job_id must not be empty")
    sample = _hash_uniform(
        V2018_TAPE_DAG_ASSIGNMENT_DOMAIN, int(seed), identifier)
    return min(count - 1, int(sample * count))


@dataclass(frozen=True)
class V2018V2020PairingManifest:
    pairing_seed: int
    v2018_source_sha256: str
    v2018_manifest_sha256: Optional[str]
    v2020_artifact_semantic_sha256: str
    pairs: tuple[V2018V2020Pair, ...]
    job_tape: tuple[Mapping[str, Any], ...]
    dag_selection_manifest: Mapping[str, Any]

    def __post_init__(self) -> None:
        seed = int(self.pairing_seed)
        if seed < 0:
            raise ValueError("pairing seed must be non-negative")
        object.__setattr__(self, "pairing_seed", seed)
        object.__setattr__(
            self, "v2018_source_sha256",
            _validate_sha("v2018_source_sha256", self.v2018_source_sha256))
        if self.v2018_manifest_sha256 is not None:
            object.__setattr__(
                self, "v2018_manifest_sha256",
                _validate_sha("v2018_manifest_sha256", self.v2018_manifest_sha256))
        object.__setattr__(
            self, "v2020_artifact_semantic_sha256",
            _validate_sha(
                "v2020_artifact_semantic_sha256",
                self.v2020_artifact_semantic_sha256))
        pairs = tuple(self.pairs)
        if not pairs or len({row.job_id for row in pairs}) != len(pairs):
            raise ValueError("pairing manifest Job IDs must be unique")
        if any(row.pairing_seed != seed for row in pairs):
            raise ValueError("pairing row seed disagrees with manifest seed")
        if len({row.profile_split for row in pairs}) != 1:
            raise ValueError("pairing manifest mixes v2020 profile splits")
        tape = tuple(dict(row) for row in self.job_tape)
        if tape and len(tape) != len(pairs):
            raise ValueError("exact Job tape must align with DAG pair count")
        if tape:
            tape_by_job = {str(row.get("job_id", "")): row for row in tape}
            if len(tape_by_job) != len(tape) or set(tape_by_job) != {
                    row.job_id for row in pairs}:
                raise ValueError("exact Job tape IDs disagree with pairing rows")
            for pair in pairs:
                tape_dag = tape_by_job[pair.job_id].get("dag_id")
                if tape_dag is not None and str(tape_dag) != pair.dag_id:
                    raise ValueError("exact Job tape DAG assignment changed")
        object.__setattr__(self, "pairs", pairs)
        object.__setattr__(self, "job_tape", tape)
        object.__setattr__(
            self, "dag_selection_manifest",
            dict(self.dag_selection_manifest))

    def semantic_payload(self) -> dict[str, Any]:
        return {
            "format": V2018_PAIRING_FORMAT,
            "pairing_seed": self.pairing_seed,
            "v2018_source_sha256": self.v2018_source_sha256,
            "v2018_manifest_sha256": self.v2018_manifest_sha256,
            "v2020_artifact_semantic_sha256": (
                self.v2020_artifact_semantic_sha256),
            "pairs": [row.to_dict() for row in self.pairs],
            "job_tape": [dict(row) for row in self.job_tape],
            "dag_selection_manifest": dict(self.dag_selection_manifest),
            "row_level_trace_join": False,
            "pairing_method": "independent-deterministic-hash-v1",
        }

    @property
    def semantic_sha256(self) -> str:
        return hashlib.sha256(
            _canonical_bytes(self.semantic_payload())).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {**self.semantic_payload(),
                "semantic_sha256": self.semantic_sha256}

    @classmethod
    def from_payload(
            cls, value: Mapping[str, Any],
    ) -> "V2018V2020PairingManifest":
        if value.get("format") != V2018_PAIRING_FORMAT:
            raise ValueError("unsupported v2018/v2020 pairing format")
        saved_hash = str(value.get("semantic_sha256", ""))
        payload = dict(value)
        payload.pop("semantic_sha256", None)
        pairs = tuple(V2018V2020Pair(**row) for row in value["pairs"])
        result = cls(
            pairing_seed=int(value["pairing_seed"]),
            v2018_source_sha256=str(value["v2018_source_sha256"]),
            v2018_manifest_sha256=(
                None if value.get("v2018_manifest_sha256") is None
                else str(value["v2018_manifest_sha256"])),
            v2020_artifact_semantic_sha256=str(
                value["v2020_artifact_semantic_sha256"]),
            pairs=pairs,
            job_tape=tuple(dict(row) for row in value.get("job_tape", ())),
            dag_selection_manifest=dict(value.get(
                "dag_selection_manifest", {})),
        )
        if saved_hash != result.semantic_sha256:
            raise ValueError("pairing manifest semantic SHA256 mismatch")
        if payload != result.semantic_payload():
            raise ValueError("pairing manifest payload is not canonical")
        return result

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "V2018V2020PairingManifest":
        with Path(path).expanduser().open("r", encoding="ascii") as handle:
            value = json.load(handle)
        if not isinstance(value, Mapping):
            raise ValueError("pairing manifest must be an object")
        return cls.from_payload(value)

    def save(self, path: str | os.PathLike[str]) -> None:
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
                mode="w", encoding="ascii", dir=target.parent,
                prefix=f".{target.name}.", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            try:
                json.dump(
                    self.to_dict(), handle, ensure_ascii=True, indent=2,
                    sort_keys=True, allow_nan=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
        os.replace(temporary, target)


def build_pairing_manifest(
        pool: V2018DAGPool,
        selected_dags: Sequence[V2018DAGRecord],
        profiles: Sequence[Any],
        *,
        v2020_artifact_semantic_sha256: str,
        pairing_seed: int,
        job_ids: Sequence[str] | None = None,
        job_tape: Sequence[Mapping[str, Any]] = (),
        dag_selection_manifest: Mapping[str, Any] | None = None,
    ) -> V2018V2020PairingManifest:
    pairs = pair_dags_with_v2020_profiles(
        selected_dags, profiles, seed=int(pairing_seed), job_ids=job_ids)
    return V2018V2020PairingManifest(
        pairing_seed=int(pairing_seed),
        v2018_source_sha256=pool.source_sha256,
        v2018_manifest_sha256=pool.source_manifest_sha256,
        v2020_artifact_semantic_sha256=str(v2020_artifact_semantic_sha256),
        pairs=pairs,
        job_tape=tuple(job_tape),
        dag_selection_manifest=(
            {} if dag_selection_manifest is None
            else dict(dag_selection_manifest)),
    )


def apply_pairing_to_tape(
        tape: Any,
        pairs: Sequence[V2018V2020Pair],
    ) -> Any:
    """Replace only dag_id in an exact E4 tape, preserving all Job fields."""

    mapping = {row.job_id: row.dag_id for row in pairs}
    offers = tuple(tape.offers)
    if set(mapping) != {offer.job_id for offer in offers}:
        raise ValueError("pairing assignment must cover exactly one tape")
    from src.E4.model import E4ArrivalTape, JobOffer

    rewritten = []
    for offer in offers:
        payload = offer.to_dict(include_profile=tape.has_job_profiles)
        payload["dag_id"] = mapping[offer.job_id]
        rewritten.append(JobOffer(**payload))
    return E4ArrivalTape(
        n_devices=tape.n_devices,
        horizon=tape.horizon,
        lambdas=tape.lambdas,
        seed=tape.seed,
        offers=tuple(rewritten),
        job_profile_seed=tape.job_profile_seed,
        job_profile_weights=tape.job_profile_weights,
        external_job_profile_contract=tape.external_job_profile_contract,
        arrival_rate_multipliers=tape.arrival_rate_multipliers,
    )


def fuse_v2018_record_with_v2020_profile(
        record: V2018DAGRecord,
        profile: Any,
        **mapping_controls: float,
    ) -> Any:
    """Compose controlled v2018 topology with v2020 Job-level marginals."""

    dag = record.to_e4_dag(**mapping_controls)
    from src.E4.v2020_formal import fuse_v2020_profile_with_dag
    return fuse_v2020_profile_with_dag(dag, profile)


__all__ = [
    "DEFAULT_V2018_STRATA",
    "V2018DAGPool",
    "V2018DAGRecord",
    "V2018DAGStratum",
    "V2018HDAGDataGateError",
    "V2018_H_DAG_ACCEPTED_V4_CATALOG_FILE_SHA256",
    "V2018_H_DAG_ACCEPTED_V4_CATALOG_SEMANTIC_SHA256",
    "V2018_H_DAG_ACCEPTED_V4_TOPOLOGY_SHA256",
    "V2018_H_DAG_SPLIT_FORMAT",
    "V2018_H_DAG_MAX_PER_STRATUM",
    "V2018_H_DAG_MINIMUM_SELECTED",
    "V2018_H_DAG_LEARNER_SPLIT_FORMAT",
    "V2018_H_DAG_LEARNER_SELECTION_FORMAT",
    "V2018_H_DAG_LEARNER_SPLIT_RANK_DOMAIN",
    "V2018_H_DAG_LEARNER_SPLIT_SEED",
    "V2018_H_DAG_SPLIT_SEED",
    "V2018_H_DAG_SPLITS",
    "V2018_MULTI_DAG_FORMAT",
    "V2018_PAIRING_FORMAT",
    "V2018_TAPE_DAG_ASSIGNMENT_DOMAIN",
    "V2018V2020Pair",
    "V2018V2020PairingManifest",
    "apply_pairing_to_tape",
    "build_pairing_manifest",
    "fuse_v2018_record_with_v2020_profile",
    "pair_dags_with_v2020_profiles",
    "pair_tape_jobs_with_v2018_dags",
    "v2018_tape_dag_index",
]
