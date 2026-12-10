"""Paper-grade Alibaba GPU v2020 full-pool loading and audit helpers.

The development ``v2020-aux-v1`` panel remains in :mod:`v2020_adapter`.  This
module handles only the uncapped A-tier pool emitted by
``tools/prepare_e4_v2020_formal.py full-pool``.  It never chooses rows using
an RL result and it does not infer a row-level join to Alibaba v2018.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

from .v2020_formal import (
    V2020FormalCalibrationArtifact,
    V2020ProfileIndex,
    build_v2020_formal_calibration,
)


V2020_FULL_POOL_FORMAT = "alibaba-gpu-v2020-full-pool-v1"
FULL_POOL_STATISTICS_FORMAT = "e4-v2020-full-pool-statistics-v1"
SOURCE_GROUP_AUDIT_FORMAT = "e4-v2020-source-group-audit-v1"


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False).encode("ascii")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_hex(value: str, name: str) -> str:
    result = str(value)
    if len(result) != 64 or result.lower() != result:
        raise ValueError(f"{name} must be a lowercase SHA256")
    int(result, 16)
    return result


@dataclass(frozen=True)
class V2020FullPoolManifest:
    """Validated source/output metadata for one uncapped v2020 pool."""

    manifest_sha256: str
    source_manifest_sha256: str
    task_profiles_sha256: str
    provenance_sha256: str
    profile_index_sha256: str
    eligible_rows: int
    split_counts: tuple[tuple[str, int], ...]
    split_group_counts: tuple[tuple[str, int], ...]
    rejection_counts: tuple[tuple[str, int], ...]
    profile_split_method: str
    source_group_disjoint: bool

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "manifest_sha256",
            _sha256_hex(self.manifest_sha256, "manifest_sha256"))
        object.__setattr__(
            self, "source_manifest_sha256",
            _sha256_hex(self.source_manifest_sha256, "source_manifest_sha256"))
        object.__setattr__(
            self, "task_profiles_sha256",
            _sha256_hex(self.task_profiles_sha256, "task_profiles_sha256"))
        object.__setattr__(
            self, "provenance_sha256",
            _sha256_hex(self.provenance_sha256, "provenance_sha256"))
        object.__setattr__(
            self, "profile_index_sha256",
            _sha256_hex(self.profile_index_sha256, "profile_index_sha256"))
        eligible = int(self.eligible_rows)
        split_counts = tuple((str(name), int(value)) for name, value in self.split_counts)
        split_group_counts = tuple(
            (str(name), int(value)) for name, value in self.split_group_counts)
        rejection_counts = tuple(
            (str(name), int(value)) for name, value in self.rejection_counts)
        if eligible <= 0 or any(value <= 0 for _, value in split_counts):
            raise ValueError("full-pool row counts must be positive")
        if {name for name, _ in split_counts} != {
                "train", "validation", "test"}:
            raise ValueError("full-pool split names are not canonical")
        if sum(value for _, value in split_counts) != eligible:
            raise ValueError("full-pool split counts do not sum to eligible rows")
        if any(value <= 0 for _, value in split_group_counts):
            raise ValueError("full-pool source-group counts must be positive")
        if not bool(self.source_group_disjoint):
            raise ValueError("full-pool manifest must declare disjoint groups")
        if str(self.profile_split_method) != "sha256-source-group-v1":
            raise ValueError("unsupported full-pool split method")
        object.__setattr__(self, "eligible_rows", eligible)
        object.__setattr__(self, "split_counts", split_counts)
        object.__setattr__(self, "split_group_counts", split_group_counts)
        object.__setattr__(self, "rejection_counts", rejection_counts)
        object.__setattr__(self, "profile_split_method", str(self.profile_split_method))
        object.__setattr__(self, "source_group_disjoint", True)

    def semantic_payload(self) -> dict[str, Any]:
        return {
            "format": V2020_FULL_POOL_FORMAT,
            "source_manifest_sha256": self.source_manifest_sha256,
            "task_profiles_sha256": self.task_profiles_sha256,
            "provenance_sha256": self.provenance_sha256,
            "profile_index_sha256": self.profile_index_sha256,
            "eligible_rows": self.eligible_rows,
            "split_counts": dict(self.split_counts),
            "split_group_counts": dict(self.split_group_counts),
            "rejection_counts": dict(self.rejection_counts),
            "profile_split_method": self.profile_split_method,
            "source_group_disjoint": self.source_group_disjoint,
        }

    @property
    def semantic_sha256(self) -> str:
        return hashlib.sha256(_canonical_bytes(self.semantic_payload())).hexdigest()

    @classmethod
    def load(cls, path: str | Path) -> "V2020FullPoolManifest":
        manifest_path = Path(path).expanduser().resolve()
        with manifest_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, Mapping):
            raise ValueError("full-pool manifest must be an object")
        if payload.get("format") != V2020_FULL_POOL_FORMAT:
            raise ValueError("unsupported v2020 full-pool manifest format")
        selection = payload.get("selection")
        population = payload.get("population")
        outputs = payload.get("outputs")
        if not isinstance(selection, Mapping) or not isinstance(population, Mapping):
            raise ValueError("full-pool manifest lacks selection/population")
        if not isinstance(outputs, Mapping):
            raise ValueError("full-pool manifest lacks output records")
        if selection.get("profile_split_method") != "sha256-source-group-v1":
            raise ValueError("full-pool split method is not frozen")
        if selection.get("source_group_disjoint") is not True:
            raise ValueError("full-pool source groups are not declared disjoint")
        if selection.get("uncapped") is not True:
            raise ValueError("full-pool manifest is capped")
        source = payload.get("source")
        files = source.get("files") if isinstance(source, Mapping) else None
        if not isinstance(files, list) or not files:
            raise ValueError("full-pool manifest lacks source file hashes")
        # The formal adapter binds to the immutable on-disk manifest bytes,
        # not to a re-serialized subset of its source section.
        source_manifest_sha = _sha256_file(manifest_path)
        def output_hash(name: str) -> str:
            record = outputs.get(name)
            if not isinstance(record, Mapping):
                raise ValueError(f"full-pool output record is missing: {name}")
            filename = manifest_path.parent / str(record.get("path", ""))
            actual = _sha256_file(filename)
            declared = str(record.get("sha256", ""))
            if actual != declared:
                raise ValueError(f"full-pool output hash mismatch: {name}")
            return actual
        output_hashes = {
            name: output_hash(name)
            for name in (
                "task_profiles", "profile_provenance", "device_profiles",
                "arrival_profile", "population_normalization", "pool_statistics",
                "profile_index",
            )
        }
        task_hash = output_hashes["task_profiles"]
        provenance_hash = output_hashes["profile_provenance"]
        profile_index_hash = output_hashes["profile_index"]
        split_counts = tuple(sorted(
            (str(name), int(value))
            for name, value in dict(population.get("split_counts", {})).items()))
        split_groups = tuple(sorted(
            (str(name), int(value))
            for name, value in dict(population.get("split_group_counts", {})).items()))
        rejection = dict(population.get("rejection_counts", {}))
        rejection_items = tuple(sorted(
            (str(name), int(value)) for name, value in rejection.items()
            if isinstance(value, (int, float)) and float(value).is_integer()))
        return cls(
            manifest_sha256=_sha256_file(manifest_path),
            source_manifest_sha256=source_manifest_sha,
            task_profiles_sha256=task_hash,
            provenance_sha256=provenance_hash,
            profile_index_sha256=profile_index_hash,
            eligible_rows=int(population["eligible_rows"]),
            split_counts=split_counts,
            split_group_counts=split_groups,
            rejection_counts=rejection_items,
            profile_split_method=str(selection["profile_split_method"]),
            source_group_disjoint=bool(selection["source_group_disjoint"]),
        )


def audit_source_group_provenance(data_dir: str | Path) -> V2020FullPoolManifest:
    """Verify hashes and prove that no source_group appears in two splits."""

    root = Path(data_dir).expanduser().resolve()
    manifest = V2020FullPoolManifest.load(root / "manifest.json")
    path = root / "profile_provenance.csv"
    groups: dict[str, set[str]] = {}
    profile_ids: set[str] = set()
    provenance_rows: dict[str, tuple[str, str]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "profile_id", "profile_split", "source_group",
            "source_group_sha256", "source_row_sha256",
        }
        if not required.issubset(set(reader.fieldnames or ())):
            raise ValueError("full-pool provenance schema is incomplete")
        for row in reader:
            profile_id = str(row["profile_id"])
            group = str(row["source_group"])
            split = str(row["profile_split"])
            if profile_id in profile_ids:
                raise ValueError("duplicate full-pool profile_id")
            profile_ids.add(profile_id)
            if _sha256_text(group) != str(row["source_group_sha256"]):
                raise ValueError("source_group hash mismatch")
            _sha256_hex(str(row["source_row_sha256"]), "source_row_sha256")
            groups.setdefault(split, set()).add(group)
            provenance_rows[profile_id] = (split, group)
    if len(profile_ids) != manifest.eligible_rows:
        raise ValueError("full-pool provenance row count disagrees with manifest")
    task_path = root / "task_profiles.csv"
    with task_path.open("r", encoding="utf-8", newline="") as handle:
        task_reader = csv.DictReader(handle)
        task_ids = set()
        for row in task_reader:
            profile_id = str(row["profile_id"])
            if str(row.get("quality_tier", "")) != (
                    "A_cross_gpu_repeated_labeled"):
                raise ValueError("full-pool task row is outside the A-tier")
            task_ids.add(profile_id)
            expected = provenance_rows.get(profile_id)
            if expected != (
                    str(row["profile_split"]), str(row["source_group"])):
                raise ValueError("task/provenance split binding mismatch")
    if task_ids != profile_ids:
        raise ValueError("task/provenance profile ID sets disagree")
    split_names = tuple(name for name, _ in manifest.split_counts)
    for left, name in enumerate(split_names):
        for other in split_names[left + 1:]:
            if groups.get(name, set()) & groups.get(other, set()):
                raise ValueError("source_group leaked across full-pool splits")
    observed = {name: len(groups.get(name, set())) for name in split_names}
    if observed != dict(manifest.split_group_counts):
        raise ValueError("full-pool source-group counts disagree with manifest")
    return manifest


def source_group_audit_payload(data_dir: str | Path) -> dict[str, Any]:
    """Persistable proof that source-group hashes occur in exactly one split."""

    root = Path(data_dir).expanduser().resolve()
    manifest = audit_source_group_provenance(root)
    groups: dict[str, set[str]] = {
        name: set() for name, _ in manifest.split_counts}
    with (root / "profile_provenance.csv").open(
            "r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            groups[str(row["profile_split"])].add(
                str(row["source_group_sha256"]))
    split_hashes = {
        name: sorted(values) for name, values in sorted(groups.items())}
    leakage = {}
    names = tuple(split_hashes)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            leakage[f"{left}__{right}"] = len(
                set(split_hashes[left]) & set(split_hashes[right]))
    payload = {
        "format": SOURCE_GROUP_AUDIT_FORMAT,
        "full_pool_manifest_sha256": manifest.manifest_sha256,
        "full_pool_manifest_semantic_sha256": manifest.semantic_sha256,
        "profile_split_method": manifest.profile_split_method,
        "split_group_sha256": split_hashes,
        "split_group_counts": {
            name: len(values) for name, values in split_hashes.items()},
        "cross_split_intersection_counts": leakage,
        "source_group_leakage_zero": all(value == 0 for value in leakage.values()),
    }
    if payload["split_group_counts"] != dict(manifest.split_group_counts):
        raise RuntimeError("source-group audit counts changed after validation")
    if not payload["source_group_leakage_zero"]:
        raise RuntimeError("source-group audit contains cross-split leakage")
    payload["semantic_sha256"] = hashlib.sha256(
        _canonical_bytes(payload)).hexdigest()
    return payload


@dataclass(frozen=True)
class V2020FullPoolCalibration:
    """A dynamic formal artifact plus its independently audited pool metadata."""

    manifest: V2020FullPoolManifest
    artifact: V2020FormalCalibrationArtifact
    profile_index: V2020ProfileIndex

    def __post_init__(self) -> None:
        if self.artifact.semantic_sha256 == "":
            raise ValueError("full-pool calibration artifact has no semantic hash")
        if len(self.artifact.task_profiles) != dict(
                self.manifest.split_counts)[self.artifact.profile_split]:
            raise ValueError("formal artifact count disagrees with full-pool manifest")
        if tuple(row.profile_id for row in self.artifact.job_profiles) != self.profile_index.profile_ids:
            raise ValueError("full-pool profile index ordering disagrees with artifact")

    @property
    def semantic_sha256(self) -> str:
        return hashlib.sha256(_canonical_bytes({
            "manifest": self.manifest.semantic_sha256,
            "artifact": self.artifact.semantic_sha256,
            "profile_index": {
                "profile_ids": self.profile_index.profile_ids,
                "cumulative_weights": self.profile_index.cumulative_weights,
            },
        })).hexdigest()


def load_v2020_full_pool(
        data_dir: str | Path, *, profile_split: str = "train",
        weighting: str = "trace",
        ) -> V2020FullPoolCalibration:
    """Audit and load one dynamic split from an uncapped pool directory."""

    manifest = audit_source_group_provenance(data_dir)
    artifact = build_v2020_formal_calibration(
        data_dir, profile_split=profile_split, weighting=weighting)
    index_path = Path(data_dir).expanduser().resolve() / "profile_index.json"
    with index_path.open("r", encoding="ascii") as handle:
        index_payload = json.load(handle)
    if not isinstance(index_payload, Mapping) or index_payload.get(
            "format") != "e4-v2020-full-pool-profile-index-v1":
        raise ValueError("unsupported full-pool profile index format")
    saved_hash = str(index_payload.get("semantic_sha256", ""))
    unsigned = dict(index_payload)
    unsigned.pop("semantic_sha256", None)
    actual_hash = hashlib.sha256(_canonical_bytes(unsigned)).hexdigest()
    if saved_hash != actual_hash:
        raise ValueError("full-pool profile index semantic SHA256 mismatch")
    if _sha256_file(index_path) != manifest.profile_index_sha256:
        raise ValueError(
            "full-pool profile index file hash disagrees with manifest")
    weight_field = {
        "trace": "trace_weight",
        "balanced": "balanced_weight",
        "group-balanced": "group_balanced_weight",
    }[weighting]
    indexes = index_payload.get("indexes")
    if not isinstance(indexes, Mapping) or profile_split not in indexes:
        raise ValueError("full-pool profile index lacks requested weighting")
    split_indexes = indexes[profile_split]
    if not isinstance(split_indexes, Mapping) or weight_field not in split_indexes:
        raise ValueError("full-pool profile index lacks requested weighting")
    selected_index = split_indexes[weight_field]
    if not isinstance(selected_index, Mapping):
        raise ValueError("full-pool profile index entry is invalid")
    index = V2020ProfileIndex(
        tuple(str(value) for value in selected_index["profile_ids"]),
        tuple(float(value) for value in selected_index["cumulative_weights"]),
    )
    expected = artifact.profile_index()
    if index.profile_ids != expected.profile_ids or any(
            not math.isclose(left, right, rel_tol=0.0, abs_tol=1e-12)
            for left, right in zip(
                index.cumulative_weights, expected.cumulative_weights)):
        raise ValueError("persisted full-pool profile index disagrees with artifact")
    return V2020FullPoolCalibration(manifest, artifact, index)


__all__ = [
    "FULL_POOL_STATISTICS_FORMAT",
    "SOURCE_GROUP_AUDIT_FORMAT",
    "V2020_FULL_POOL_FORMAT",
    "V2020FullPoolCalibration",
    "V2020FullPoolManifest",
    "audit_source_group_provenance",
    "load_v2020_full_pool",
    "source_group_audit_payload",
]
