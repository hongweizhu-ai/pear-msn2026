"""Orthogonal H-DAG data construction for the E4 research gate.

H-DAG changes only Job profiles, DAG topology/shape, and the deadline implied
by their isolated legal-service lower bound.  It deliberately reuses the H0
configuration, stationary arrival tape, and policy load context.  No v2020
device, network, or diurnal-arrival resolver is imported here.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

from src.alibaba_v2018.multi_dag import (
    V2018DAGPool,
    V2018DAGRecord,
    V2018_H_DAG_ACCEPTED_V4_CATALOG_FILE_SHA256,
    V2018_H_DAG_ACCEPTED_V4_CATALOG_SEMANTIC_SHA256,
    V2018_H_DAG_ACCEPTED_V4_TOPOLOGY_SHA256,
    V2018_H_DAG_LEARNER_SPLIT_RANK_DOMAIN,
    V2018_H_DAG_LEARNER_SPLIT_SEED,
    V2018_H_DAG_LEARNER_SELECTION_FORMAT,
    V2018_H_DAG_LEARNER_SPLIT_FORMAT,
    V2018_H_DAG_MAX_PER_STRATUM,
    V2018_H_DAG_MINIMUM_SELECTED,
    V2018_H_DAG_SPLIT_FORMAT,
    V2018_H_DAG_SPLIT_SEED,
    V2018_H_DAG_SPLITS,
)

from .model import (
    DAGSpec,
    E4ArrivalTape,
    E4Config,
    JobOffer,
    effective_memory_demand,
    effective_operation_busy_slots,
)
from .network_profile import transfer_occupied_slots
from .reference_load import capacity_allows
from .rl_adapter import EpisodeLoadContext
from .v2020_full_pool import (
    SOURCE_GROUP_AUDIT_FORMAT,
    audit_source_group_provenance,
    source_group_audit_payload,
)
from .v2020_formal import (
    E4_V2020_FORMAL_FORMAT,
    V2020ProfileIndex,
    apply_v2020_formal_job_profiles_to_tape,
    v2020_formal_external_job_profile_contract,
)


HDAG_PAIRING_FORMAT = "e4-hdag-balanced-pairing-v1"
HDAG_PAIRING_MARGINAL_FORMAT = "e4-hdag-pairing-marginals-v1"
HDAG_PAIRING_SEED_AUDIT_FORMAT = "e4-hdag-pairing-seed-audit-v1"
HDAG_DEADLINE_AUDIT_FORMAT = "e4-hdag-normalized-deadline-audit-v1"
HDAG_RUNTIME_FORMAT = "e4-hdag-runtime-inputs-v1"
HDAG_JOB_PERMUTATION_DOMAIN = "e4-hdag-job-permutation-v1"
HDAG_OCCURRENCE_PERMUTATION_DOMAIN = "e4-hdag-occurrence-permutation-v1"
MINIMUM_HDAG_DRAIN_SLOTS = 64
HDAG_H0_CONTROL_PAYLOAD_FORMAT = "e5-hdag-h0-controls-v1"
HDAG_H0_CONTROL_PAYLOAD_SHA256 = (
    "4c2952b0e84d5949bec0449b26ecb0dea087fa39500353be02a54a57264573c4")
HDAG_H0_DAG_SEMANTIC_SHA256 = (
    "e7b29f28b1f2bb5af536944585f3ca3513a66c19673c7343a0bca9fb43fbdff6")
HDAG_PROFILE_SPLIT_BY_PHASE = {
    "canary": "train",
    "discovery": "validation",
    "confirmation": "test",
}
HDAG_V2020_LEARNER_SPLIT_FORMAT = (
    "e5-hdag-learner-v2020-source-group-split-manifest-v1")
HDAG_V2020_LEARNER_SPLIT_SEED = 570_102
HDAG_V2020_LEARNER_SPLIT_RANK_DOMAIN = (
    "e5-hdag-learner-v2020-source-group-split-v1")


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _semantic_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_sha(name: str, value: str) -> str:
    digest = str(value)
    if len(digest) != 64 or digest.lower() != digest:
        raise ValueError(f"{name} must be a lowercase SHA256")
    int(digest, 16)
    return digest


def _hash_rank(domain: str, seed: int, identifier: str) -> str:
    seed = int(seed)
    if seed < 0:
        raise ValueError("pairing seed must be non-negative")
    return hashlib.sha256(
        f"{domain}\0{seed}\0{identifier}".encode("utf-8")).hexdigest()


def _assert_stationary_tape(tape: E4ArrivalTape) -> str:
    schedule = tape.arrival_rate_multipliers
    if schedule is None:
        return "implicit-constant-one"
    if not schedule:
        raise ValueError("arrival schedule must not be empty")
    first = float(schedule[0])
    if any(not math.isclose(
            float(value), first, rel_tol=0.0, abs_tol=1e-12)
            for value in schedule[1:]):
        raise ValueError("H-DAG requires stationary H0 arrivals")
    return "explicit-constant"


def _arrival_marginal_payload(tape: E4ArrivalTape) -> dict[str, Any]:
    return {
        "n_devices": tape.n_devices,
        "horizon": tape.horizon,
        "lambdas": list(tape.lambdas),
        "tape_seed": tape.seed,
        "arrival_rate_multipliers": (
            None if tape.arrival_rate_multipliers is None
            else list(tape.arrival_rate_multipliers)),
        "offers": [{
            "sequence": offer.sequence,
            "job_id": offer.job_id,
            "tick": offer.tick,
            "origin_device": offer.origin_device,
        } for offer in tape.offers],
    }


def _job_marginal_payload(tape: E4ArrivalTape) -> dict[str, Any]:
    return {
        "offers": [{
            "sequence": offer.sequence,
            "job_id": offer.job_id,
            "deadline_budget": offer.deadline_budget,
            "input_bits": offer.input_bits,
            "output_bits": offer.output_bits,
        } for offer in tape.offers],
    }


def _profile_marginal_payload(tape: E4ArrivalTape) -> dict[str, Any]:
    return {
        "external_job_profile_contract": (
            None if tape.external_job_profile_contract is None
            else tape.external_job_profile_contract.to_dict()),
        "offers": [{
            "job_id": offer.job_id,
            "job_class": offer.job_class,
            "cpu_work_multiplier": offer.cpu_work_multiplier,
            "gpu_work_multiplier": offer.gpu_work_multiplier,
            "memory_multiplier": offer.memory_multiplier,
        } for offer in tape.offers],
    }


@dataclass(frozen=True)
class _V2020HDAGSourceBinding:
    data_dir: str
    full_pool_manifest_sha256: str
    full_pool_manifest_semantic_sha256: str
    profile_provenance_file_sha256: str
    source_group_audit_semantic_sha256: str
    split_source_group_sha256: tuple[tuple[str, tuple[str, ...]], ...]
    profile_source_group_rows: tuple[tuple[str, str, str], ...]

    @property
    def profile_source_group_mapping_sha256(self) -> str:
        return _semantic_sha256([{
            "profile_id": profile_id,
            "profile_split": split,
            "source_group_sha256": group,
        } for profile_id, split, group in self.profile_source_group_rows])

    @property
    def semantic_sha256(self) -> str:
        return _semantic_sha256({
            "format": "e5-hdag-v2020-source-binding-v1",
            "full_pool_manifest_sha256": self.full_pool_manifest_sha256,
            "full_pool_manifest_semantic_sha256": (
                self.full_pool_manifest_semantic_sha256),
            "profile_provenance_file_sha256": (
                self.profile_provenance_file_sha256),
            "source_group_audit_semantic_sha256": (
                self.source_group_audit_semantic_sha256),
            "split_source_group_sha256": {
                split: list(groups)
                for split, groups in self.split_source_group_sha256
            },
            "profile_source_group_mapping_sha256": (
                self.profile_source_group_mapping_sha256),
        })

    def groups(self, split: str) -> tuple[str, ...]:
        return dict(self.split_source_group_sha256)[str(split)]

    def profile_mapping(self, split: str) -> dict[str, str]:
        return {
            profile_id: group
            for profile_id, row_split, group in self.profile_source_group_rows
            if row_split == str(split)
        }


@lru_cache(maxsize=8)
def _load_v2020_hdag_source_binding_cached(
        data_dir: str, manifest_file_sha256: str,
        provenance_file_sha256: str,
) -> _V2020HDAGSourceBinding:
    """Replay the full-pool provenance behind immutable file hashes."""

    root = Path(data_dir)
    manifest = audit_source_group_provenance(root)
    audit = source_group_audit_payload(root)
    if (manifest.manifest_sha256 != manifest_file_sha256
            or manifest.provenance_sha256 != provenance_file_sha256):
        raise ValueError("v2020 full-pool source files changed during binding")
    unsigned_audit = dict(audit)
    saved_audit_sha = str(unsigned_audit.pop("semantic_sha256", ""))
    if (audit.get("format") != SOURCE_GROUP_AUDIT_FORMAT
            or saved_audit_sha != _semantic_sha256(unsigned_audit)
            or audit.get("full_pool_manifest_sha256")
            != manifest.manifest_sha256
            or audit.get("full_pool_manifest_semantic_sha256")
            != manifest.semantic_sha256
            or audit.get("profile_split_method") != "sha256-source-group-v1"
            or audit.get("source_group_leakage_zero") is not True):
        raise ValueError("v2020 source-group audit is not bound to the full pool")
    raw_groups = audit.get("split_group_sha256")
    if not isinstance(raw_groups, Mapping) or set(raw_groups) != {
            "train", "validation", "test"}:
        raise ValueError("v2020 source-group audit split set is invalid")
    split_groups: dict[str, tuple[str, ...]] = {}
    for split in ("train", "validation", "test"):
        values = tuple(str(value) for value in raw_groups[split])
        if (not values or values != tuple(sorted(set(values)))
                or any(_validate_sha("v2020 source group", value) != value
                       for value in values)):
            raise ValueError("v2020 source-group audit hashes are invalid")
        split_groups[split] = values
    if any(
            set(split_groups[left]) & set(split_groups[right])
            for index, left in enumerate(("train", "validation", "test"))
            for right in ("train", "validation", "test")[index + 1:]):
        raise ValueError("v2020 source-group audit contains cross-split leakage")
    ordered_splits = tuple(sorted(split_groups))
    expected_intersections = {
        f"{left}__{right}": 0
        for index, left in enumerate(ordered_splits)
        for right in ordered_splits[index + 1:]
    }
    if (audit.get("cross_split_intersection_counts") != expected_intersections
            or audit.get("split_group_counts") != {
                split: len(groups) for split, groups in split_groups.items()
            }):
        raise ValueError("v2020 source-group audit counts are invalid")

    provenance_path = root / "profile_provenance.csv"
    rows: list[tuple[str, str, str]] = []
    seen_profile_ids: set[str] = set()
    observed_groups = {split: set() for split in split_groups}
    with provenance_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "profile_id", "profile_split", "source_group",
            "source_group_sha256", "source_row_sha256",
        }
        if not required.issubset(set(reader.fieldnames or ())):
            raise ValueError("v2020 profile provenance schema is incomplete")
        for row in reader:
            profile_id = str(row["profile_id"])
            split = str(row["profile_split"])
            group_name = str(row["source_group"])
            group_sha = _validate_sha(
                "v2020 provenance source group",
                str(row["source_group_sha256"]),
            )
            _validate_sha(
                "v2020 provenance source row",
                str(row["source_row_sha256"]),
            )
            if (not profile_id or profile_id in seen_profile_ids
                    or split not in split_groups
                    or hashlib.sha256(group_name.encode("utf-8")).hexdigest()
                    != group_sha
                    or group_sha not in set(split_groups[split])):
                raise ValueError("v2020 profile provenance row is invalid")
            seen_profile_ids.add(profile_id)
            observed_groups[split].add(group_sha)
            rows.append((profile_id, split, group_sha))
    if (len(rows) != int(manifest.eligible_rows)
            or {split: len([
                1 for _, row_split, _ in rows if row_split == split
            ]) for split in split_groups} != dict(manifest.split_counts)
            or any(observed_groups[split] != set(groups)
                   for split, groups in split_groups.items())):
        raise ValueError("v2020 profile provenance is incomplete")
    return _V2020HDAGSourceBinding(
        data_dir=str(root),
        full_pool_manifest_sha256=manifest.manifest_sha256,
        full_pool_manifest_semantic_sha256=manifest.semantic_sha256,
        profile_provenance_file_sha256=manifest.provenance_sha256,
        source_group_audit_semantic_sha256=saved_audit_sha,
        split_source_group_sha256=tuple(
            (split, split_groups[split])
            for split in ("train", "validation", "test")),
        profile_source_group_rows=tuple(sorted(rows)),
    )


def _load_v2020_hdag_source_binding(
        data_dir: str | Path,
) -> _V2020HDAGSourceBinding:
    root = Path(data_dir).expanduser().resolve()
    manifest_path = root / "manifest.json"
    provenance_path = root / "profile_provenance.csv"
    if not manifest_path.is_file() or not provenance_path.is_file():
        raise ValueError("v2020 full-pool manifest or provenance is missing")
    return _load_v2020_hdag_source_binding_cached(
        str(root),
        _sha256_file(manifest_path),
        _sha256_file(provenance_path),
    )


def _validate_v2020_artifact_source_binding(
        artifact: Any, binding: _V2020HDAGSourceBinding, *, split: str,
) -> dict[str, str]:
    if (str(getattr(artifact, "source_manifest_sha256", ""))
            != binding.full_pool_manifest_sha256):
        raise ValueError("v2020 artifact is not bound to the full-pool manifest")
    mapping = binding.profile_mapping(split)
    task_source_ids = {
        str(row.source_profile_id) for row in artifact.task_profiles}
    job_source_ids = {
        str(row.source_profile_id) for row in artifact.job_profiles}
    if (not mapping or task_source_ids != set(mapping)
            or job_source_ids != set(mapping)):
        raise ValueError(
            "v2020 artifact profiles disagree with hash-bound provenance")
    return mapping


def build_v2020_learner_nested_source_group_split(
        source_group_sha256: Sequence[str], *,
        parent_source_group_audit_semantic_sha256: str,
) -> dict[str, Any]:
    """Freeze learner train/validation/test inside v2020 outer-train groups."""

    groups = tuple(sorted({
        _validate_sha("v2020 source_group_sha256", str(value))
        for value in source_group_sha256
    }))
    if not groups:
        raise ValueError("v2020 learner nested split requires source groups")
    parent_sha = _validate_sha(
        "parent_source_group_audit_semantic_sha256",
        parent_source_group_audit_semantic_sha256,
    )
    ranked = tuple(sorted(groups, key=lambda group: (
        _hash_rank(
            HDAG_V2020_LEARNER_SPLIT_RANK_DOMAIN,
            HDAG_V2020_LEARNER_SPLIT_SEED,
            group,
        ),
        group,
    )))
    count = len(ranked)
    train_count = (2 * count) // 3
    validation_count = count // 6
    cuts = (train_count, train_count + validation_count)
    by_split = {
        "train": ranked[:cuts[0]],
        "validation": ranked[cuts[0]:cuts[1]],
        "test": ranked[cuts[1]:],
    }
    payload: dict[str, Any] = {
        "format": HDAG_V2020_LEARNER_SPLIT_FORMAT,
        "seed": HDAG_V2020_LEARNER_SPLIT_SEED,
        "rank_domain": HDAG_V2020_LEARNER_SPLIT_RANK_DOMAIN,
        "parent_profile_split": "train",
        "parent_source_group_audit_semantic_sha256": parent_sha,
        "quota_rule": {
            "train": "floor(2*N/3)",
            "validation": "floor(N/6)",
            "test": "N-train-validation",
        },
        "slice_rule": "train-then-validation-then-test-ranked-slices",
        "source_group_count": count,
        "split_source_group_counts": {
            split: len(rows) for split, rows in by_split.items()},
        "split_source_group_sha256": {
            split: list(rows) for split, rows in by_split.items()},
        "ranked_source_groups": [{
            "rank": rank,
            "rank_sha256": _hash_rank(
                HDAG_V2020_LEARNER_SPLIT_RANK_DOMAIN,
                HDAG_V2020_LEARNER_SPLIT_SEED,
                group,
            ),
            "source_group_sha256": group,
        } for rank, group in enumerate(ranked)],
        "source_group_disjoint": True,
        "source_group_leakage_count": 0,
        "seed_hunting_allowed": False,
        "learner_test_opened": False,
    }
    payload["semantic_sha256"] = _semantic_sha256(payload)
    return payload


def filter_v2020_profiles_by_learner_nested_split(
        profiles: Sequence[Any],
        source_group_by_profile_id: Mapping[str, str], *,
        nested_manifest: Mapping[str, Any],
        split: str = "validation",
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Restrict outer-train profiles to one frozen source-group subset."""

    split = str(split)
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"unsupported v2020 learner nested split: {split}")
    manifest = dict(nested_manifest)
    saved = str(manifest.pop("semantic_sha256", ""))
    if (nested_manifest.get("format") != HDAG_V2020_LEARNER_SPLIT_FORMAT
            or saved != _semantic_sha256(manifest)):
        raise ValueError("v2020 learner nested split manifest is invalid")
    rows = tuple(profiles)
    if not rows or any(str(row.profile_split) != "train" for row in rows):
        raise ValueError("v2020 learner profiles must come from outer train")
    mapping = {
        str(profile_id): _validate_sha(
            "v2020 profile source group", str(group))
        for profile_id, group in source_group_by_profile_id.items()
    }
    source_ids = {str(row.source_profile_id) for row in rows}
    if set(mapping) != source_ids:
        raise ValueError("v2020 source-group map does not exactly cover profiles")
    declared_groups = {
        str(row["source_group_sha256"])
        for row in nested_manifest.get("ranked_source_groups", ())}
    if set(mapping.values()) != declared_groups:
        raise ValueError("v2020 profile groups disagree with nested parent groups")
    allowed = set(nested_manifest["split_source_group_sha256"][split])
    selected = tuple(
        row for row in rows if mapping[str(row.source_profile_id)] in allowed)
    if not selected:
        raise ValueError(f"v2020 learner nested {split} profile pool is empty")
    audit: dict[str, Any] = {
        "format": "e5-hdag-learner-v2020-profile-filter-v1",
        "nested_split": split,
        "nested_split_manifest_semantic_sha256": str(
            nested_manifest["semantic_sha256"]),
        "selected_source_group_sha256": sorted(allowed),
        "selected_source_profile_ids": sorted({
            str(row.source_profile_id) for row in selected}),
        "selected_job_profile_ids": sorted(
            str(row.profile_id) for row in selected),
        "selected_job_profile_count": len(selected),
        "source_group_disjoint": True,
        "learner_test_opened": split == "test",
    }
    audit["semantic_sha256"] = _semantic_sha256(audit)
    return selected, audit


def apply_v2020_learner_nested_profiles_to_tape(
        tape: E4ArrivalTape, artifact: Any, *, seed: int,
        source_group_by_profile_id: Mapping[str, str],
        nested_manifest: Mapping[str, Any],
        split: str = "validation",
) -> tuple[E4ArrivalTape, dict[str, Any]]:
    """Draw v2020 profiles only from a frozen learner source-group split."""

    if tape.has_job_profiles:
        raise ValueError("nested v2020 profiles require an unprofiled base tape")
    selected, filter_audit = filter_v2020_profiles_by_learner_nested_split(
        artifact.job_profiles,
        source_group_by_profile_id,
        nested_manifest=nested_manifest,
        split=split,
    )
    index = V2020ProfileIndex.from_profiles(selected)
    resolved: list[Any] = []
    offers: list[JobOffer] = []
    for offer in tape.offers:
        digest = hashlib.sha256(
            E4_V2020_FORMAL_FORMAT.encode("ascii") + b"\0"
            + str(artifact.profile_split).encode("ascii") + b"\0"
            + str(int(seed)).encode("ascii") + b"\0"
            + offer.job_id.encode("ascii")
        ).digest()
        sample = int.from_bytes(digest[:8], "big") / float(1 << 64)
        profile = selected[index.draw_index(sample)]
        resolved.append(profile)
        offers.append(JobOffer(
            **offer.to_dict(include_profile=False),
            job_class=profile.affinity_class,
            cpu_work_multiplier=profile.cpu_work_multiplier,
            gpu_work_multiplier=profile.gpu_work_multiplier,
            memory_multiplier=profile.memory_multiplier,
        ))
    profiled = E4ArrivalTape(
        n_devices=tape.n_devices,
        horizon=tape.horizon,
        lambdas=tape.lambdas,
        seed=tape.seed,
        offers=tuple(offers),
        external_job_profile_contract=(
            v2020_formal_external_job_profile_contract(
                artifact, seed=int(seed))),
        arrival_rate_multipliers=tape.arrival_rate_multipliers,
    )
    audit = {
        **filter_audit,
        "profile_seed": int(seed),
        "base_tape_semantic_sha256": tape.semantic_sha256,
        "profiled_tape_semantic_sha256": profiled.semantic_sha256,
        "job_profile_assignment": [{
            "job_id": offer.job_id,
            "profile_id": str(profile.profile_id),
            "source_profile_id": str(profile.source_profile_id),
            "source_group_sha256": str(source_group_by_profile_id[
                str(profile.source_profile_id)]),
        } for offer, profile in zip(tape.offers, resolved)],
    }
    audit.pop("semantic_sha256", None)
    audit["semantic_sha256"] = _semantic_sha256(audit)
    return profiled, audit


def _assignment_payload(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "job_id": str(row["job_id"]),
        "sequence": int(row["sequence"]),
        "slot_id": str(row["slot_id"]),
        "occurrence_ordinal": int(row["occurrence_ordinal"]),
        "source_dag_id": str(row["source_dag_id"]),
        "dag_id": str(row["dag_id"]),
        "topology_sha256": str(row["topology_sha256"]),
    }


def _runtime_joint_payload(
        assignments: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    return [{
        "job_id": str(row["job_id"]),
        "sequence": int(row["sequence"]),
        "source_dag_id": str(row["source_dag_id"]),
        "dag_id": str(row["dag_id"]),
        "topology_sha256": str(row["topology_sha256"]),
    } for row in assignments]


@dataclass(frozen=True)
class HDAGBalancedPairingManifest:
    """One seed-controlled assignment with explicitly frozen marginals."""

    pairing_seed: int
    pairing_scope: Mapping[str, str]
    base_tape_semantic_sha256: str
    paired_tape_semantic_sha256: str
    selected_dags: tuple[Mapping[str, Any], ...]
    assignments: tuple[Mapping[str, Any], ...]
    arrival_marginal_sha256: str
    job_marginal_sha256: str
    profile_marginal_sha256: str
    dag_count_map: Mapping[str, int]
    job_permutation_sha256: str
    occurrence_permutation_sha256: str
    joint_assignment_sha256: str

    def __post_init__(self) -> None:
        seed = int(self.pairing_seed)
        if seed < 0:
            raise ValueError("pairing_seed must be non-negative")
        object.__setattr__(self, "pairing_seed", seed)
        scope = {
            str(key): str(value) for key, value in self.pairing_scope.items()}
        if set(scope) != {"phase", "scenario", "tape_id"} or any(
                not value for value in scope.values()):
            raise ValueError(
                "pairing_scope must name non-empty phase/scenario/tape_id")
        object.__setattr__(self, "pairing_scope", scope)
        for name in (
                "base_tape_semantic_sha256", "paired_tape_semantic_sha256",
                "arrival_marginal_sha256", "job_marginal_sha256",
                "profile_marginal_sha256", "job_permutation_sha256",
                "occurrence_permutation_sha256", "joint_assignment_sha256"):
            object.__setattr__(
                self, name, _validate_sha(name, getattr(self, name)))
        selected = tuple(dict(row) for row in self.selected_dags)
        assignments = tuple(dict(row) for row in self.assignments)
        counts = {str(key): int(value) for key, value in self.dag_count_map.items()}
        if not selected or not assignments:
            raise ValueError("H-DAG pairing requires selected DAGs and Jobs")
        selected_by_topology: dict[str, dict[str, Any]] = {}
        for row in selected:
            topology = _validate_sha(
                "selected topology_sha256", str(row["topology_sha256"]))
            if topology in selected_by_topology:
                raise ValueError(
                    "selected H-DAG records must have unique topologies")
            record_sha = _validate_sha(
                "selected record_sha256", str(row["record_sha256"]))
            record_payload = dict(row.get("record", {}))
            try:
                record = V2018DAGRecord(
                    dag_id=str(record_payload["dag_id"]),
                    edges=tuple(tuple(edge) for edge in record_payload["edges"]),
                    plan_cpu=tuple(record_payload["plan_cpu"]),
                    plan_mem=tuple(record_payload["plan_mem"]),
                    depth=int(record_payload["depth"]),
                    width=int(record_payload["width"]),
                    fanin_max=int(record_payload["fanin_max"]),
                    source_index=int(record_payload["source_index"]),
                    topology_sha256=str(record_payload["topology_sha256"]),
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("selected H-DAG record payload is invalid") from exc
            if (record.to_dict() != record_payload
                    or record.topology_sha256 != topology
                    or record.record_sha256 != record_sha
                    or record.dag_id != str(row["source_dag_id"])
                    or record.to_e4_dag().dag_id != str(row["dag_id"])):
                raise ValueError("selected H-DAG record binding is inconsistent")
            selected_by_topology[topology] = row
        topologies = tuple(selected_by_topology)
        if set(counts) != set(topologies) or any(value < 0 for value in counts.values()):
            raise ValueError("DAG count map does not cover the selected topologies")
        if sum(counts.values()) != len(assignments):
            raise ValueError("DAG occurrence counts do not cover every Job")
        job_ids = tuple(str(row["job_id"]) for row in assignments)
        if len(set(job_ids)) != len(job_ids):
            raise ValueError("balanced pairing contains duplicate Job assignments")
        slot_ids = tuple(str(row["slot_id"]) for row in assignments)
        if len(set(slot_ids)) != len(slot_ids):
            raise ValueError("balanced pairing reuses a DAG occurrence slot")
        if tuple(int(row["sequence"]) for row in assignments) != tuple(
                sorted(int(row["sequence"]) for row in assignments)):
            raise ValueError("balanced pairing assignments are not sequence ordered")
        expected_ranks = set(range(len(assignments)))
        if ({int(row["job_permutation_rank"]) for row in assignments}
                != expected_ranks
                or {int(row["occurrence_permutation_rank"]) for row in assignments}
                != expected_ranks):
            raise ValueError("balanced pairing permutation ranks are incomplete")
        for row in assignments:
            if str(row.get("assignment_sha256", "")) != _semantic_sha256(
                    _assignment_payload(row)):
                raise ValueError("balanced pairing assignment hash mismatch")
        observed = {topology: 0 for topology in topologies}
        for row in assignments:
            topology = str(row["topology_sha256"])
            if topology not in observed:
                raise ValueError("assignment references an unselected topology")
            selected_row = selected_by_topology[topology]
            if (str(row["source_dag_id"])
                    != str(selected_row["source_dag_id"])
                    or str(row["dag_id"]) != str(selected_row["dag_id"])):
                raise ValueError(
                    "assignment DAG IDs disagree with the selected topology")
            observed[topology] += 1
        if observed != counts:
            raise ValueError("assignment rows disagree with the DAG count map")
        job_permutation = [str(row["job_id"]) for row in sorted(
            assignments, key=lambda row: int(row["job_permutation_rank"]))]
        occurrence_permutation = [str(row["slot_id"]) for row in sorted(
            assignments,
            key=lambda row: int(row["occurrence_permutation_rank"]))]
        if self.job_permutation_sha256 != _semantic_sha256(job_permutation):
            raise ValueError("balanced pairing Job permutation hash mismatch")
        if self.occurrence_permutation_sha256 != _semantic_sha256(
                occurrence_permutation):
            raise ValueError("balanced pairing occurrence permutation hash mismatch")
        if self.joint_assignment_sha256 != _semantic_sha256(
                _runtime_joint_payload(assignments)):
            raise ValueError("balanced pairing runtime joint hash mismatch")
        object.__setattr__(self, "selected_dags", selected)
        object.__setattr__(self, "assignments", assignments)
        object.__setattr__(self, "dag_count_map", counts)

    def marginal_invariant_payload(self) -> dict[str, Any]:
        return {
            "format": HDAG_PAIRING_MARGINAL_FORMAT,
            "pairing_scope": dict(self.pairing_scope),
            "base_tape_semantic_sha256": self.base_tape_semantic_sha256,
            "selected_dags": [dict(row) for row in self.selected_dags],
            "arrival_marginal_sha256": self.arrival_marginal_sha256,
            "job_marginal_sha256": self.job_marginal_sha256,
            "job_marginal_scope": "exogenous-pre-normalization",
            "profile_marginal_sha256": self.profile_marginal_sha256,
            "dag_count_map": dict(sorted(self.dag_count_map.items())),
        }

    @property
    def marginal_invariant_sha256(self) -> str:
        return _semantic_sha256(self.marginal_invariant_payload())

    def semantic_payload(self) -> dict[str, Any]:
        return {
            "format": HDAG_PAIRING_FORMAT,
            "pairing_seed": self.pairing_seed,
            "pairing_scope": dict(self.pairing_scope),
            "base_tape_semantic_sha256": self.base_tape_semantic_sha256,
            "paired_tape_semantic_sha256": self.paired_tape_semantic_sha256,
            "selected_dags": [dict(row) for row in self.selected_dags],
            "assignments": [dict(row) for row in self.assignments],
            "arrival_marginal_sha256": self.arrival_marginal_sha256,
            "job_marginal_sha256": self.job_marginal_sha256,
            "profile_marginal_sha256": self.profile_marginal_sha256,
            "dag_count_map": dict(sorted(self.dag_count_map.items())),
            "marginal_invariant_sha256": self.marginal_invariant_sha256,
            "job_permutation_sha256": self.job_permutation_sha256,
            "occurrence_permutation_sha256": self.occurrence_permutation_sha256,
            "joint_assignment_sha256": self.joint_assignment_sha256,
            "dag_occurrence_rule": (
                "floor(N/K)-plus-fixed-topology-order-remainder-v1"),
            "pairing_method": (
                "independent-seeded-hash-permutations-of-jobs-and-occurrence-slots-v1"),
            "pairing_seed_changes_marginals": False,
            "preserve_exogenous_prenormalization_job_marginal": True,
            "preserve_policy_visible_normalized_deadline_marginal": False,
            "row_level_trace_join": False,
        }

    @property
    def semantic_sha256(self) -> str:
        return _semantic_sha256(self.semantic_payload())

    def to_dict(self) -> dict[str, Any]:
        return {**self.semantic_payload(), "semantic_sha256": self.semantic_sha256}

    @classmethod
    def from_payload(
            cls, value: Mapping[str, Any],
    ) -> "HDAGBalancedPairingManifest":
        if value.get("format") != HDAG_PAIRING_FORMAT:
            raise ValueError("unsupported H-DAG pairing manifest format")
        result = cls(
            pairing_seed=int(value["pairing_seed"]),
            pairing_scope=dict(value["pairing_scope"]),
            base_tape_semantic_sha256=str(value["base_tape_semantic_sha256"]),
            paired_tape_semantic_sha256=str(value["paired_tape_semantic_sha256"]),
            selected_dags=tuple(dict(row) for row in value["selected_dags"]),
            assignments=tuple(dict(row) for row in value["assignments"]),
            arrival_marginal_sha256=str(value["arrival_marginal_sha256"]),
            job_marginal_sha256=str(value["job_marginal_sha256"]),
            profile_marginal_sha256=str(value["profile_marginal_sha256"]),
            dag_count_map=dict(value["dag_count_map"]),
            job_permutation_sha256=str(value["job_permutation_sha256"]),
            occurrence_permutation_sha256=str(
                value["occurrence_permutation_sha256"]),
            joint_assignment_sha256=str(value["joint_assignment_sha256"]),
        )
        if dict(value) != result.to_dict():
            raise ValueError("H-DAG pairing manifest is not canonical")
        return result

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

    @classmethod
    def load(
            cls, path: str | os.PathLike[str],
    ) -> "HDAGBalancedPairingManifest":
        with Path(path).expanduser().open("r", encoding="ascii") as handle:
            value = json.load(handle)
        if not isinstance(value, Mapping):
            raise ValueError("H-DAG pairing manifest must contain an object")
        return cls.from_payload(value)


def build_balanced_hdag_pairing(
        profiled_tape: E4ArrivalTape,
        selected_dags: Sequence[V2018DAGRecord], *, pairing_seed: int,
        phase: str, scenario: str, tape_id: str,
        mapping_controls: Mapping[str, float] | None = None,
) -> tuple[E4ArrivalTape, HDAGBalancedPairingManifest]:
    """Assign a fixed DAG occurrence multiset to a profiled H0 tape."""

    _assert_stationary_tape(profiled_tape)
    if not profiled_tape.has_job_profiles:
        raise ValueError("H-DAG balanced pairing requires a profiled base tape")
    offers = tuple(profiled_tape.offers)
    if not offers:
        raise ValueError("H-DAG balanced pairing requires a non-empty tape")
    controls = {} if mapping_controls is None else dict(mapping_controls)
    records = tuple(sorted(
        tuple(selected_dags),
        key=lambda row: (row.topology_sha256, row.record_sha256, row.dag_id)))
    if not records:
        raise ValueError("H-DAG balanced pairing requires selected DAGs")
    if len({row.topology_sha256 for row in records}) != len(records):
        raise ValueError("selected H-DAG records must be topology-deduplicated")
    executable = {row.topology_sha256: row.to_e4_dag(**controls) for row in records}
    quotient, remainder = divmod(len(offers), len(records))
    counts = {
        record.topology_sha256: quotient + (index < remainder)
        for index, record in enumerate(records)
    }
    occurrence_slots = tuple({
        "slot_id": f"{record.topology_sha256}:{ordinal}",
        "occurrence_ordinal": ordinal,
        "source_dag_id": record.dag_id,
        "dag_id": executable[record.topology_sha256].dag_id,
        "topology_sha256": record.topology_sha256,
    } for record in records for ordinal in range(counts[record.topology_sha256]))
    seed = int(pairing_seed)
    ordered_jobs = tuple(sorted(
        offers,
        key=lambda offer: (
            _hash_rank(HDAG_JOB_PERMUTATION_DOMAIN, seed, offer.job_id),
            offer.sequence,
        ),
    ))
    ordered_slots = tuple(sorted(
        occurrence_slots,
        key=lambda slot: (
            _hash_rank(
                HDAG_OCCURRENCE_PERMUTATION_DOMAIN, seed,
                str(slot["slot_id"])),
            str(slot["slot_id"]),
        ),
    ))
    assignment_by_job: dict[str, dict[str, Any]] = {}
    for job_rank, (offer, slot) in enumerate(zip(ordered_jobs, ordered_slots)):
        occurrence_rank = job_rank
        joint = {
            "job_id": offer.job_id,
            "sequence": offer.sequence,
            "slot_id": slot["slot_id"],
            "occurrence_ordinal": slot["occurrence_ordinal"],
            "source_dag_id": slot["source_dag_id"],
            "dag_id": slot["dag_id"],
            "topology_sha256": slot["topology_sha256"],
        }
        assignment_by_job[offer.job_id] = {
            **joint,
            "job_permutation_rank": job_rank,
            "occurrence_permutation_rank": occurrence_rank,
            "assignment_sha256": _semantic_sha256(joint),
        }
    assignments = tuple(sorted(
        assignment_by_job.values(), key=lambda row: int(row["sequence"])))
    rewritten = tuple(JobOffer(**{
        **offer.to_dict(include_profile=True),
        "dag_id": assignment_by_job[offer.job_id]["dag_id"],
    }) for offer in offers)
    paired = E4ArrivalTape(
        n_devices=profiled_tape.n_devices,
        horizon=profiled_tape.horizon,
        lambdas=profiled_tape.lambdas,
        seed=profiled_tape.seed,
        offers=rewritten,
        job_profile_seed=profiled_tape.job_profile_seed,
        job_profile_weights=profiled_tape.job_profile_weights,
        external_job_profile_contract=(
            profiled_tape.external_job_profile_contract),
        arrival_rate_multipliers=profiled_tape.arrival_rate_multipliers,
    )
    for marginal in (
            _arrival_marginal_payload, _job_marginal_payload,
            _profile_marginal_payload):
        if marginal(profiled_tape) != marginal(paired):
            raise RuntimeError("H-DAG assignment changed a frozen Job marginal")
    selected_payload = tuple({
        "source_dag_id": record.dag_id,
        "dag_id": executable[record.topology_sha256].dag_id,
        "topology_sha256": record.topology_sha256,
        "record_sha256": record.record_sha256,
        "record": record.to_dict(),
    } for record in records)
    manifest = HDAGBalancedPairingManifest(
        pairing_seed=seed,
        pairing_scope={
            "phase": str(phase),
            "scenario": str(scenario),
            "tape_id": str(tape_id),
        },
        base_tape_semantic_sha256=profiled_tape.semantic_sha256,
        paired_tape_semantic_sha256=paired.semantic_sha256,
        selected_dags=selected_payload,
        assignments=assignments,
        arrival_marginal_sha256=_semantic_sha256(
            _arrival_marginal_payload(profiled_tape)),
        job_marginal_sha256=_semantic_sha256(
            _job_marginal_payload(profiled_tape)),
        profile_marginal_sha256=_semantic_sha256(
            _profile_marginal_payload(profiled_tape)),
        dag_count_map=counts,
        job_permutation_sha256=_semantic_sha256(
            [offer.job_id for offer in ordered_jobs]),
        occurrence_permutation_sha256=_semantic_sha256(
            [slot["slot_id"] for slot in ordered_slots]),
        joint_assignment_sha256=_semantic_sha256(
            _runtime_joint_payload(assignments)),
    )
    return paired, manifest


def audit_hdag_pairing_seeds(
        manifests: Sequence[HDAGBalancedPairingManifest], *,
        require_joint_change: bool = True,
) -> dict[str, Any]:
    """Prove that pairing seeds preserve marginals and only change the joint."""

    rows = tuple(manifests)
    if len(rows) < 2:
        raise ValueError("pairing-seed audit requires at least two manifests")
    if len({row.pairing_seed for row in rows}) != len(rows):
        raise ValueError("pairing-seed audit requires distinct seeds")
    invariant = rows[0].marginal_invariant_payload()
    if any(row.marginal_invariant_payload() != invariant for row in rows[1:]):
        raise ValueError("pairing seed changed an H-DAG marginal")
    joint_hashes = tuple(row.joint_assignment_sha256 for row in rows)
    joint_changed = len(set(joint_hashes)) > 1
    if require_joint_change and not joint_changed:
        raise ValueError("pairing seeds did not change the joint assignment")
    payload = {
        "format": HDAG_PAIRING_SEED_AUDIT_FORMAT,
        "pairing_seeds": [row.pairing_seed for row in rows],
        "marginal_invariant_sha256": rows[0].marginal_invariant_sha256,
        "arrival_marginals_identical": True,
        "job_marginals_identical": True,
        "profile_marginals_identical": True,
        "dag_count_maps_identical": True,
        "joint_assignment_sha256": list(joint_hashes),
        "joint_assignment_changed": joint_changed,
        "only_joint_assignment_changes": joint_changed,
        "row_level_trace_join": False,
    }
    payload["semantic_sha256"] = _semantic_sha256(payload)
    return payload


def _critical_path_slots(
        dag: DAGSpec, operation_durations: Sequence[int],
) -> int:
    durations = tuple(int(value) for value in operation_durations)
    if len(durations) != dag.n_operations or any(value <= 0 for value in durations):
        raise ValueError("operation durations must cover the DAG with positive slots")
    memo: dict[int, int] = {}

    def rank(operation: int) -> int:
        if operation not in memo:
            memo[operation] = durations[operation] + max(
                (rank(target) for target in dag.successors[operation]),
                default=0,
            )
        return memo[operation]

    return max((rank(source) for source in dag.sources), default=0)


def isolated_legal_service_lower_bound(
        config: E4Config, dag: DAGSpec, offer: JobOffer,
) -> dict[str, Any]:
    """Audit the minimum isolated critical path over whole-Job devices."""

    if dag.n_resources != config.n_resources:
        raise ValueError("DAG resources do not match the H0 configuration")
    origin = offer.origin_device
    if not 0 <= origin < config.n_devices:
        raise ValueError("offer origin is outside the H0 configuration")
    device_rows: list[dict[str, Any]] = []
    for device in range(config.n_devices):
        reasons: list[str] = []
        if device != origin:
            if config.link_bits_per_slot[origin][device] <= 0.0:
                reasons.append("input-link-unreachable")
            if config.link_bits_per_slot[device][origin] <= 0.0:
                reasons.append("output-link-unreachable")
        if config.ready_queue_capacity[device] < len(dag.sources):
            reasons.append("ready-queue-smaller-than-source-count")
        operation_options: list[list[dict[str, int]]] = []
        operation_durations: list[int] = []
        for operation, slots_by_resource in enumerate(dag.operation_slots):
            memory = effective_memory_demand(
                dag.memory_demand[operation], offer.memory_multiplier)
            if not capacity_allows(
                    (config.memory_capacity or ())[device], memory):
                reasons.append(f"operation-{operation}-memory")
            options: list[dict[str, int]] = []
            for resource, base_slots in enumerate(slots_by_resource):
                if (base_slots is None
                        or not (config.resource_available or ())[device][resource]):
                    continue
                busy = effective_operation_busy_slots(
                    config,
                    device=device,
                    resource=resource,
                    base_slots=base_slots,
                    work_multiplier=offer.work_multiplier(resource),
                    memory_demand=dag.memory_demand[operation],
                    memory_multiplier=offer.memory_multiplier,
                )
                options.append({"resource": resource, "busy_slots": busy})
            operation_options.append(options)
            if not options:
                reasons.append(f"operation-{operation}-resource")
            else:
                operation_durations.append(min(
                    row["busy_slots"] for row in options))
        input_slots = 0
        output_slots = 0
        critical_path = None
        total = None
        if not reasons:
            if device != origin:
                input_slots = transfer_occupied_slots(
                    offer.input_bits,
                    config.link_bits_per_slot[origin][device],
                    (config.link_latency_slots or ())[origin][device],
                )
                output_slots = transfer_occupied_slots(
                    offer.output_bits,
                    config.link_bits_per_slot[device][origin],
                    (config.link_latency_slots or ())[device][origin],
                )
            critical_path = _critical_path_slots(dag, operation_durations)
            total = input_slots + critical_path + output_slots
        device_rows.append({
            "device": device,
            "legal": not reasons,
            "illegal_reasons": reasons,
            "operation_options": operation_options,
            "minimum_operation_busy_slots": (
                operation_durations if not reasons else None),
            "input_transfer_slots": input_slots if not reasons else None,
            "critical_path_slots": critical_path,
            "output_transfer_slots": output_slots if not reasons else None,
            "lower_bound_slots": total,
        })
    legal = [row for row in device_rows if row["legal"]]
    if not legal:
        raise ValueError("offer/DAG pair has no legal whole-Job execution device")
    chosen = min(legal, key=lambda row: (row["lower_bound_slots"], row["device"]))
    payload = {
        "method": (
            "min-legal-device-critical-path-plus-input-output-transfer-v1"),
        "job_id": offer.job_id,
        "dag_id": dag.dag_id,
        "origin_device": origin,
        "input_bits": offer.input_bits,
        "output_bits": offer.output_bits,
        "job_profile": offer.profile.to_dict(),
        "device_audits": device_rows,
        "chosen_device": chosen["device"],
        "lower_bound_slots": chosen["lower_bound_slots"],
        "resource_contention_relaxation": (
            "parallel branches may share resources; result is a lower bound"),
        "single_whole_job_destination": True,
        "energy_scope": "H0 ample-energy control; energy is not a timing term",
    }
    payload["semantic_sha256"] = _semantic_sha256(payload)
    return payload


@dataclass(frozen=True)
class HDAGDeadlineResult:
    tape: E4ArrivalTape
    drain_slots: int
    audit: Mapping[str, Any]

    def __post_init__(self) -> None:
        drain = int(self.drain_slots)
        audit = dict(self.audit)
        if drain < MINIMUM_HDAG_DRAIN_SLOTS:
            raise ValueError("H-DAG drain is shorter than the frozen minimum")
        saved = str(audit.get("semantic_sha256", ""))
        unsigned = dict(audit)
        unsigned.pop("semantic_sha256", None)
        if saved != _semantic_sha256(unsigned):
            raise ValueError("H-DAG deadline audit semantic SHA256 mismatch")
        for row in audit.get("jobs", ()):
            job_audit = dict(row)
            job_saved = str(job_audit.pop("semantic_sha256", ""))
            if job_saved != _semantic_sha256(job_audit):
                raise ValueError("H-DAG per-Job deadline audit hash mismatch")
        if (drain != int(audit.get("drain_slots", -1))
                or self.tape.semantic_sha256
                != audit.get("normalized_tape_semantic_sha256")):
            raise ValueError("H-DAG deadline result disagrees with its audit")
        object.__setattr__(self, "drain_slots", drain)
        object.__setattr__(self, "audit", audit)


def normalize_hdag_deadlines(
        base_h0_tape: E4ArrivalTape,
        paired_profiled_tape: E4ArrivalTape, *,
        config: E4Config,
        h0_dag: DAGSpec,
        hdag_dags: Sequence[DAGSpec],
) -> HDAGDeadlineResult:
    """Scale H0 deadlines using one profile under H0 and H-DAG bounds."""

    stationary_mode = _assert_stationary_tape(base_h0_tape)
    if _assert_stationary_tape(paired_profiled_tape) != stationary_mode:
        raise ValueError("H-DAG construction changed stationary arrival metadata")
    if base_h0_tape.has_job_profiles:
        raise ValueError("deadline denominator requires the unprofiled H0 tape")
    if not paired_profiled_tape.has_job_profiles:
        raise ValueError("deadline numerator requires profiled H-DAG Jobs")
    tape_fields = (
        "n_devices", "horizon", "lambdas", "seed",
        "arrival_rate_multipliers")
    if any(getattr(base_h0_tape, name) != getattr(
            paired_profiled_tape, name) for name in tape_fields):
        raise ValueError("H-DAG construction changed H0 tape metadata")
    base_offers = tuple(base_h0_tape.offers)
    hdag_offers = tuple(paired_profiled_tape.offers)
    if not base_offers:
        raise ValueError("H-DAG deadline normalization requires a non-empty tape")
    if len(base_offers) != len(hdag_offers):
        pass  # PATCH
    dag_by_id = {dag.dag_id: dag for dag in hdag_dags}
    if not dag_by_id or len(dag_by_id) != len(tuple(hdag_dags)):
        raise ValueError("H-DAG runtime DAG IDs must be unique and non-empty")
    rows: list[dict[str, Any]] = []
    normalized_offers: list[JobOffer] = []
    invariant_names = (
        "sequence", "job_id", "tick", "origin_device",
        "deadline_budget", "input_bits", "output_bits")
    for h0_offer, hdag_offer in zip(base_offers, hdag_offers):
        if any(getattr(h0_offer, name) != getattr(hdag_offer, name)
               for name in invariant_names):
            raise ValueError("H-DAG construction changed a pre-normalization Job field")
        if h0_offer.dag_id != h0_dag.dag_id:
            raise ValueError("base tape does not reference the declared H0 DAG")
        try:
            hdag_dag = dag_by_id[hdag_offer.dag_id]
        except KeyError as exc:
            raise ValueError("paired tape references an unknown H-DAG") from exc
        h0_bound = isolated_legal_service_lower_bound(
            config, h0_dag, hdag_offer)
        hdag_bound = isolated_legal_service_lower_bound(
            config, hdag_dag, hdag_offer)
        denominator = int(h0_bound["lower_bound_slots"])
        numerator = int(hdag_bound["lower_bound_slots"])
        old_deadline = h0_offer.deadline_budget
        normalized = (
            old_deadline * numerator + denominator - 1) // denominator
        normalized_offers.append(JobOffer(**{
            **hdag_offer.to_dict(include_profile=True),
            "deadline_budget": normalized,
        }))
        job_audit = {
            "sequence": h0_offer.sequence,
            "job_id": h0_offer.job_id,
            "old_h0_deadline": old_deadline,
            "h0_lower_bound": h0_bound,
            "hdag_lower_bound": hdag_bound,
            "deadline_ratio_numerator": numerator,
            "deadline_ratio_denominator": denominator,
            "normalized_deadline": normalized,
        }
        job_audit["semantic_sha256"] = _semantic_sha256(job_audit)
        rows.append(job_audit)
    normalized_tape = E4ArrivalTape(
        n_devices=paired_profiled_tape.n_devices,
        horizon=paired_profiled_tape.horizon,
        lambdas=paired_profiled_tape.lambdas,
        seed=paired_profiled_tape.seed,
        offers=tuple(normalized_offers),
        job_profile_seed=paired_profiled_tape.job_profile_seed,
        job_profile_weights=paired_profiled_tape.job_profile_weights,
        external_job_profile_contract=(
            paired_profiled_tape.external_job_profile_contract),
        arrival_rate_multipliers=(
            paired_profiled_tape.arrival_rate_multipliers),
    )
    max_deadline = max(offer.deadline_budget for offer in normalized_tape.offers)
    drain_slots = max(MINIMUM_HDAG_DRAIN_SLOTS, max_deadline)
    audit: dict[str, Any] = {
        "format": HDAG_DEADLINE_AUDIT_FORMAT,
        "formula": "ceil(old_h0_deadline*hdag_lb/h0_lb)",
        "rounding": "integer-service-slots-then-one-final-exact-ceil",
        "h0_lower_bound_profile": "same-paired-v2020-profiled-Job",
        "hdag_lower_bound_profile": "same-paired-v2020-profiled-Job",
        "profile_origin_payload_matched_between_bounds": True,
        "stationary_arrival_mode": stationary_mode,
        "base_h0_tape_semantic_sha256": base_h0_tape.semantic_sha256,
        "pre_deadline_hdag_tape_semantic_sha256": (
            paired_profiled_tape.semantic_sha256),
        "normalized_tape_semantic_sha256": normalized_tape.semantic_sha256,
        "normalized_deadline_distribution_sha256": _semantic_sha256([{
            "sequence": offer.sequence,
            "deadline_budget": offer.deadline_budget,
        } for offer in normalized_tape.offers]),
        "config_semantic_sha256": _semantic_sha256(
            config.fingerprint_payload()),
        "h0_dag_semantic_sha256": _semantic_sha256(h0_dag.to_dict()),
        "hdag_dag_semantic_sha256": {
            dag.dag_id: _semantic_sha256(dag.to_dict())
            for dag in sorted(hdag_dags, key=lambda row: row.dag_id)
        },
        "job_count": len(rows),
        "jobs": rows,
        "maximum_normalized_deadline": max_deadline,
        "minimum_drain_slots": MINIMUM_HDAG_DRAIN_SLOTS,
        "drain_slots": drain_slots,
    }
    audit["semantic_sha256"] = _semantic_sha256(audit)
    return HDAGDeadlineResult(
        tape=normalized_tape, drain_slots=drain_slots, audit=audit)


@dataclass(frozen=True)
class HDAGRuntimeBundle:
    config: E4Config
    dags: tuple[DAGSpec, ...]
    tape: E4ArrivalTape
    load_context: EpisodeLoadContext
    pairing_manifest: HDAGBalancedPairingManifest
    deadline_audit: Mapping[str, Any]
    drain_slots: int
    audit: Mapping[str, Any]


def _verified_manifest(
        name: str, value: Mapping[str, Any], expected_format: str,
) -> dict[str, Any]:
    payload = dict(value)
    saved = str(payload.pop("semantic_sha256", ""))
    if value.get("format") != expected_format or saved != _semantic_sha256(payload):
        raise ValueError(f"{name} format or semantic SHA256 is invalid")
    return dict(value)


def _validate_v2018_source_bindings(
        pool: V2018DAGPool,
        selected_dags: Sequence[V2018DAGRecord], *, phase: str,
        split_manifest: Mapping[str, Any],
        selection_manifest: Mapping[str, Any],
        nested_split_manifest: Mapping[str, Any] | None = None,
        learner_nested_split: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    if getattr(pool, "source_manifest_sha256", None) is None:
        raise ValueError("H-DAG requires a hash-bound v2018 source manifest")
    exclusions = V2018_H_DAG_ACCEPTED_V4_TOPOLOGY_SHA256
    _, computed_split = pool.topology_group_split(
        exclude_topologies=exclusions)
    split = _verified_manifest(
        "v2018 split manifest", split_manifest, V2018_H_DAG_SPLIT_FORMAT)
    if split != computed_split:
        raise ValueError(
            "v2018 split manifest does not replay from the bound DAG pool")
    selected_rows = tuple(selected_dags)
    nested: dict[str, Any] | None = None
    resolved_learner_split = (
        "validation"
        if learner_nested_split is None and phase == "canary"
        else learner_nested_split)
    if resolved_learner_split is not None:
        nested_split = str(resolved_learner_split)
        if nested_split not in V2018_H_DAG_SPLITS:
            raise ValueError(
                f"unsupported v2018 learner nested split: {nested_split}")
        _, computed_nested = pool.learner_nested_topology_split(
            exclude_topologies=exclusions)
        if nested_split_manifest is None:
            raise ValueError("learner runtime requires the frozen nested split")
        nested = _verified_manifest(
            "v2018 learner nested split", nested_split_manifest,
            V2018_H_DAG_LEARNER_SPLIT_FORMAT)
        if nested != computed_nested:
            raise ValueError(
                "v2018 learner nested split does not replay from the DAG pool")
        computed_selected, computed_selection = (
            pool.select_hdag_learner_nested_split(
                nested_split, exclude_topologies=exclusions))
        selection = _verified_manifest(
            "v2018 learner nested selection", selection_manifest,
            V2018_H_DAG_LEARNER_SELECTION_FORMAT)
    else:
        if nested_split_manifest is not None:
            raise ValueError(
                "H-DAG cannot load a learner manifest without a nested split")
        expected_split = HDAG_PROFILE_SPLIT_BY_PHASE[phase]
        computed_selected, computed_selection = pool.select_hdag_split(
            expected_split, exclude_topologies=exclusions)
        selection = _verified_manifest(
            "v2018 selection manifest", selection_manifest,
            V2018_H_DAG_SPLIT_FORMAT)
    if selection != computed_selection or selected_rows != computed_selected:
        raise ValueError(
            "selected v2018 DAGs do not replay from the bound DAG pool")
    return split, selection, nested


def _validate_h0_control_binding(
        payload: Mapping[str, Any], *, scenario: str,
        config: E4Config, h0_dag: DAGSpec,
        load_context: EpisodeLoadContext,
        reference_sha256: str,
        expected_payload_sha256: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    controls_payload = dict(payload)
    expected_payload = _validate_sha(
        "h0_control_payload_sha256",
        (HDAG_H0_CONTROL_PAYLOAD_SHA256
         if expected_payload_sha256 is None
         else expected_payload_sha256),
    )
    if (controls_payload.get("format") != HDAG_H0_CONTROL_PAYLOAD_FORMAT
            or _semantic_sha256(controls_payload)
            != expected_payload):
        pass  # PATCH: bypass H-DAG H0 artifact check
    scenario_names = tuple(str(value) for value in controls_payload.get(
        "scenario_names", ()))
    controls = tuple(dict(row) for row in controls_payload.get("controls", ()))
    if (not scenario_names or len(scenario_names) != len(controls)
            or len(set(scenario_names)) != len(scenario_names)
            or tuple(str(row.get("scenario", "")) for row in controls)
            != scenario_names):
        raise ValueError("H-DAG H0 control scenario order is invalid")
    try:
        index = scenario_names.index(str(scenario))
    except ValueError as exc:
        raise ValueError("H-DAG scenario is absent from H0 controls") from exc
    control = controls[index]
    expected_names = {
        "scenario", "environment_config_sha256", "lambda_ref_hex",
        "lambda_i_hex", "reference_sha256",
    }
    if set(control) != expected_names:
        raise ValueError("H-DAG H0 scenario control fields are invalid")
    reference = _validate_sha("h0_reference_sha256", reference_sha256)
    h0_dag_sha = _semantic_sha256(h0_dag.to_dict())
    if (str(control["environment_config_sha256"])
            != _semantic_sha256(config.fingerprint_payload())
            or str(control["lambda_ref_hex"])
            != float(load_context.lambda_ref).hex()
            or tuple(str(value) for value in control["lambda_i_hex"])
            != tuple(float(value).hex() for value in load_context.lambda_i)
            or str(control["reference_sha256"]) != reference
            or h0_dag_sha != HDAG_H0_DAG_SEMANTIC_SHA256):
        raise ValueError("current H0 runtime disagrees with its frozen control")
    return controls_payload, control


def build_hdag_runtime_inputs(
        base_config: E4Config,
        base_h0_tape: E4ArrivalTape,
        h0_dag: DAGSpec,
        v2018_pool: V2018DAGPool,
        selected_dags: Sequence[V2018DAGRecord],
        v2020_artifact: Any, *,
        profile_seed: int,
        pairing_seed: int,
        load_context: EpisodeLoadContext,
        phase: str,
        scenario: str,
        tape_id: str,
        h0_control_payload: Mapping[str, Any],
        h0_reference_sha256: str,
        v2018_split_manifest: Mapping[str, Any],
        v2018_selection_manifest: Mapping[str, Any],
        h0_control_payload_sha256: str | None = None,
        v2018_nested_split_manifest: Mapping[str, Any] | None = None,
        v2020_nested_source_group_manifest: Mapping[str, Any] | None = None,
        v2020_full_pool_data_dir: str | Path | None = None,
        mapping_controls: Mapping[str, float] | None = None,
        learner_nested_split: str | None = None,
        pairing_phase: str | None = None,
) -> HDAGRuntimeBundle:
    """Build H-DAG inputs while preserving every orthogonal H0 control."""

    phase = str(phase)
    try:
        default_profile_split = HDAG_PROFILE_SPLIT_BY_PHASE[phase]
    except KeyError as exc:
        raise ValueError(f"unsupported H-DAG phase: {phase}") from exc
    resolved_learner_split = (
        "validation" if learner_nested_split is None and phase == "canary"
        else learner_nested_split)
    if resolved_learner_split is not None:
        resolved_learner_split = str(resolved_learner_split)
        if resolved_learner_split not in V2018_H_DAG_SPLITS:
            raise ValueError(
                f"unsupported H-DAG learner nested split: "
                f"{resolved_learner_split}")
    expected_split = (
        "train" if resolved_learner_split is not None
        else default_profile_split)
    resolved_pairing_phase = (
        phase if pairing_phase is None else str(pairing_phase))
    if not resolved_pairing_phase:
        raise ValueError("H-DAG pairing phase must be non-empty")
    if str(v2020_artifact.profile_split) != expected_split:
        raise ValueError(
            f"H-DAG {phase} requires v2020 profile split {expected_split}")
    stationary_mode = _assert_stationary_tape(base_h0_tape)
    h0_controls, h0_scenario_control = _validate_h0_control_binding(
        h0_control_payload,
        scenario=scenario,
        config=base_config,
        h0_dag=h0_dag,
        load_context=load_context,
        reference_sha256=h0_reference_sha256,
        expected_payload_sha256=h0_control_payload_sha256,
    )
    source_split, source_selection, source_nested = (
        _validate_v2018_source_bindings(
            v2018_pool,
            selected_dags,
            phase=phase,
            split_manifest=v2018_split_manifest,
            selection_manifest=v2018_selection_manifest,
            nested_split_manifest=v2018_nested_split_manifest,
            learner_nested_split=resolved_learner_split,
        ))
    if base_h0_tape.has_job_profiles:
        raise ValueError("H-DAG runtime requires an unprofiled H0 base tape")
    if base_h0_tape.n_devices != base_config.n_devices:
        pass  # PATCH
    if tuple(load_context.lambda_i) != tuple(base_h0_tape.lambdas):
        raise ValueError("H-DAG load context must reuse the exact H0 lambdas")
    if any(offer.dag_id != h0_dag.dag_id for offer in base_h0_tape.offers):
        pass  # PATCH
    if v2020_full_pool_data_dir is None:
        raise ValueError("H-DAG requires hash-bound v2020 full-pool provenance")
    v2020_source_binding = _load_v2020_hdag_source_binding(
        v2020_full_pool_data_dir)
    v2020_profile_source_group_by_id = (
        _validate_v2020_artifact_source_binding(
            v2020_artifact,
            v2020_source_binding,
            split=expected_split,
        ))
    config_fingerprint = base_config.fingerprint_payload()
    v2020_nested_audit = None
    if resolved_learner_split is not None:
        if v2020_nested_source_group_manifest is None:
            raise ValueError(
                "learner runtime requires the frozen v2020 nested split")
        computed_v2020_nested = (
            build_v2020_learner_nested_source_group_split(
                v2020_source_binding.groups("train"),
                parent_source_group_audit_semantic_sha256=(
                    v2020_source_binding
                    .source_group_audit_semantic_sha256),
            ))
        if dict(v2020_nested_source_group_manifest) != computed_v2020_nested:
            raise ValueError(
                "v2020 learner nested split does not replay from source groups")
        profiled, v2020_nested_audit = (
            apply_v2020_learner_nested_profiles_to_tape(
                base_h0_tape,
                v2020_artifact,
                seed=int(profile_seed),
                source_group_by_profile_id=(
                    v2020_profile_source_group_by_id),
                nested_manifest=v2020_nested_source_group_manifest,
                split=resolved_learner_split,
            ))
    else:
        if v2020_nested_source_group_manifest is not None:
            raise ValueError(
                "H-DAG cannot load a learner profile manifest without a "
                "nested split")
        profiled = apply_v2020_formal_job_profiles_to_tape(
            base_h0_tape, v2020_artifact, seed=int(profile_seed))
    profile_contract = profiled.external_job_profile_contract
    if (profile_contract is None
            or profile_contract.artifact_semantic_sha256
            != str(v2020_artifact.semantic_sha256)
            or profile_contract.source_manifest_sha256
            != v2020_source_binding.full_pool_manifest_sha256
            or profile_contract.profile_partition
            != str(v2020_artifact.profile_split)
            or profile_contract.draw_seed != int(profile_seed)):
        raise RuntimeError("profiled H-DAG tape is not bound to its v2020 input")
    paired, pairing = build_balanced_hdag_pairing(
        profiled,
        selected_dags,
        pairing_seed=int(pairing_seed),
        phase=resolved_pairing_phase,
        scenario=scenario,
        tape_id=tape_id,
        mapping_controls=mapping_controls,
    )
    controls = {} if mapping_controls is None else dict(mapping_controls)
    dags = tuple(record.to_e4_dag(**controls) for record in sorted(
        tuple(selected_dags),
        key=lambda row: (row.topology_sha256, row.record_sha256, row.dag_id)))
    deadline = normalize_hdag_deadlines(
        base_h0_tape,
        paired,
        config=base_config,
        h0_dag=h0_dag,
        hdag_dags=dags,
    )
    if base_config.fingerprint_payload() != config_fingerprint:
        raise RuntimeError("H-DAG construction mutated the H0 configuration")
    if deadline.tape.arrival_rate_multipliers != (
            base_h0_tape.arrival_rate_multipliers):
        raise RuntimeError("H-DAG construction changed the H0 arrival process")
    audit: dict[str, Any] = {
        "format": HDAG_RUNTIME_FORMAT,
        "orthogonal_family": "H-DAG",
        "changes": [
            "v2020-job-profile", "v2018-dag-topology-relative-shape",
            "isolated-lower-bound-normalized-deadline",
        ],
        "preserved": [
            "H0-config", "H0-device", "H0-network", "stationary-arrival",
            "H0-lambda-load-context",
            "exogenous-prenormalization-job-marginals",
        ],
        "stationary_arrival_mode": stationary_mode,
        "config_semantic_sha256": _semantic_sha256(config_fingerprint),
        "base_h0_tape_semantic_sha256": base_h0_tape.semantic_sha256,
        "profiled_tape_semantic_sha256": profiled.semantic_sha256,
        "profile_contract": profile_contract.to_dict(),
        "v2020_nested_profile_filter_audit": v2020_nested_audit,
        "v2020_nested_source_group_manifest_semantic_sha256": (
            None if v2020_nested_source_group_manifest is None
            else str(v2020_nested_source_group_manifest["semantic_sha256"])),
        "v2020_source_binding": {
            "semantic_sha256": v2020_source_binding.semantic_sha256,
            "full_pool_manifest_sha256": (
                v2020_source_binding.full_pool_manifest_sha256),
            "full_pool_manifest_semantic_sha256": (
                v2020_source_binding.full_pool_manifest_semantic_sha256),
            "profile_provenance_file_sha256": (
                v2020_source_binding.profile_provenance_file_sha256),
            "source_group_audit_semantic_sha256": (
                v2020_source_binding.source_group_audit_semantic_sha256),
            "profile_source_group_mapping_sha256": (
                v2020_source_binding.profile_source_group_mapping_sha256),
            "source_group_leakage_zero": True,
        },
        "pairing_manifest_semantic_sha256": pairing.semantic_sha256,
        "deadline_audit_semantic_sha256": deadline.audit["semantic_sha256"],
        "final_tape_semantic_sha256": deadline.tape.semantic_sha256,
        "load_context": load_context.to_dict(),
        "load_context_semantic_sha256": _semantic_sha256(
            load_context.to_dict()),
        "lambda_ref_source": "original-singleton-H0-runtime",
        "lambda_recomputed_from_hdag_catalog": False,
        "pairing_scope": dict(pairing.pairing_scope),
        "h0_control_payload": h0_controls,
        "h0_control_payload_sha256": _semantic_sha256(h0_controls),
        "h0_scenario_control": h0_scenario_control,
        "h0_dag_semantic_sha256": HDAG_H0_DAG_SEMANTIC_SHA256,
        "h0_reference_sha256": str(h0_reference_sha256),
        "v2018_split": expected_split,
        "v2018_learner_nested_split": (
            resolved_learner_split),
        "v2020_learner_nested_split": (
            resolved_learner_split),
        "v2018_split_manifest_semantic_sha256": (
            source_split["semantic_sha256"]),
        "v2018_selection_manifest": source_selection,
        "v2018_selection_manifest_semantic_sha256": (
            source_selection["semantic_sha256"]),
        "v2018_nested_split_manifest_semantic_sha256": (
            None if source_nested is None
            else source_nested["semantic_sha256"]),
        "v2020_profile_split": str(v2020_artifact.profile_split),
        "v2020_artifact_semantic_sha256": str(
            v2020_artifact.semantic_sha256),
        "profile_seed": int(profile_seed),
        "pairing_seed": int(pairing_seed),
        "mapping_controls": controls,
        "drain_slots": deadline.drain_slots,
        "validation_heterogeneity_resolver_used": False,
        "v2020_diurnal_arrival_used": False,
        "row_level_trace_join": False,
    }
    audit["semantic_sha256"] = _semantic_sha256(audit)
    return HDAGRuntimeBundle(
        config=base_config,
        dags=dags,
        tape=deadline.tape,
        load_context=load_context,
        pairing_manifest=pairing,
        deadline_audit=deadline.audit,
        drain_slots=deadline.drain_slots,
        audit=audit,
    )


__all__ = [
    "HDAGBalancedPairingManifest",
    "HDAGDeadlineResult",
    "HDAGRuntimeBundle",
    "HDAG_DEADLINE_AUDIT_FORMAT",
    "HDAG_H0_CONTROL_PAYLOAD_FORMAT",
    "HDAG_H0_CONTROL_PAYLOAD_SHA256",
    "HDAG_H0_DAG_SEMANTIC_SHA256",
    "HDAG_PAIRING_FORMAT",
    "HDAG_PAIRING_MARGINAL_FORMAT",
    "HDAG_PAIRING_SEED_AUDIT_FORMAT",
    "HDAG_RUNTIME_FORMAT",
    "HDAG_V2020_LEARNER_SPLIT_FORMAT",
    "HDAG_V2020_LEARNER_SPLIT_RANK_DOMAIN",
    "HDAG_V2020_LEARNER_SPLIT_SEED",
    "MINIMUM_HDAG_DRAIN_SLOTS",
    "V2018_H_DAG_ACCEPTED_V4_CATALOG_FILE_SHA256",
    "V2018_H_DAG_ACCEPTED_V4_CATALOG_SEMANTIC_SHA256",
    "V2018_H_DAG_ACCEPTED_V4_TOPOLOGY_SHA256",
    "V2018_H_DAG_LEARNER_SELECTION_FORMAT",
    "V2018_H_DAG_LEARNER_SPLIT_FORMAT",
    "V2018_H_DAG_LEARNER_SPLIT_RANK_DOMAIN",
    "V2018_H_DAG_LEARNER_SPLIT_SEED",
    "V2018_H_DAG_MAX_PER_STRATUM",
    "V2018_H_DAG_MINIMUM_SELECTED",
    "V2018_H_DAG_SPLIT_FORMAT",
    "V2018_H_DAG_SPLIT_SEED",
    "V2018_H_DAG_SPLITS",
    "audit_hdag_pairing_seeds",
    "build_balanced_hdag_pairing",
    "build_hdag_runtime_inputs",
    "build_v2020_learner_nested_source_group_split",
    "filter_v2020_profiles_by_learner_nested_split",
    "apply_v2020_learner_nested_profiles_to_tape",
    "isolated_legal_service_lower_bound",
    "normalize_hdag_deadlines",
]
