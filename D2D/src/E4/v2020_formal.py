"""Formal Alibaba GPU v2020 calibration and fixed-DAG Job fusion.

The v2018 input contributes DAG topology.  The v2020 input contributes only
population-calibrated Job marginals, device marginals, and arrival intensity.
There is no row-level join between the two trace releases.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from bisect import bisect_right
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Optional, Sequence

from .model import DAGSpec, E4Config, effective_operation_busy_slots
from .v2020_adapter import V2020ArrivalBin, V2020DeviceClass


E4_V2020_FORMAL_FORMAT = "e4-alibaba-gpu-v2020-calibration-v2"
E4_V2020_DAG_FUSION_FORMAT = "e4-v2020-fixed-dag-job-demand-v1"
PROFILE_SOURCE_V2020_FORMAL = "alibaba-v2020-full-pool"
V2020_FORMAL_SOURCE_FORMAT = "alibaba-gpu-v2020-formal-profile-v2"
V2020_FULL_POOL_SOURCE_FORMAT = "alibaba-gpu-v2020-full-pool-v1"
V2020_POPULATION_NORMALIZATION_FORMAT = (
    "alibaba-gpu-v2020-population-normalization-v1")
V2020_PROFILE_SPLITS = ("train", "validation", "test")
V2020_PROFILE_SPLIT_COUNTS = {"train": 128, "validation": 32, "test": 32}
# This remains the compact CI panel's declaration.  Formal artifacts no longer
# use it as a validity gate: production pool counts are observed and persisted.
V2020_PROFILE_COUNT_POLICY = "observed-per-source-group-split-v1"
V2020_FORMAL_WEIGHTINGS = ("trace", "balanced", "group-balanced")
DEFAULT_V2020_FORMAL_DATA_DIR = (
    Path(__file__).resolve().parent / "data" / "alibaba_gpu_v2020_formal")

_MEAN_TOLERANCE = 1e-10
_TASK_HEADER = (
    "profile_id", "profile_split", "quality_tier", "source_job_name",
    "source_task_name", "source_inst_id", "source_group", "workload",
    "gpu_type", "gpu_type_spec", "inst_num", "plan_cpu_percent",
    "plan_mem_gb", "plan_gpu_percent", "task_duration_s", "job_elapsed_s",
    "scheduling_wait_s", "submit_time_s", "group_count", "gpu_type_count",
    "stratum_population", "trace_weight", "balanced_weight",
)
_FULL_POOL_TASK_HEADER = _TASK_HEADER + (
    "group_balanced_weight", "source_group_sha256", "source_row_sha256",
)
_DEVICE_HEADER = (
    "profile_id", "gpu_type", "cap_cpu", "cap_mem", "cap_gpu",
    "machine_count", "population_fraction", "selected_weight",
)
_ARRIVAL_HEADER = (
    "bin_index", "start_second_of_day", "end_second_of_day",
    "candidate_job_count", "relative_rate",
)
_OUTPUT_FILES = {
    "task_profiles": "task_profiles.csv",
    "device_profiles": "device_profiles.csv",
    "arrival_profile": "arrival_profile_5min.csv",
    "population_normalization": "population_normalization.json",
}
_RAW_TASK_FIELDS = {
    "task_duration_s": lambda row: float(row["task_duration_s"]),
    "cpu_request_cores": lambda row: float(row["plan_cpu_percent"]) / 100.0,
    "gpu_request_count": lambda row: float(row["plan_gpu_percent"]) / 100.0,
    "memory_request_gb": lambda row: float(row["plan_mem_gb"]),
    "instance_count": lambda row: float(row["inst_num"]),
}
_CONTROLLED_JOB_AFFINITY = (
    ("balanced", 1.0, 1.0, 1.0 / 3.0),
    ("cpu-preferred", 0.6, 1.4, 1.0 / 3.0),
    ("gpu-preferred", 1.4, 0.6, 1.0 / 3.0),
)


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


def _ascii(name: str, value: Any, maximum: int = 128) -> str:
    result = str(value)
    try:
        encoded = result.encode("ascii")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{name} must be ASCII") from exc
    if not encoded or len(encoded) > maximum:
        raise ValueError(f"{name} must contain 1..{maximum} ASCII bytes")
    return result


def _positive(name: str, value: Any) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _normalize_weights(values: Sequence[float]) -> tuple[float, ...]:
    rows = tuple(_positive("weight", value) for value in values)
    if not rows:
        raise ValueError("weights must not be empty")
    total = math.fsum(rows)
    head = tuple(value / total for value in rows[:-1])
    tail = 1.0 - math.fsum(head)
    if tail <= 0.0:
        raise ValueError("weights cannot be normalized safely")
    return head + (tail,)


def _weighted_mean(values: Sequence[float], weights: Sequence[float]) -> float:
    if len(values) != len(weights) or not values:
        raise ValueError("weighted mean requires aligned non-empty inputs")
    return math.fsum(value * weight for value, weight in zip(values, weights))


def _read_csv(
        path: Path, expected_header: Sequence[str], *,
        alternative_headers: Sequence[Sequence[str]] = (),
        ) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        actual_header = tuple(reader.fieldnames or ())
        accepted = (tuple(expected_header),) + tuple(
            tuple(value) for value in alternative_headers)
        if actual_header not in accepted:
            raise ValueError(f"unexpected CSV schema: {path.name}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"CSV is empty: {path.name}")
    return rows


@dataclass(frozen=True)
class V2020PopulationField:
    name: str
    raw_min: float
    raw_max: float
    lower_log1p: float
    upper_log1p: float
    clipped_log1p_mean: float
    exp_centered_arithmetic_mean: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _ascii("normalization field", self.name))
        raw_min = _positive("raw_min", self.raw_min)
        raw_max = _positive("raw_max", self.raw_max)
        lower = float(self.lower_log1p)
        upper = float(self.upper_log1p)
        center = float(self.clipped_log1p_mean)
        correction = _positive(
            "exp_centered_arithmetic_mean", self.exp_centered_arithmetic_mean)
        if raw_max < raw_min or any(
                not math.isfinite(value) for value in (lower, upper, center)):
            raise ValueError("population normalization bounds are invalid")
        if not lower <= center <= upper:
            raise ValueError("population normalization center is outside its bounds")
        object.__setattr__(self, "raw_min", raw_min)
        object.__setattr__(self, "raw_max", raw_max)
        object.__setattr__(self, "lower_log1p", lower)
        object.__setattr__(self, "upper_log1p", upper)
        object.__setattr__(self, "clipped_log1p_mean", center)
        object.__setattr__(self, "exp_centered_arithmetic_mean", correction)

    def transform(self, value: float, *, alpha: float) -> float:
        logged = math.log1p(_positive(self.name, value))
        clipped = min(max(logged, self.lower_log1p), self.upper_log1p)
        return math.exp(alpha * (clipped - self.clipped_log1p_mean)) / (
            self.exp_centered_arithmetic_mean)

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_min": self.raw_min,
            "raw_max": self.raw_max,
            "lower_log1p": self.lower_log1p,
            "upper_log1p": self.upper_log1p,
            "clipped_log1p_mean": self.clipped_log1p_mean,
            "exp_centered_arithmetic_mean": self.exp_centered_arithmetic_mean,
        }


@dataclass(frozen=True)
class V2020PopulationNormalization:
    population_rows: int
    lower_quantile: float
    upper_quantile: float
    alpha: float
    fields: tuple[V2020PopulationField, ...]

    def __post_init__(self) -> None:
        rows = int(self.population_rows)
        lower = float(self.lower_quantile)
        upper = float(self.upper_quantile)
        alpha = _positive("log_temperature_alpha", self.alpha)
        fields = tuple(self.fields)
        if rows <= 0 or not 0.0 <= lower < upper <= 1.0:
            raise ValueError("population normalization header is invalid")
        if tuple(field.name for field in fields) != tuple(_RAW_TASK_FIELDS):
            raise ValueError("population normalization fields are not canonical")
        object.__setattr__(self, "population_rows", rows)
        object.__setattr__(self, "lower_quantile", lower)
        object.__setattr__(self, "upper_quantile", upper)
        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "fields", fields)

    @classmethod
    def from_payload(cls, value: Mapping[str, Any]) -> "V2020PopulationNormalization":
        if value.get("format") != V2020_POPULATION_NORMALIZATION_FORMAT:
            raise ValueError("unsupported v2020 population normalization format")
        fields = value.get("fields")
        if not isinstance(fields, Mapping):
            raise ValueError("population normalization fields must be an object")
        return cls(
            population_rows=int(value["population_rows"]),
            lower_quantile=float(value["lower_quantile"]),
            upper_quantile=float(value["upper_quantile"]),
            alpha=float(value["log_temperature_alpha"]),
            fields=tuple(V2020PopulationField(name=name, **fields[name])
                         for name in _RAW_TASK_FIELDS),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": V2020_POPULATION_NORMALIZATION_FORMAT,
            "population_rows": self.population_rows,
            "lower_quantile": self.lower_quantile,
            "upper_quantile": self.upper_quantile,
            "log_temperature_alpha": self.alpha,
            "fields": {field.name: field.to_dict() for field in self.fields},
        }


@dataclass(frozen=True)
class V2020FormalTaskProfile:
    source_profile_id: str
    profile_split: str
    workload: str
    gpu_type: str
    weight: float
    workload_multiplier: float
    cpu_request_multiplier: float
    gpu_request_multiplier: float
    memory_multiplier: float
    instance_multiplier: float

    def __post_init__(self) -> None:
        for name in ("source_profile_id", "workload", "gpu_type"):
            object.__setattr__(self, name, _ascii(name, getattr(self, name)))
        split = str(self.profile_split)
        if split not in V2020_PROFILE_SPLITS:
            raise ValueError(f"unsupported v2020 profile split: {split}")
        object.__setattr__(self, "profile_split", split)
        for name in (
                "weight", "workload_multiplier", "cpu_request_multiplier",
                "gpu_request_multiplier", "memory_multiplier",
                "instance_multiplier"):
            object.__setattr__(self, name, _positive(name, getattr(self, name)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_profile_id": self.source_profile_id,
            "profile_split": self.profile_split,
            "workload": self.workload,
            "gpu_type": self.gpu_type,
            "weight": self.weight,
            "workload_multiplier": self.workload_multiplier,
            "cpu_request_multiplier": self.cpu_request_multiplier,
            "gpu_request_multiplier": self.gpu_request_multiplier,
            "memory_multiplier": self.memory_multiplier,
            "instance_multiplier": self.instance_multiplier,
        }


@dataclass(frozen=True)
class V2020FormalJobProfile:
    profile_id: str
    source_profile_id: str
    profile_split: str
    workload: str
    observed_gpu_type: str
    affinity_class: str
    selection_weight: float
    common_work_multiplier: float
    cpu_request_multiplier: float
    gpu_request_multiplier: float
    instance_multiplier: float
    controlled_cpu_affinity: float
    controlled_gpu_affinity: float
    cpu_work_multiplier: float
    gpu_work_multiplier: float
    memory_multiplier: float

    def __post_init__(self) -> None:
        for name in (
                "profile_id", "source_profile_id", "workload",
                "observed_gpu_type", "affinity_class"):
            object.__setattr__(self, name, _ascii(name, getattr(self, name)))
        split = str(self.profile_split)
        if split not in V2020_PROFILE_SPLITS:
            raise ValueError(f"unsupported v2020 profile split: {split}")
        object.__setattr__(self, "profile_split", split)
        for name in (
                "selection_weight", "common_work_multiplier",
                "cpu_request_multiplier", "gpu_request_multiplier",
                "instance_multiplier",
                "controlled_cpu_affinity", "controlled_gpu_affinity",
                "cpu_work_multiplier", "gpu_work_multiplier",
                "memory_multiplier"):
            object.__setattr__(self, name, _positive(name, getattr(self, name)))
        if not math.isclose(
                self.cpu_work_multiplier,
                self.common_work_multiplier * self.controlled_cpu_affinity,
                rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("formal CPU work decomposition is inconsistent")
        if not math.isclose(
                self.gpu_work_multiplier,
                self.common_work_multiplier * self.controlled_gpu_affinity,
                rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("formal GPU work decomposition is inconsistent")

    def work_multiplier(self, resource_id: int) -> float:
        resource = int(resource_id)
        if resource == 0:
            return self.cpu_work_multiplier
        if resource == 1:
            return self.gpu_work_multiplier
        raise ValueError("formal v2020 Job profiles define only CPU and GPU work")

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "source_profile_id": self.source_profile_id,
            "profile_split": self.profile_split,
            "workload": self.workload,
            "observed_gpu_type": self.observed_gpu_type,
            "affinity_class": self.affinity_class,
            "selection_weight": self.selection_weight,
            "common_work_multiplier": self.common_work_multiplier,
            "cpu_request_multiplier": self.cpu_request_multiplier,
            "gpu_request_multiplier": self.gpu_request_multiplier,
            "instance_multiplier": self.instance_multiplier,
            "controlled_cpu_affinity": self.controlled_cpu_affinity,
            "controlled_gpu_affinity": self.controlled_gpu_affinity,
            "cpu_work_multiplier": self.cpu_work_multiplier,
            "gpu_work_multiplier": self.gpu_work_multiplier,
            "memory_multiplier": self.memory_multiplier,
        }


@dataclass(frozen=True)
class V2020FormalCalibrationArtifact:
    profile_split: str
    weighting: str
    source_manifest_sha256: str
    source_output_sha256: tuple[tuple[str, str], ...]
    population_normalization: V2020PopulationNormalization
    support_mean_corrections: tuple[tuple[str, float], ...]
    task_profiles: tuple[V2020FormalTaskProfile, ...]
    job_profiles: tuple[V2020FormalJobProfile, ...]
    device_classes: tuple[V2020DeviceClass, ...]
    arrival_bins: tuple[V2020ArrivalBin, ...]

    def __post_init__(self) -> None:
        split = str(self.profile_split)
        weighting = str(self.weighting)
        if split not in V2020_PROFILE_SPLITS:
            raise ValueError(f"unsupported v2020 profile split: {split}")
        if weighting not in V2020_FORMAL_WEIGHTINGS:
            raise ValueError(f"unsupported formal task weighting: {weighting}")
        manifest_sha = str(self.source_manifest_sha256)
        if len(manifest_sha) != 64:
            raise ValueError("formal source manifest SHA256 is invalid")
        int(manifest_sha, 16)
        hashes = tuple((str(name), str(digest))
                       for name, digest in self.source_output_sha256)
        if set(dict(hashes)) != set(_OUTPUT_FILES.values()):
            raise ValueError("formal source output hash set is incomplete")
        for _, digest in hashes:
            if len(digest) != 64:
                raise ValueError("formal source output SHA256 is invalid")
            int(digest, 16)
        corrections = tuple(
            (_ascii("support correction field", name), _positive(name, value))
            for name, value in self.support_mean_corrections)
        if tuple(name for name, _ in corrections) != tuple(_RAW_TASK_FIELDS):
            raise ValueError("formal support corrections are not canonical")
        tasks = tuple(self.task_profiles)
        jobs = tuple(self.job_profiles)
        # The 128/32/32 panel is a CI fixture, not a scientific population
        # limit.  Full-pool artifacts may contain any positive number of rows
        # in each source-group-disjoint split.
        if not tasks or not jobs or len(jobs) != len(tasks) * 3:
            raise ValueError(
                "formal v2020 split must contain tasks and exactly three "
                "controlled Job profiles per task")
        if any(row.profile_split != split for row in (*tasks, *jobs)):
            raise ValueError("formal v2020 artifact mixes profile splits")
        if len({row.source_profile_id for row in tasks}) != len(tasks):
            raise ValueError("formal task source profile IDs must be unique")
        if len({row.profile_id for row in jobs}) != len(jobs):
            raise ValueError("formal Job profile IDs must be unique")
        task_weights = tuple(row.weight for row in tasks)
        job_weights = tuple(row.selection_weight for row in jobs)
        if not math.isclose(math.fsum(task_weights), 1.0, abs_tol=_MEAN_TOLERANCE):
            raise ValueError("formal task profile weights must sum to one")
        if not math.isclose(math.fsum(job_weights), 1.0, abs_tol=_MEAN_TOLERANCE):
            raise ValueError("formal Job profile weights must sum to one")
        for field_name in (
                "workload_multiplier", "cpu_request_multiplier",
                "gpu_request_multiplier", "memory_multiplier",
                "instance_multiplier"):
            mean = _weighted_mean(
                tuple(getattr(row, field_name) for row in tasks), task_weights)
            if not math.isclose(mean, 1.0, abs_tol=_MEAN_TOLERANCE):
                raise ValueError(f"formal task {field_name} mean must equal one")
        for field_name in (
                "cpu_work_multiplier", "gpu_work_multiplier",
                "memory_multiplier"):
            mean = _weighted_mean(
                tuple(getattr(row, field_name) for row in jobs), job_weights)
            if not math.isclose(mean, 1.0, abs_tol=_MEAN_TOLERANCE):
                raise ValueError(f"formal Job {field_name} mean must equal one")
        devices = tuple(self.device_classes)
        arrivals = tuple(self.arrival_bins)
        if not devices or len(arrivals) != 288:
            raise ValueError(
                "formal device panel must be non-empty and arrival panel "
                "must contain 288 five-minute bins")
        device_weights = tuple(row.weight for row in devices)
        if not math.isclose(
                math.fsum(device_weights), 1.0, abs_tol=_MEAN_TOLERANCE):
            raise ValueError("formal device class weights must sum to one")
        for field_name in (
                "cpu_capacity_multiplier", "memory_capacity_multiplier",
                "gpu_capacity_multiplier"):
            mean = _weighted_mean(
                tuple(getattr(row, field_name) for row in devices),
                device_weights)
            if not math.isclose(mean, 1.0, abs_tol=_MEAN_TOLERANCE):
                raise ValueError(f"formal device {field_name} mean must equal one")
        for index, row in enumerate(arrivals):
            if (row.bin_index != index
                    or row.start_second_of_day != index * 300
                    or row.end_second_of_day != (index + 1) * 300):
                raise ValueError("formal arrival bins must cover one contiguous day")
        if not math.isclose(
                math.fsum(row.relative_rate for row in arrivals) / len(arrivals),
                1.0, abs_tol=_MEAN_TOLERANCE):
            raise ValueError("formal arrival relative-rate mean must equal one")
        object.__setattr__(self, "profile_split", split)
        object.__setattr__(self, "weighting", weighting)
        object.__setattr__(self, "source_manifest_sha256", manifest_sha)
        object.__setattr__(self, "source_output_sha256", hashes)
        object.__setattr__(self, "support_mean_corrections", corrections)
        object.__setattr__(self, "task_profiles", tasks)
        object.__setattr__(self, "job_profiles", jobs)
        object.__setattr__(self, "device_classes", devices)
        object.__setattr__(self, "arrival_bins", arrivals)

    def profile_index(self) -> "V2020ProfileIndex":
        """Return the cached cumulative index for this Job profile pool."""

        return _cached_profile_index(
            tuple(row.profile_id for row in self.job_profiles),
            tuple(row.selection_weight for row in self.job_profiles),
        )

    def semantic_payload(self) -> dict[str, Any]:
        return {
            "format": E4_V2020_FORMAL_FORMAT,
            "profile_source": "alibaba-v2020-calibrated",
            "profile_split": self.profile_split,
            "weighting": self.weighting,
            "profile_count_policy": V2020_PROFILE_COUNT_POLICY,
            "observed_counts": {
                "task_profiles": len(self.task_profiles),
                "job_profiles": len(self.job_profiles),
                "device_classes": len(self.device_classes),
                "arrival_bins": len(self.arrival_bins),
            },
            "source": {
                "dataset": "Alibaba Cluster Trace GPU v2020",
                "manifest_sha256": self.source_manifest_sha256,
                "output_sha256": dict(self.source_output_sha256),
                "row_level_join_to_v2018": False,
            },
            "normalization": {
                "population": self.population_normalization.to_dict(),
                "support_mean_corrections": dict(self.support_mean_corrections),
                "raw_task_seconds_used_as_e4_slots": False,
                "output_unit": "dimensionless-mean-one-multiplier",
            },
            "task_profiles": [row.to_dict() for row in self.task_profiles],
            "job_profiles": [row.to_dict() for row in self.job_profiles],
            "device_classes": [row.to_dict() for row in self.device_classes],
            "arrival_bins": [row.to_dict() for row in self.arrival_bins],
            "provenance": {
                "dag_topology": "Alibaba-v2018-derived-and-fixed",
                "job_marginals": "Alibaba-GPU-v2020-population-calibrated",
                "cpu_gpu_affinity": "controlled-not-trace-derived",
                "counterfactual_device_speed": "not-available-in-v2020",
                "runtime_causal_job_fields": [
                    "common_work_multiplier", "memory_multiplier",
                    "controlled_cpu_affinity", "controlled_gpu_affinity",
                ],
                "observation_only_job_fields": [
                    "workload", "observed_gpu_type",
                    "cpu_request_multiplier", "gpu_request_multiplier",
                    "instance_multiplier",
                ],
            },
        }

    @property
    def semantic_sha256(self) -> str:
        return hashlib.sha256(_canonical_bytes(self.semantic_payload())).hexdigest()

    def payload(self) -> dict[str, Any]:
        return {**self.semantic_payload(), "semantic_sha256": self.semantic_sha256}

    def save(self, path: str | os.PathLike[str]) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
                mode="w", encoding="ascii", dir=target.parent,
                prefix=f".{target.name}.", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            try:
                json.dump(
                    self.payload(), handle, sort_keys=True, indent=2,
                    ensure_ascii=True, allow_nan=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
        os.replace(temporary, target)

    @classmethod
    def from_payload(
            cls, value: Mapping[str, Any],
    ) -> "V2020FormalCalibrationArtifact":
        if value.get("format") != E4_V2020_FORMAL_FORMAT:
            raise ValueError("unsupported formal v2020 calibration format")
        if value.get("profile_source") != "alibaba-v2020-calibrated":
            raise ValueError("formal calibration payload has the wrong source")
        source = value.get("source")
        normalization = value.get("normalization")
        observed = value.get("observed_counts")
        if not all(isinstance(row, Mapping) for row in (
                source, normalization, observed)):
            raise ValueError("formal calibration metadata is incomplete")
        try:
            result = cls(
                profile_split=str(value["profile_split"]),
                weighting=str(value["weighting"]),
                source_manifest_sha256=str(source["manifest_sha256"]),
                source_output_sha256=tuple(sorted(
                    (str(name), str(digest))
                    for name, digest in source["output_sha256"].items())),
                population_normalization=(
                    V2020PopulationNormalization.from_payload(
                        normalization["population"])),
                support_mean_corrections=tuple(
                    (name, float(
                        normalization["support_mean_corrections"][name]))
                    for name in _RAW_TASK_FIELDS),
                task_profiles=tuple(
                    V2020FormalTaskProfile(**row)
                    for row in value["task_profiles"]),
                job_profiles=tuple(
                    V2020FormalJobProfile(**row)
                    for row in value["job_profiles"]),
                device_classes=tuple(
                    V2020DeviceClass(**row)
                    for row in value["device_classes"]),
                arrival_bins=tuple(
                    V2020ArrivalBin(**row)
                    for row in value["arrival_bins"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("invalid formal v2020 calibration payload") from exc
        if dict(value) != result.payload():
            raise ValueError(
                "formal v2020 calibration payload or semantic SHA256 changed")
        return result

    @classmethod
    def load(
            cls, path: str | os.PathLike[str],
    ) -> "V2020FormalCalibrationArtifact":
        with Path(path).open("r", encoding="ascii") as handle:
            value = json.load(handle)
        if not isinstance(value, Mapping):
            raise ValueError("formal v2020 artifact must contain an object")
        return cls.from_payload(value)


def _verify_source(root: Path) -> tuple[dict[str, Any], tuple[tuple[str, str], ...]]:
    manifest_path = root / "manifest.json"
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("format") not in (
            V2020_FORMAL_SOURCE_FORMAT, V2020_FULL_POOL_SOURCE_FORMAT):
        raise ValueError("unsupported formal v2020 source manifest")
    scope = manifest.get("scientific_scope", {})
    if scope.get("row_level_join_to_v2018") is not False:
        raise ValueError("formal v2020 source must forbid row-level v2018 joins")
    observed: list[tuple[str, str]] = []
    outputs = manifest.get("outputs", {})
    for key, filename in _OUTPUT_FILES.items():
        actual = _sha256_file(root / filename)
        if outputs.get(key, {}).get("sha256") != actual:
            raise ValueError(f"formal v2020 output hash mismatch: {filename}")
        observed.append((filename, actual))
    return manifest, tuple(sorted(observed))


def _load_population_normalization(root: Path) -> V2020PopulationNormalization:
    with (root / "population_normalization.json").open(
            "r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, Mapping):
        raise ValueError("formal population normalization must be an object")
    return V2020PopulationNormalization.from_payload(value)


def build_v2020_formal_calibration(
        data_dir: str | os.PathLike[str] = DEFAULT_V2020_FORMAL_DATA_DIR, *,
        profile_split: str = "train", weighting: str = "trace",
) -> V2020FormalCalibrationArtifact:
    """Build one source-group-disjoint formal split from frozen trace data."""

    split = str(profile_split)
    weighting = str(weighting)
    if split not in V2020_PROFILE_SPLITS:
        raise ValueError(f"unsupported v2020 profile split: {split}")
    if weighting not in V2020_FORMAL_WEIGHTINGS:
        raise ValueError(f"unsupported formal task weighting: {weighting}")
    root = Path(data_dir).expanduser().resolve()
    _, output_hashes = _verify_source(root)
    normalization = _load_population_normalization(root)
    weight_name = {
        "trace": "trace_weight",
        "balanced": "balanced_weight",
        "group-balanced": "group_balanced_weight",
    }[weighting]
    task_header = _read_csv(
        root / "task_profiles.csv", _TASK_HEADER,
        alternative_headers=(_FULL_POOL_TASK_HEADER,))
    # The source verification above intentionally hashes the file as-is; the
    # schema check here accepts both the compact CI and uncapped full-pool form.
    all_task_rows = task_header
    task_rows = [row for row in all_task_rows if row["profile_split"] == split]
    if not task_rows:
        raise ValueError("formal task profile split is empty")
    if any(weight_name not in row or not row[weight_name] for row in task_rows):
        raise ValueError(f"formal task profile rows lack {weight_name}")
    weights = _normalize_weights(
        tuple(float(row[weight_name]) for row in task_rows))

    fields_by_name = {field.name: field for field in normalization.fields}
    population_scaled: dict[str, tuple[float, ...]] = {}
    support_corrections: list[tuple[str, float]] = []
    for name, accessor in _RAW_TASK_FIELDS.items():
        values = tuple(fields_by_name[name].transform(
            accessor(row), alpha=normalization.alpha) for row in task_rows)
        correction = _weighted_mean(values, weights)
        support_corrections.append((name, correction))
        population_scaled[name] = tuple(value / correction for value in values)

    tasks = tuple(V2020FormalTaskProfile(
        source_profile_id=row["profile_id"],
        profile_split=split,
        workload=row["workload"],
        gpu_type=row["gpu_type"],
        weight=weights[index],
        workload_multiplier=population_scaled["task_duration_s"][index],
        cpu_request_multiplier=population_scaled["cpu_request_cores"][index],
        gpu_request_multiplier=population_scaled["gpu_request_count"][index],
        memory_multiplier=population_scaled["memory_request_gb"][index],
        instance_multiplier=population_scaled["instance_count"][index],
    ) for index, row in enumerate(task_rows))

    affinity_weights = _normalize_weights(
        tuple(row[3] for row in _CONTROLLED_JOB_AFFINITY))
    jobs: list[V2020FormalJobProfile] = []
    for task in tasks:
        for (name, cpu, gpu, _), affinity_weight in zip(
                _CONTROLLED_JOB_AFFINITY, affinity_weights):
            jobs.append(V2020FormalJobProfile(
                profile_id=f"{task.source_profile_id}:{name}",
                source_profile_id=task.source_profile_id,
                profile_split=split,
                workload=task.workload,
                observed_gpu_type=task.gpu_type,
                affinity_class=name,
                selection_weight=task.weight * affinity_weight,
                common_work_multiplier=task.workload_multiplier,
                cpu_request_multiplier=task.cpu_request_multiplier,
                gpu_request_multiplier=task.gpu_request_multiplier,
                instance_multiplier=task.instance_multiplier,
                controlled_cpu_affinity=cpu,
                controlled_gpu_affinity=gpu,
                cpu_work_multiplier=task.workload_multiplier * cpu,
                gpu_work_multiplier=task.workload_multiplier * gpu,
                memory_multiplier=task.memory_multiplier,
            ))

    device_rows = _read_csv(root / "device_profiles.csv", _DEVICE_HEADER)
    device_weights = _normalize_weights(
        tuple(float(row["population_fraction"]) for row in device_rows))
    capacity_fields: dict[str, tuple[float, ...]] = {}
    for name in ("cap_cpu", "cap_mem", "cap_gpu"):
        values = tuple(float(row[name]) for row in device_rows)
        center = _weighted_mean(values, device_weights)
        capacity_fields[name] = tuple(value / center for value in values)
    devices = tuple(V2020DeviceClass(
        source_profile_id=row["profile_id"],
        gpu_type=row["gpu_type"],
        weight=device_weights[index],
        cap_cpu=float(row["cap_cpu"]),
        cap_mem=float(row["cap_mem"]),
        cap_gpu=float(row["cap_gpu"]),
        cpu_capacity_multiplier=capacity_fields["cap_cpu"][index],
        memory_capacity_multiplier=capacity_fields["cap_mem"][index],
        gpu_capacity_multiplier=capacity_fields["cap_gpu"][index],
    ) for index, row in enumerate(device_rows))

    arrivals = tuple(V2020ArrivalBin(
        bin_index=int(row["bin_index"]),
        start_second_of_day=int(row["start_second_of_day"]),
        end_second_of_day=int(row["end_second_of_day"]),
        relative_rate=float(row["relative_rate"]),
    ) for row in _read_csv(root / "arrival_profile_5min.csv", _ARRIVAL_HEADER))
    return V2020FormalCalibrationArtifact(
        profile_split=split,
        weighting=weighting,
        source_manifest_sha256=_sha256_file(root / "manifest.json"),
        source_output_sha256=output_hashes,
        population_normalization=normalization,
        support_mean_corrections=tuple(support_corrections),
        task_profiles=tasks,
        job_profiles=tuple(jobs),
        device_classes=devices,
        arrival_bins=arrivals,
    )


def draw_v2020_formal_job_profile(
        artifact: V2020FormalCalibrationArtifact, job_id: str, *, seed: int,
) -> V2020FormalJobProfile:
    identifier = _ascii("job_id", job_id, 64)
    if len(identifier) != 64 or identifier.lower() != identifier:
        raise ValueError("job_id must contain 64 lowercase hexadecimal bytes")
    int(identifier, 16)
    seed = int(seed)
    if seed < 0:
        raise ValueError("seed must be non-negative")
    digest = hashlib.sha256(
        E4_V2020_FORMAL_FORMAT.encode("ascii") + b"\0"
        + artifact.profile_split.encode("ascii") + b"\0"
        + str(seed).encode("ascii") + b"\0" + identifier.encode("ascii")
    ).digest()
    sample = int.from_bytes(digest[:8], "big") / float(1 << 64)
    index = artifact.profile_index()
    return artifact.job_profiles[index.draw_index(sample)]


def v2020_formal_external_job_profile_contract(
        artifact: V2020FormalCalibrationArtifact, *, seed: int,
) -> "E4ExternalJobProfileContract":
    """Bind one source-group-disjoint formal split to an E4 arrival tape."""

    from .model import E4ExternalJobProfileContract

    return E4ExternalJobProfileContract(
        profile_source=PROFILE_SOURCE_V2020_FORMAL,
        artifact_format=E4_V2020_FORMAL_FORMAT,
        artifact_semantic_sha256=artifact.semantic_sha256,
        source_manifest_sha256=artifact.source_manifest_sha256,
        draw_seed=int(seed),
        weighting=artifact.weighting,
        profile_partition=artifact.profile_split,
        task_profile_count=len(artifact.task_profiles),
        resolved_profile_count=len(artifact.job_profiles),
    )


def apply_v2020_formal_job_profiles_to_tape(
        tape: "E4ArrivalTape", artifact: V2020FormalCalibrationArtifact, *,
        seed: int,
) -> "E4ArrivalTape":
    """Resolve full-pool Job profiles without changing arrival or DAG fields."""

    from .model import E4ArrivalTape, JobOffer

    if tape.has_job_profiles:
        raise ValueError("formal v2020 profiles require an unprofiled base tape")
    offers = tuple(JobOffer(
        **offer.to_dict(include_profile=False),
        job_class=profile.affinity_class,
        cpu_work_multiplier=profile.cpu_work_multiplier,
        gpu_work_multiplier=profile.gpu_work_multiplier,
        memory_multiplier=profile.memory_multiplier,
    ) for offer in tape.offers for profile in (
        draw_v2020_formal_job_profile(
            artifact, offer.job_id, seed=int(seed)),))
    return E4ArrivalTape(
        n_devices=tape.n_devices,
        horizon=tape.horizon,
        lambdas=tape.lambdas,
        seed=tape.seed,
        offers=offers,
        external_job_profile_contract=(
            v2020_formal_external_job_profile_contract(
                artifact, seed=int(seed))),
        arrival_rate_multipliers=tape.arrival_rate_multipliers,
    )


@dataclass(frozen=True)
class V2020ProfileIndex:
    """Cached cumulative-weight index for deterministic full-pool draws.

    The index is deliberately independent of profile values.  A profile draw
    hashes the opaque Job ID to a uniform value and uses binary search over the
    cumulative mass, so a million-row pool does not incur a linear scan per
    Job.  The final cumulative value is exactly one to make boundary handling
    deterministic across Python versions.
    """

    profile_ids: tuple[str, ...]
    cumulative_weights: tuple[float, ...]

    def __post_init__(self) -> None:
        ids = tuple(str(value) for value in self.profile_ids)
        cumulative = tuple(float(value) for value in self.cumulative_weights)
        if not ids or len(ids) != len(cumulative):
            raise ValueError("profile index requires aligned non-empty values")
        if len(set(ids)) != len(ids):
            raise ValueError("profile index profile IDs must be unique")
        previous = 0.0
        for value in cumulative:
            if not math.isfinite(value) or value <= previous:
                raise ValueError("profile index cumulative weights are invalid")
            previous = value
        if not math.isclose(cumulative[-1], 1.0, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("profile index cumulative mass must end at one")
        object.__setattr__(self, "profile_ids", ids)
        object.__setattr__(self, "cumulative_weights", cumulative[:-1] + (1.0,))

    @classmethod
    def from_profiles(
            cls, profiles: Sequence[V2020FormalJobProfile],
    ) -> "V2020ProfileIndex":
        rows = tuple(profiles)
        if not rows:
            raise ValueError("cannot index an empty profile pool")
        return cls.from_weighted(
            tuple(row.profile_id for row in rows),
            tuple(row.selection_weight for row in rows),
        )

    @classmethod
    def from_weighted(
            cls, profile_ids: Sequence[str], weights: Sequence[float],
    ) -> "V2020ProfileIndex":
        ids = tuple(str(value) for value in profile_ids)
        if not ids:
            raise ValueError("cannot index an empty profile pool")
        weights = _normalize_weights(tuple(weights))
        if len(ids) != len(weights):
            raise ValueError("profile IDs and weights are misaligned")
        cumulative: list[float] = []
        running = 0.0
        for weight in weights[:-1]:
            running += weight
            cumulative.append(running)
        cumulative.append(1.0)
        return cls(ids, tuple(cumulative))

    def draw_index(self, sample: float) -> int:
        value = float(sample)
        if not math.isfinite(value) or not 0.0 <= value < 1.0:
            raise ValueError("profile index sample must be in [0,1)")
        return min(
            len(self.profile_ids) - 1,
            bisect_right(self.cumulative_weights, value),
        )


@lru_cache(maxsize=16)
def _cached_profile_index(
        profile_ids: tuple[str, ...],
        selection_weights: tuple[float, ...],
        ) -> V2020ProfileIndex:
    """Share one immutable index across repeated tape/profile draws."""

    # IDs are part of the cache key so a same-shaped pool from another source
    # cannot accidentally reuse an index with a different ordering.
    if len(profile_ids) != len(selection_weights):
        raise ValueError("profile index cache key is misaligned")
    return V2020ProfileIndex.from_weighted(profile_ids, selection_weights)


@dataclass(frozen=True)
class V2020DAGJobDemand:
    dag_id: str
    source_dag_semantic_sha256: str
    topology_semantic_sha256: str
    profile_id: str
    source_profile_id: str
    profile_split: str
    workload: str
    observed_gpu_type: str
    affinity_class: str
    cpu_request_multiplier: float
    gpu_request_multiplier: float
    instance_multiplier: float
    operation_work: tuple[tuple[Optional[float], ...], ...]
    edges: tuple[tuple[int, int], ...]
    memory_demand: tuple[float, ...]

    def busy_slots(
            self, config: E4Config, *, device: int, operation: int,
            resource: int) -> int:
        work = self.operation_work[int(operation)][int(resource)]
        if work is None:
            raise ValueError("operation does not support the requested resource")
        return effective_operation_busy_slots(
            config, device=device, resource=resource, base_slots=work,
            memory_demand=self.memory_demand[int(operation)])

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": E4_V2020_DAG_FUSION_FORMAT,
            "dag_id": self.dag_id,
            "source_dag_semantic_sha256": self.source_dag_semantic_sha256,
            "topology_semantic_sha256": self.topology_semantic_sha256,
            "profile_id": self.profile_id,
            "source_profile_id": self.source_profile_id,
            "profile_split": self.profile_split,
            "workload": self.workload,
            "observed_gpu_type": self.observed_gpu_type,
            "affinity_class": self.affinity_class,
            "cpu_request_multiplier": self.cpu_request_multiplier,
            "gpu_request_multiplier": self.gpu_request_multiplier,
            "instance_multiplier": self.instance_multiplier,
            "operation_work": [list(row) for row in self.operation_work],
            "edges": [list(edge) for edge in self.edges],
            "memory_demand": list(self.memory_demand),
        }


def fuse_v2020_profile_with_dag(
        dag: DAGSpec, profile: V2020FormalJobProfile) -> V2020DAGJobDemand:
    """Attach Job scale to a fixed two-resource DAG without changing topology."""

    if dag.n_resources != 2:
        raise ValueError("formal v2020 fusion requires E4 resources (CPU, GPU)")
    operation_work = tuple(tuple(
        None if base is None else float(base) * profile.work_multiplier(resource)
        for resource, base in enumerate(row)
    ) for row in dag.operation_slots)
    memory = tuple(
        float(base) * profile.memory_multiplier for base in dag.memory_demand)
    source_payload = dag.to_dict()
    topology_payload = {
        "dag_id": dag.dag_id,
        "n_operations": dag.n_operations,
        "n_resources": dag.n_resources,
        "edges": [list(edge) for edge in dag.edges],
        "resource_support": [
            [value is not None for value in row] for row in dag.operation_slots],
    }
    result = V2020DAGJobDemand(
        dag_id=dag.dag_id,
        source_dag_semantic_sha256=hashlib.sha256(
            _canonical_bytes(source_payload)).hexdigest(),
        topology_semantic_sha256=hashlib.sha256(
            _canonical_bytes(topology_payload)).hexdigest(),
        profile_id=profile.profile_id,
        source_profile_id=profile.source_profile_id,
        profile_split=profile.profile_split,
        workload=profile.workload,
        observed_gpu_type=profile.observed_gpu_type,
        affinity_class=profile.affinity_class,
        cpu_request_multiplier=profile.cpu_request_multiplier,
        gpu_request_multiplier=profile.gpu_request_multiplier,
        instance_multiplier=profile.instance_multiplier,
        operation_work=operation_work,
        edges=dag.edges,
        memory_demand=memory,
    )
    if result.edges != dag.edges:
        raise RuntimeError("v2020 Job fusion changed DAG topology")
    return result


__all__ = [
    "DEFAULT_V2020_FORMAL_DATA_DIR",
    "E4_V2020_DAG_FUSION_FORMAT",
    "E4_V2020_FORMAL_FORMAT",
    "PROFILE_SOURCE_V2020_FORMAL",
    "V2020DAGJobDemand",
    "V2020FormalCalibrationArtifact",
    "V2020FormalJobProfile",
    "V2020FormalTaskProfile",
    "V2020ProfileIndex",
    "V2020PopulationField",
    "V2020PopulationNormalization",
    "V2020_PROFILE_COUNT_POLICY",
    "V2020_FULL_POOL_SOURCE_FORMAT",
    "V2020_FORMAL_WEIGHTINGS",
    "V2020_PROFILE_SPLITS",
    "V2020_PROFILE_SPLIT_COUNTS",
    "build_v2020_formal_calibration",
    "draw_v2020_formal_job_profile",
    "apply_v2020_formal_job_profiles_to_tape",
    "fuse_v2020_profile_with_dag",
    "v2020_formal_external_job_profile_contract",
]
