"""Frozen Alibaba GPU v2020 calibration adapter for E4.

The trace supplies observed task scale, resource requests, machine capacity,
GPU labels, and time-of-day arrival intensity.  It does not supply the
counterfactual runtime of one task on every E4 device/resource pair.  This
module therefore keeps trace-derived and controlled fields separate in every
serialized artifact.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable, Mapping, Sequence, TYPE_CHECKING

from .device_profile import E4DeviceProfile, apply_device_profile

if TYPE_CHECKING:
    from .model import E4ArrivalTape, E4Config, E4ExternalJobProfileContract


E4_V2020_CALIBRATION_FORMAT = "e4-alibaba-gpu-v2020-calibration-v1"
E4_V2020_DEVICE_CALIBRATION_FORMAT = "e4-alibaba-gpu-v2020-device-panel-v1"
PROFILE_SOURCE_SYNTHETIC = "synthetic"
PROFILE_SOURCE_V2020 = "alibaba-v2020-calibrated"
PROFILE_SOURCES = (PROFILE_SOURCE_SYNTHETIC, PROFILE_SOURCE_V2020)
TASK_WEIGHTINGS = ("trace", "balanced")
DEVICE_SAMPLINGS = ("trace", "coverage")
ASSOCIATION_MODES = ("correlated", "permuted")

FROZEN_MANIFEST_SHA256 = (
    "7e6aa7ae311c7dd01177c8747f1fd5d2884be83031e123c9e2edd97bdf28ab76")
FROZEN_OUTPUT_SHA256 = {
    "task_profiles.csv": (
        "3573c3269d4d471f558b60598a1ebd6aeb5c7ade62bf2618a55cb28dd5c82db0"),
    "device_profiles.csv": (
        "4baf9164b68e619638bebfbb515f3fd989f66c32ee66ad8ede2f3b32c100c2f8"),
    "arrival_profile_5min.csv": (
        "cae585784bcc1589b61ea828d79e887eea29ebdba8b49eb4218becdb6c5e8586"),
}
_OUTPUT_MANIFEST_KEYS = {
    "task_profiles.csv": "task_profiles",
    "device_profiles.csv": "device_profiles",
    "arrival_profile_5min.csv": "arrival_profile",
}

DEFAULT_V2020_DATA_DIR = (
    Path(__file__).resolve().parent / "data" / "alibaba_gpu_v2020_aux")

_LOWER_QUANTILE = 0.05
_UPPER_QUANTILE = 0.95
_MEAN_TOLERANCE = 1e-10
_SECONDS_PER_DAY = 86_400
_ARRIVAL_BIN_SECONDS = 300

# Keep the full-pool index aligned with the formal three-way Job panel.
_CONTROLLED_JOB_AFFINITY = (
    ("balanced", 1.0, 1.0, 1.0 / 3.0),
    ("cpu-preferred", 0.6, 1.4, 1.0 / 3.0),
    ("gpu-preferred", 1.4, 0.6, 1.0 / 3.0),
)

_TASK_HEADER = (
    "profile_id", "quality_tier", "source_job_name", "source_task_name",
    "source_inst_id", "source_group", "workload", "gpu_type",
    "gpu_type_spec", "inst_num", "plan_cpu_percent", "plan_mem_gb",
    "plan_gpu_percent", "task_duration_s", "job_elapsed_s",
    "scheduling_wait_s", "submit_time_s", "group_count", "gpu_type_count",
    "stratum_population", "trace_weight", "balanced_weight",
)
_DEVICE_HEADER = (
    "profile_id", "gpu_type", "cap_cpu", "cap_mem", "cap_gpu",
    "machine_count", "population_fraction", "selected_weight",
)
_ARRIVAL_HEADER = (
    "bin_index", "start_second_of_day", "end_second_of_day",
    "candidate_job_count", "relative_rate",
)

# These factors are experiment controls, not measurements from v2020.  Their
# symmetric panel has unit mean for both resources before task-scale mixing.
_CONTROLLED_JOB_AFFINITY = (
    ("balanced", 1.0, 1.0, 1.0 / 3.0),
    ("cpu-preferred", 0.6, 1.4, 1.0 / 3.0),
    ("gpu-preferred", 1.4, 0.6, 1.0 / 3.0),
)

# GPU type is used only as a label for this predeclared synthetic association.
# cap_gpu is deliberately absent: machine GPU count is parallel capacity, not
# a defensible single-operation speed measurement.
_CONTROLLED_DEVICE_RATE_FACTORS = {
    "MISC": (1.25, 0.65),
    "P100": (1.10, 0.90),
    "T4": (1.00, 1.00),
    "V100": (0.85, 1.25),
    "V100M32": (0.80, 1.35),
}


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False).encode("ascii")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _positive(name: str, value: Any) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _nonnegative(name: str, value: Any) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return result


def _ascii(name: str, value: Any, maximum: int = 128) -> str:
    result = str(value)
    try:
        encoded = result.encode("ascii")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{name} must be ASCII") from exc
    if not encoded or len(encoded) > maximum:
        raise ValueError(f"{name} must contain 1..{maximum} ASCII bytes")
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


def _weighted_quantile(
        values: Sequence[float], weights: Sequence[float], quantile: float) -> float:
    if len(values) != len(weights) or not values:
        raise ValueError("weighted quantile requires aligned non-empty inputs")
    q = float(quantile)
    if not 0.0 <= q <= 1.0:
        raise ValueError("quantile must be in [0,1]")
    rows = sorted(
        (_positive("quantile value", value), _positive("quantile weight", weight), index)
        for index, (value, weight) in enumerate(zip(values, weights)))
    threshold = q * math.fsum(row[1] for row in rows)
    cumulative = 0.0
    for value, weight, _ in rows:
        cumulative += weight
        if cumulative + 1e-15 >= threshold:
            return value
    return rows[-1][0]


def _log_winsor_mean_one(
        values: Sequence[float], weights: Sequence[float],
        ) -> tuple[tuple[float, ...], tuple[float, float]]:
    transformed = tuple(math.log1p(_positive("normalization input", value))
                        for value in values)
    lower = _weighted_quantile(transformed, weights, _LOWER_QUANTILE)
    upper = _weighted_quantile(transformed, weights, _UPPER_QUANTILE)
    if upper < lower:
        raise ValueError("normalization quantile bounds are reversed")
    clipped = tuple(min(max(value, lower), upper) for value in transformed)
    center = _weighted_mean(clipped, weights)
    if center <= 0.0:
        raise ValueError("normalization center must be positive")
    return tuple(value / center for value in clipped), (lower, upper)


def _linear_mean_one(
        values: Sequence[float], weights: Sequence[float]) -> tuple[float, ...]:
    rows = tuple(_positive("capacity", value) for value in values)
    center = _weighted_mean(rows, weights)
    return tuple(value / center for value in rows)


def _read_csv(path: Path, expected_header: Sequence[str]) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != tuple(expected_header):
            raise ValueError(f"unexpected CSV schema: {path.name}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"CSV is empty: {path.name}")
    return rows


def _hash_uniform(domain: str, seed: int, identifier: str) -> float:
    seed = int(seed)
    if seed < 0:
        raise ValueError("seed must be non-negative")
    encoded = _ascii("identifier", identifier, 256).encode("ascii")
    digest = hashlib.sha256(
        domain.encode("ascii") + b"\0" + str(seed).encode("ascii")
        + b"\0" + encoded).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


@dataclass(frozen=True)
class V2020TaskProfile:
    source_profile_id: str
    workload: str
    gpu_type: str
    weight: float
    workload_multiplier: float
    cpu_request_multiplier: float
    gpu_request_multiplier: float
    memory_multiplier: float
    instance_multiplier: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "source_profile_id", _ascii(
                "source_profile_id", self.source_profile_id))
        object.__setattr__(self, "workload", _ascii("workload", self.workload))
        object.__setattr__(self, "gpu_type", _ascii("gpu_type", self.gpu_type))
        for name in (
                "weight", "workload_multiplier", "cpu_request_multiplier",
                "gpu_request_multiplier", "memory_multiplier",
                "instance_multiplier"):
            object.__setattr__(self, name, _positive(name, getattr(self, name)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_profile_id": self.source_profile_id,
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
class V2020JobCalibrationProfile:
    profile_id: str
    source_profile_id: str
    affinity_class: str
    selection_weight: float
    common_work_multiplier: float
    controlled_cpu_affinity: float
    controlled_gpu_affinity: float
    cpu_work_multiplier: float
    gpu_work_multiplier: float
    memory_multiplier: float

    def __post_init__(self) -> None:
        for name in ("profile_id", "source_profile_id", "affinity_class"):
            object.__setattr__(self, name, _ascii(name, getattr(self, name)))
        for name in (
                "selection_weight", "common_work_multiplier",
                "controlled_cpu_affinity", "controlled_gpu_affinity",
                "cpu_work_multiplier", "gpu_work_multiplier",
                "memory_multiplier"):
            object.__setattr__(self, name, _positive(name, getattr(self, name)))
        if not math.isclose(
                self.cpu_work_multiplier,
                self.common_work_multiplier * self.controlled_cpu_affinity,
                rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("CPU work multiplier decomposition is inconsistent")
        if not math.isclose(
                self.gpu_work_multiplier,
                self.common_work_multiplier * self.controlled_gpu_affinity,
                rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("GPU work multiplier decomposition is inconsistent")

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "source_profile_id": self.source_profile_id,
            "affinity_class": self.affinity_class,
            "selection_weight": self.selection_weight,
            "common_work_multiplier": self.common_work_multiplier,
            "controlled_cpu_affinity": self.controlled_cpu_affinity,
            "controlled_gpu_affinity": self.controlled_gpu_affinity,
            "cpu_work_multiplier": self.cpu_work_multiplier,
            "gpu_work_multiplier": self.gpu_work_multiplier,
            "memory_multiplier": self.memory_multiplier,
        }


@dataclass(frozen=True)
class V2020DeviceClass:
    source_profile_id: str
    gpu_type: str
    weight: float
    cap_cpu: float
    cap_mem: float
    cap_gpu: float
    cpu_capacity_multiplier: float
    memory_capacity_multiplier: float
    gpu_capacity_multiplier: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "source_profile_id", _ascii(
                "source_profile_id", self.source_profile_id))
        object.__setattr__(self, "gpu_type", _ascii("gpu_type", self.gpu_type))
        for name in (
                "weight", "cap_cpu", "cap_mem", "cap_gpu",
                "cpu_capacity_multiplier", "memory_capacity_multiplier",
                "gpu_capacity_multiplier"):
            object.__setattr__(self, name, _positive(name, getattr(self, name)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_profile_id": self.source_profile_id,
            "gpu_type": self.gpu_type,
            "weight": self.weight,
            "cap_cpu": self.cap_cpu,
            "cap_mem": self.cap_mem,
            "cap_gpu": self.cap_gpu,
            "cpu_capacity_multiplier": self.cpu_capacity_multiplier,
            "memory_capacity_multiplier": self.memory_capacity_multiplier,
            "gpu_capacity_multiplier": self.gpu_capacity_multiplier,
        }


@dataclass(frozen=True)
class V2020ArrivalBin:
    bin_index: int
    start_second_of_day: int
    end_second_of_day: int
    relative_rate: float

    def __post_init__(self) -> None:
        index = int(self.bin_index)
        start = int(self.start_second_of_day)
        end = int(self.end_second_of_day)
        if index < 0 or start < 0 or end <= start:
            raise ValueError("arrival bin bounds must be positive and ordered")
        object.__setattr__(self, "bin_index", index)
        object.__setattr__(self, "start_second_of_day", start)
        object.__setattr__(self, "end_second_of_day", end)
        object.__setattr__(
            self, "relative_rate", _positive("relative_rate", self.relative_rate))

    def to_dict(self) -> dict[str, Any]:
        return {
            "bin_index": self.bin_index,
            "start_second_of_day": self.start_second_of_day,
            "end_second_of_day": self.end_second_of_day,
            "relative_rate": self.relative_rate,
        }


@dataclass(frozen=True)
class V2020CalibrationArtifact:
    weighting: str
    source_manifest_sha256: str
    source_output_sha256: tuple[tuple[str, str], ...]
    normalization_bounds_log1p: tuple[tuple[str, float, float], ...]
    task_profiles: tuple[V2020TaskProfile, ...]
    job_profiles: tuple[V2020JobCalibrationProfile, ...]
    device_classes: tuple[V2020DeviceClass, ...]
    arrival_bins: tuple[V2020ArrivalBin, ...]

    def __post_init__(self) -> None:
        weighting = str(self.weighting)
        if weighting not in TASK_WEIGHTINGS:
            raise ValueError(f"unsupported task weighting: {weighting}")
        object.__setattr__(self, "weighting", weighting)
        manifest_sha = str(self.source_manifest_sha256)
        if len(manifest_sha) != 64:
            raise ValueError("source manifest SHA256 must have 64 hexadecimal bytes")
        int(manifest_sha, 16)
        object.__setattr__(self, "source_manifest_sha256", manifest_sha)
        output_hashes = tuple((str(name), str(digest))
                              for name, digest in self.source_output_sha256)
        if dict(output_hashes) != FROZEN_OUTPUT_SHA256:
            raise ValueError("source output hashes do not match the frozen library")
        object.__setattr__(self, "source_output_sha256", output_hashes)
        # JSON artifacts sort mapping keys on write; keep build and reload
        # identities identical by canonicalizing this tuple.
        bounds = tuple(sorted(
            (_ascii("normalization field", name), float(lower), float(upper))
            for name, lower, upper in self.normalization_bounds_log1p))
        if len({row[0] for row in bounds}) != len(bounds) or any(
                not math.isfinite(lower) or not math.isfinite(upper) or lower > upper
                for _, lower, upper in bounds):
            raise ValueError("normalization bounds are invalid")
        object.__setattr__(self, "normalization_bounds_log1p", bounds)
        tasks = tuple(self.task_profiles)
        jobs = tuple(self.job_profiles)
        devices = tuple(self.device_classes)
        arrivals = tuple(self.arrival_bins)
        if len(tasks) != 48 or len(jobs) != 144:
            raise ValueError("frozen v2020 task panel must contain 48 x 3 profiles")
        if len(devices) != 6 or len(arrivals) != 288:
            raise ValueError("frozen v2020 device/arrival panel has the wrong size")
        if len({row.source_profile_id for row in tasks}) != len(tasks):
            raise ValueError("task source profile IDs must be unique")
        if len({row.profile_id for row in jobs}) != len(jobs):
            raise ValueError("resolved Job profile IDs must be unique")
        task_weights = tuple(row.weight for row in tasks)
        if not math.isclose(math.fsum(task_weights), 1.0, abs_tol=_MEAN_TOLERANCE):
            raise ValueError("task profile weights must sum to one")
        for field_name in (
                "workload_multiplier", "cpu_request_multiplier",
                "gpu_request_multiplier", "memory_multiplier",
                "instance_multiplier"):
            mean = _weighted_mean(
                tuple(getattr(row, field_name) for row in tasks), task_weights)
            if not math.isclose(mean, 1.0, abs_tol=_MEAN_TOLERANCE):
                raise ValueError(f"task {field_name} mean must equal one")
        job_weights = tuple(row.selection_weight for row in jobs)
        if not math.isclose(math.fsum(job_weights), 1.0, abs_tol=_MEAN_TOLERANCE):
            raise ValueError("Job calibration weights must sum to one")
        for field_name in (
                "cpu_work_multiplier", "gpu_work_multiplier",
                "memory_multiplier"):
            mean = _weighted_mean(
                tuple(getattr(row, field_name) for row in jobs), job_weights)
            if not math.isclose(mean, 1.0, abs_tol=_MEAN_TOLERANCE):
                raise ValueError(f"Job {field_name} mean must equal one")
        device_weights = tuple(row.weight for row in devices)
        if not math.isclose(math.fsum(device_weights), 1.0, abs_tol=_MEAN_TOLERANCE):
            raise ValueError("device class weights must sum to one")
        for field_name in (
                "cpu_capacity_multiplier", "memory_capacity_multiplier",
                "gpu_capacity_multiplier"):
            mean = _weighted_mean(
                tuple(getattr(row, field_name) for row in devices),
                device_weights)
            if not math.isclose(mean, 1.0, abs_tol=_MEAN_TOLERANCE):
                raise ValueError(f"device {field_name} mean must equal one")
        for index, row in enumerate(arrivals):
            if (row.bin_index != index
                    or row.start_second_of_day != index * _ARRIVAL_BIN_SECONDS
                    or row.end_second_of_day != (index + 1) * _ARRIVAL_BIN_SECONDS):
                raise ValueError("arrival bins must cover one contiguous day")
        if not math.isclose(
                math.fsum(row.relative_rate for row in arrivals) / len(arrivals),
                1.0, abs_tol=_MEAN_TOLERANCE):
            raise ValueError("arrival relative-rate mean must equal one")
        object.__setattr__(self, "task_profiles", tasks)
        object.__setattr__(self, "job_profiles", jobs)
        object.__setattr__(self, "device_classes", devices)
        object.__setattr__(self, "arrival_bins", arrivals)

    def semantic_payload(self) -> dict[str, Any]:
        return {
            "format": E4_V2020_CALIBRATION_FORMAT,
            "profile_source": PROFILE_SOURCE_V2020,
            "weighting": self.weighting,
            "source": {
                "dataset": "Alibaba Cluster Trace GPU v2020",
                "manifest_sha256": self.source_manifest_sha256,
                "output_sha256": dict(self.source_output_sha256),
                "row_level_join_to_v2018": False,
            },
            "normalization": {
                "task_transform": "log1p",
                "winsor_quantiles": [_LOWER_QUANTILE, _UPPER_QUANTILE],
                "quantile_algorithm": "weighted-nearest-rank-v1",
                "center": "weighted-mean-after-winsorization",
                "output_unit": "dimensionless-mean-one-multiplier",
                "field_bounds_log1p": {
                    name: [lower, upper]
                    for name, lower, upper in self.normalization_bounds_log1p
                },
                "device_capacity_transform": "weighted-arithmetic-mean-ratio",
                "raw_task_seconds_used_as_e4_slots": False,
            },
            "task_profiles": [row.to_dict() for row in self.task_profiles],
            "job_profiles": [row.to_dict() for row in self.job_profiles],
            "device_classes": [row.to_dict() for row in self.device_classes],
            "arrival_bins": [row.to_dict() for row in self.arrival_bins],
            "field_provenance": {
                "trace_derived": [
                    "workload_multiplier", "cpu_request_multiplier",
                    "gpu_request_multiplier", "memory_multiplier",
                    "instance_multiplier", "device_capacity", "gpu_type",
                    "arrival_relative_rate",
                ],
                "observed_but_placement_confounded": ["workload_multiplier"],
                "controlled_not_trace_derived": [
                    "cpu_gpu_affinity", "device_compute_rate",
                    "compute_energy", "wireless_link", "deadline",
                    "dag_edge_payload", "memory_bandwidth",
                ],
                "forbidden_inference": (
                    "v2020 does not provide a counterfactual task-by-device "
                    "runtime matrix; GPU count is not single-task speed"),
            },
            "controlled_job_affinity": [
                {
                    "class": name,
                    "cpu_factor": cpu,
                    "gpu_factor": gpu,
                    "weight": weight,
                }
                for name, cpu, gpu, weight in _CONTROLLED_JOB_AFFINITY
            ],
            "controlled_device_rate_factors": {
                name: {"cpu": values[0], "gpu": values[1]}
                for name, values in sorted(_CONTROLLED_DEVICE_RATE_FACTORS.items())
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
    def from_payload(cls, value: Mapping[str, Any]) -> "V2020CalibrationArtifact":
        if value.get("format") != E4_V2020_CALIBRATION_FORMAT:
            raise ValueError("unsupported E4 v2020 calibration format")
        if value.get("profile_source") != PROFILE_SOURCE_V2020:
            raise ValueError("calibration payload has the wrong profile source")
        source = value.get("source")
        normalization = value.get("normalization")
        if not isinstance(source, Mapping) or not isinstance(normalization, Mapping):
            raise ValueError("calibration source and normalization must be objects")
        bounds = normalization.get("field_bounds_log1p")
        if not isinstance(bounds, Mapping):
            raise ValueError("calibration normalization bounds must be an object")
        try:
            result = cls(
                weighting=str(value["weighting"]),
                source_manifest_sha256=str(source["manifest_sha256"]),
                source_output_sha256=tuple(sorted(
                    (str(name), str(digest))
                    for name, digest in source["output_sha256"].items())),
                normalization_bounds_log1p=tuple(sorted(
                    (str(name), float(pair[0]), float(pair[1]))
                    for name, pair in bounds.items())),
                task_profiles=tuple(V2020TaskProfile(**row)
                                    for row in value["task_profiles"]),
                job_profiles=tuple(V2020JobCalibrationProfile(**row)
                                   for row in value["job_profiles"]),
                device_classes=tuple(V2020DeviceClass(**row)
                                     for row in value["device_classes"]),
                arrival_bins=tuple(V2020ArrivalBin(**row)
                                   for row in value["arrival_bins"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("invalid E4 v2020 calibration payload") from exc
        if dict(value) != result.payload():
            raise ValueError("v2020 calibration payload or semantic SHA256 changed")
        return result

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "V2020CalibrationArtifact":
        with Path(path).open("r", encoding="ascii") as handle:
            value = json.load(handle)
        if not isinstance(value, Mapping):
            raise ValueError("v2020 calibration artifact must contain an object")
        return cls.from_payload(value)


@dataclass(frozen=True)
class E4V2020DeviceCalibration:
    calibration_artifact_sha256: str
    device_sampling: str
    association_mode: str
    source_profile_ids: tuple[str, ...]
    gpu_types: tuple[str, ...]
    profile: E4DeviceProfile

    def __post_init__(self) -> None:
        if self.device_sampling not in DEVICE_SAMPLINGS:
            raise ValueError("unsupported device sampling mode")
        if self.association_mode not in ASSOCIATION_MODES:
            raise ValueError("unsupported association mode")
        if len(self.calibration_artifact_sha256) != 64:
            raise ValueError("calibration artifact SHA256 is invalid")
        int(self.calibration_artifact_sha256, 16)
        if (len(self.source_profile_ids) != self.profile.n_devices
                or len(self.gpu_types) != self.profile.n_devices):
            raise ValueError("device source metadata does not match profile shape")

    def semantic_payload(self) -> dict[str, Any]:
        return {
            "format": E4_V2020_DEVICE_CALIBRATION_FORMAT,
            "calibration_artifact_sha256": self.calibration_artifact_sha256,
            "device_sampling": self.device_sampling,
            "association_mode": self.association_mode,
            "source_profile_ids": list(self.source_profile_ids),
            "gpu_types": list(self.gpu_types),
            "profile": self.profile.payload(),
            "provenance": {
                "memory_capacity": "trace-derived-capacity-ratio",
                "resource_available": "trace-derived-positive-CPU-and-GPU-capacity",
                "compute_rate": "controlled-not-trace-derived",
                "gpu_count_used_as_compute_rate": False,
                "energy": "preserved-from-E4-control",
                "memory_bandwidth": "preserved-from-E4-control",
            },
        }

    @property
    def semantic_sha256(self) -> str:
        return hashlib.sha256(_canonical_bytes(self.semantic_payload())).hexdigest()

    def apply(self, config: "E4Config") -> "E4Config":
        return apply_device_profile(config, self.profile)


def _verify_source(data_dir: Path) -> tuple[dict[str, Any], dict[str, str]]:
    root = data_dir.expanduser().resolve()
    manifest_path = root / "manifest.json"
    if _sha256_file(manifest_path) != FROZEN_MANIFEST_SHA256:
        raise ValueError("v2020 curated manifest does not match the frozen SHA256")
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("format") != "alibaba-gpu-v2020-aux-profile-v1":
        raise ValueError("unsupported v2020 curated manifest format")
    if manifest.get("scientific_scope", {}).get("row_level_join_to_v2018") is not False:
        raise ValueError("v2020 calibration must forbid row-level v2018 joins")
    observed: dict[str, str] = {}
    for name, expected in FROZEN_OUTPUT_SHA256.items():
        path = root / name
        actual = _sha256_file(path)
        declared = manifest.get("outputs", {}).get(
            _OUTPUT_MANIFEST_KEYS[name], {}).get("sha256")
        if actual != expected or declared != expected:
            raise ValueError(f"v2020 curated output hash mismatch: {name}")
        observed[name] = actual
    return manifest, observed


def build_v2020_calibration(
        data_dir: str | os.PathLike[str] = DEFAULT_V2020_DATA_DIR, *,
        weighting: str = "trace") -> V2020CalibrationArtifact:
    """Load, verify, normalize, and freeze the small v2020 E4 panel."""

    weighting = str(weighting)
    if weighting not in TASK_WEIGHTINGS:
        raise ValueError(f"unsupported task weighting: {weighting}")
    root = Path(data_dir).expanduser().resolve()
    _, output_hashes = _verify_source(root)
    task_rows = _read_csv(root / "task_profiles.csv", _TASK_HEADER)
    device_rows = _read_csv(root / "device_profiles.csv", _DEVICE_HEADER)
    arrival_rows = _read_csv(root / "arrival_profile_5min.csv", _ARRIVAL_HEADER)
    if len(task_rows) != 48 or len(device_rows) != 6 or len(arrival_rows) != 288:
        raise ValueError("v2020 curated row counts do not match the frozen contract")

    weight_name = f"{weighting}_weight"
    task_weights = _normalize_weights(
        tuple(float(row[weight_name]) for row in task_rows))
    task_fields = {
        "task_duration_s": tuple(float(row["task_duration_s"]) for row in task_rows),
        "cpu_request_cores": tuple(
            float(row["plan_cpu_percent"]) / 100.0 for row in task_rows),
        "gpu_request_count": tuple(
            float(row["plan_gpu_percent"]) / 100.0 for row in task_rows),
        "memory_request_gb": tuple(float(row["plan_mem_gb"]) for row in task_rows),
        "instance_count": tuple(float(row["inst_num"]) for row in task_rows),
    }
    normalized: dict[str, tuple[float, ...]] = {}
    bounds: list[tuple[str, float, float]] = []
    for name, values in task_fields.items():
        multipliers, (lower, upper) = _log_winsor_mean_one(values, task_weights)
        normalized[name] = multipliers
        bounds.append((name, lower, upper))

    tasks = tuple(V2020TaskProfile(
        source_profile_id=row["profile_id"],
        workload=row["workload"],
        gpu_type=row["gpu_type"],
        weight=task_weights[index],
        workload_multiplier=normalized["task_duration_s"][index],
        cpu_request_multiplier=normalized["cpu_request_cores"][index],
        gpu_request_multiplier=normalized["gpu_request_count"][index],
        memory_multiplier=normalized["memory_request_gb"][index],
        instance_multiplier=normalized["instance_count"][index],
    ) for index, row in enumerate(task_rows))

    affinity_weights = _normalize_weights(
        tuple(row[3] for row in _CONTROLLED_JOB_AFFINITY))
    jobs: list[V2020JobCalibrationProfile] = []
    for task in tasks:
        for (name, cpu_factor, gpu_factor, _), affinity_weight in zip(
                _CONTROLLED_JOB_AFFINITY, affinity_weights):
            jobs.append(V2020JobCalibrationProfile(
                profile_id=f"{task.source_profile_id}:{name}",
                source_profile_id=task.source_profile_id,
                affinity_class=name,
                selection_weight=task.weight * affinity_weight,
                common_work_multiplier=task.workload_multiplier,
                controlled_cpu_affinity=cpu_factor,
                controlled_gpu_affinity=gpu_factor,
                cpu_work_multiplier=task.workload_multiplier * cpu_factor,
                gpu_work_multiplier=task.workload_multiplier * gpu_factor,
                memory_multiplier=task.memory_multiplier,
            ))

    device_weights = _normalize_weights(
        tuple(float(row["population_fraction"]) for row in device_rows))
    cpu_multipliers = _linear_mean_one(
        tuple(float(row["cap_cpu"]) for row in device_rows), device_weights)
    memory_multipliers = _linear_mean_one(
        tuple(float(row["cap_mem"]) for row in device_rows), device_weights)
    gpu_multipliers = _linear_mean_one(
        tuple(float(row["cap_gpu"]) for row in device_rows), device_weights)
    devices = tuple(V2020DeviceClass(
        source_profile_id=row["profile_id"],
        gpu_type=row["gpu_type"],
        weight=device_weights[index],
        cap_cpu=float(row["cap_cpu"]),
        cap_mem=float(row["cap_mem"]),
        cap_gpu=float(row["cap_gpu"]),
        cpu_capacity_multiplier=cpu_multipliers[index],
        memory_capacity_multiplier=memory_multipliers[index],
        gpu_capacity_multiplier=gpu_multipliers[index],
    ) for index, row in enumerate(device_rows))

    arrivals = tuple(V2020ArrivalBin(
        bin_index=int(row["bin_index"]),
        start_second_of_day=int(row["start_second_of_day"]),
        end_second_of_day=int(row["end_second_of_day"]),
        relative_rate=float(row["relative_rate"]),
    ) for row in arrival_rows)
    return V2020CalibrationArtifact(
        weighting=weighting,
        source_manifest_sha256=FROZEN_MANIFEST_SHA256,
        source_output_sha256=tuple(sorted(output_hashes.items())),
        normalization_bounds_log1p=tuple(bounds),
        task_profiles=tasks,
        job_profiles=tuple(jobs),
        device_classes=devices,
        arrival_bins=arrivals,
    )


def resolve_profile_source(
        profile_source: str = PROFILE_SOURCE_SYNTHETIC, *,
        data_dir: str | os.PathLike[str] = DEFAULT_V2020_DATA_DIR,
        weighting: str = "trace") -> V2020CalibrationArtifact | None:
    """Resolve the explicit runtime source switch; synthetic stays default."""

    source = str(profile_source)
    if source == PROFILE_SOURCE_SYNTHETIC:
        return None
    if source == PROFILE_SOURCE_V2020:
        return build_v2020_calibration(data_dir, weighting=weighting)
    raise ValueError(f"unsupported E4 profile source: {source}")


def draw_v2020_job_profile(
        artifact: V2020CalibrationArtifact, job_id: str, *, seed: int,
        ) -> V2020JobCalibrationProfile:
    """Draw a resolved task x controlled-affinity profile by opaque Job ID."""

    identifier = str(job_id)
    if len(identifier) != 64 or identifier.lower() != identifier:
        raise ValueError("job_id must contain 64 lowercase hexadecimal bytes")
    int(identifier, 16)
    sample = _hash_uniform(E4_V2020_CALIBRATION_FORMAT, seed, identifier)
    cumulative = 0.0
    for row in artifact.job_profiles[:-1]:
        cumulative += row.selection_weight
        if sample < cumulative:
            return row
    return artifact.job_profiles[-1]


def draw_v2020_job_profiles(
        artifact: V2020CalibrationArtifact, job_ids: Sequence[str], *, seed: int,
        ) -> tuple[V2020JobCalibrationProfile, ...]:
    return tuple(draw_v2020_job_profile(artifact, job_id, seed=seed)
                 for job_id in job_ids)


def v2020_external_job_profile_contract(
        artifact: V2020CalibrationArtifact, *, seed: int,
        ) -> "E4ExternalJobProfileContract":
    """Bind one frozen calibration artifact to an external tape contract."""

    from .model import E4ExternalJobProfileContract

    return E4ExternalJobProfileContract(
        profile_source=PROFILE_SOURCE_V2020,
        artifact_format=E4_V2020_CALIBRATION_FORMAT,
        artifact_semantic_sha256=artifact.semantic_sha256,
        source_manifest_sha256=artifact.source_manifest_sha256,
        draw_seed=int(seed),
        weighting=artifact.weighting,
        profile_partition="development-frozen-v1",
        task_profile_count=len(artifact.task_profiles),
        resolved_profile_count=len(artifact.job_profiles),
    )


def apply_v2020_job_profiles_to_tape(
        tape: "E4ArrivalTape", artifact: V2020CalibrationArtifact, *, seed: int,
        ) -> "E4ArrivalTape":
    """Resolve v2020 Job values by ID while preserving the base arrival tape."""

    from .model import E4ArrivalTape, JobOffer

    if tape.has_job_profiles:
        raise ValueError("v2020 Job profiles require an unprofiled base tape")
    profiles = draw_v2020_job_profiles(
        artifact, tuple(offer.job_id for offer in tape.offers), seed=int(seed))
    offers = tuple(JobOffer(
        **offer.to_dict(include_profile=False),
        job_class=profile.affinity_class,
        cpu_work_multiplier=profile.cpu_work_multiplier,
        gpu_work_multiplier=profile.gpu_work_multiplier,
        memory_multiplier=profile.memory_multiplier,
    ) for offer, profile in zip(tape.offers, profiles))
    return E4ArrivalTape(
        n_devices=tape.n_devices,
        horizon=tape.horizon,
        lambdas=tape.lambdas,
        seed=tape.seed,
        offers=offers,
        external_job_profile_contract=v2020_external_job_profile_contract(
            artifact, seed=int(seed)),
        arrival_rate_multipliers=tape.arrival_rate_multipliers,
    )


def arrival_multiplier_for_slot(
        artifact: V2020CalibrationArtifact, slot: int, *, slot_seconds: float,
        phase_offset_seconds: float = 0.0) -> float:
    """Map an E4 slot to a 5-minute trace bin using an explicit unit bridge."""

    slot = int(slot)
    seconds = float(slot_seconds)
    offset = float(phase_offset_seconds)
    if slot < 0:
        raise ValueError("slot must be non-negative")
    if not math.isfinite(seconds) or seconds <= 0.0:
        raise ValueError("slot_seconds must be finite and positive")
    if not math.isfinite(offset):
        raise ValueError("phase_offset_seconds must be finite")
    second_of_day = (slot * seconds + offset) % _SECONDS_PER_DAY
    index = int(second_of_day // _ARRIVAL_BIN_SECONDS)
    return artifact.arrival_bins[index].relative_rate


def arrival_multipliers(
        artifact: V2020CalibrationArtifact, horizon: int, *,
        slot_seconds: float, phase_offset_seconds: float = 0.0,
        ) -> tuple[float, ...]:
    horizon = int(horizon)
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    return tuple(arrival_multiplier_for_slot(
        artifact, slot, slot_seconds=slot_seconds,
        phase_offset_seconds=phase_offset_seconds)
        for slot in range(horizon))


def _weighted_device_rows(
        rows: Sequence[V2020DeviceClass], count: int, seed: int,
        sampling: str) -> tuple[V2020DeviceClass, ...]:
    count = int(count)
    if count <= 0:
        raise ValueError("device count must be positive")
    if sampling not in DEVICE_SAMPLINGS:
        raise ValueError("unsupported device sampling mode")
    selected: list[V2020DeviceClass] = []
    if sampling == "coverage" and count >= len(rows):
        selected.extend(rows)
    remaining = count - len(selected)
    if remaining:
        offset = _hash_uniform(
            E4_V2020_DEVICE_CALIBRATION_FORMAT, seed, sampling) / remaining
        for index in range(remaining):
            sample = (index + 0.5) / remaining + offset
            sample %= 1.0
            cumulative = 0.0
            for row in rows[:-1]:
                cumulative += row.weight
                if sample < cumulative:
                    selected.append(row)
                    break
            else:
                selected.append(rows[-1])
    indexed = tuple(enumerate(selected))
    return tuple(row for _, row in sorted(
        indexed,
        key=lambda item: _hash_uniform(
            E4_V2020_DEVICE_CALIBRATION_FORMAT,
            seed, f"order:{item[0]}:{item[1].source_profile_id}"),
    ))


def build_v2020_device_calibration(
        config: "E4Config", artifact: V2020CalibrationArtifact, *, seed: int,
        device_sampling: str = "coverage",
        association_mode: str = "correlated") -> E4V2020DeviceCalibration:
    """Map trace capacity plus controlled speed association onto an E4 config."""

    if config.n_resources != 2:
        raise ValueError("v2020 E4 adapter requires resource 0=CPU and resource 1=GPU")
    if association_mode not in ASSOCIATION_MODES:
        raise ValueError("unsupported association mode")
    rows = _weighted_device_rows(
        artifact.device_classes, config.n_devices, int(seed), device_sampling)
    factors = [_CONTROLLED_DEVICE_RATE_FACTORS[row.gpu_type] for row in rows]
    if association_mode == "permuted" and len(factors) > 1:
        order = sorted(
            range(len(factors)),
            key=lambda index: _hash_uniform(
                E4_V2020_DEVICE_CALIBRATION_FORMAT, seed,
                f"permutation:{index}"),
        )
        if order == list(range(len(factors))):
            order = order[1:] + order[:1]
        factors = [factors[index] for index in order]

    base_rates = config.compute_rate or ()
    base_available = config.resource_available or ()
    target_rate_means = tuple(math.fsum(
        base_rates[device][resource] * float(base_available[device][resource])
        for device in range(config.n_devices)) / config.n_devices
        for resource in range(config.n_resources))
    if any(value <= 0.0 for value in target_rate_means):
        raise ValueError("base E4 config requires positive CPU and GPU capacity")
    rate_columns: list[tuple[float, ...]] = []
    for resource in range(config.n_resources):
        raw = tuple(row[resource] for row in factors)
        scale = target_rate_means[resource] / (math.fsum(raw) / len(raw))
        rate_columns.append(tuple(value * scale for value in raw))
    rates = tuple(tuple(rate_columns[resource][device]
                        for resource in range(config.n_resources))
                  for device in range(config.n_devices))

    base_memory_mean = math.fsum(config.memory_capacity or ()) / config.n_devices
    raw_memory = tuple(row.cap_mem for row in rows)
    memory_scale = base_memory_mean / (math.fsum(raw_memory) / len(raw_memory))
    memory_capacity = tuple(value * memory_scale for value in raw_memory)
    profile = E4DeviceProfile(
        seed=int(seed),
        resource_types=("CPU", "GPU"),
        compute_rate=rates,
        resource_available=tuple(
            (True, True) for _ in range(config.n_devices)),
        compute_energy_per_slot=config.compute_energy_per_slot,
        memory_capacity=memory_capacity,
        memory_bandwidth=config.memory_bandwidth,
        initial_energy=config.initial_energy,
        battery_capacity=config.battery_capacity,
        energy_arrival_per_slot=config.energy_arrival_per_slot or (),
    )
    return E4V2020DeviceCalibration(
        calibration_artifact_sha256=artifact.semantic_sha256,
        device_sampling=device_sampling,
        association_mode=association_mode,
        source_profile_ids=tuple(row.source_profile_id for row in rows),
        gpu_types=tuple(row.gpu_type for row in rows),
        profile=profile,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a frozen E4 calibration artifact from curated v2020 data")
    parser.add_argument("--output", required=True)
    parser.add_argument("--data-dir", default=str(DEFAULT_V2020_DATA_DIR))
    parser.add_argument("--weighting", choices=TASK_WEIGHTINGS, default="trace")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    artifact = build_v2020_calibration(
        args.data_dir, weighting=args.weighting)
    artifact.save(args.output)
    print(json.dumps({
        "format": E4_V2020_CALIBRATION_FORMAT,
        "output": str(Path(args.output).resolve()),
        "semantic_sha256": artifact.semantic_sha256,
        "weighting": artifact.weighting,
    }, sort_keys=True))
    return 0


__all__ = [
    "ASSOCIATION_MODES",
    "DEFAULT_V2020_DATA_DIR",
    "DEVICE_SAMPLINGS",
    "E4_V2020_CALIBRATION_FORMAT",
    "E4_V2020_DEVICE_CALIBRATION_FORMAT",
    "E4V2020DeviceCalibration",
    "FROZEN_MANIFEST_SHA256",
    "FROZEN_OUTPUT_SHA256",
    "PROFILE_SOURCES",
    "PROFILE_SOURCE_SYNTHETIC",
    "PROFILE_SOURCE_V2020",
    "TASK_WEIGHTINGS",
    "V2020ArrivalBin",
    "V2020CalibrationArtifact",
    "V2020DeviceClass",
    "V2020JobCalibrationProfile",
    "V2020TaskProfile",
    "arrival_multiplier_for_slot",
    "arrival_multipliers",
    "apply_v2020_job_profiles_to_tape",
    "build_v2020_calibration",
    "build_v2020_device_calibration",
    "draw_v2020_job_profile",
    "draw_v2020_job_profiles",
    "resolve_profile_source",
    "v2020_external_job_profile_contract",
]


if __name__ == "__main__":
    raise SystemExit(main())
