"""Standalone origin-aware whole-job E4 runtime.

This module does not reinterpret the legacy aggregate Petri-net action.  It
implements the E4 contract directly: independent per-origin complete jobs,
one immutable whole-DAG placement, exact job/operation actions, per-edge
dependencies, bidirectional input/result transfers, and exactly-once terminal
accounting.

Time is discrete.  A service acquired at boundary ``t`` for ``L`` busy slots
occupies ``[t, t + L)`` and completes at boundary ``t + L``.  Its full energy
cost ``L * energy_per_slot`` is charged when the resource is acquired.  That
energy is spent and is never refunded, including when a deadline cancels the
service; reusable compute/link reservations are always released exactly once.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import math
import os
import tempfile
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from .job_profiles import (
    E4_JOB_PROFILE_FORMAT,
    JobProfile,
    build_job_profile_panel,
    normalize_job_profile_weights,
)
from .network_profile import (
    normalize_link_latency_slots,
    transfer_occupied_slots,
)
from .reference_load import (
    CAPACITY_ABS_TOLERANCE,
    FixedWindowOccupancy,
    UtilizationReport,
    capacity_allows,
)


E4_TAPE_FORMAT = "e4-per-device-complete-job-tape-v1"
E4_PROFILE_TAPE_FORMAT = "e4-per-device-complete-job-tape-v2"
E4_EXTERNAL_PROFILE_TAPE_FORMAT = "e4-per-device-complete-job-tape-v3"
E4_EXTERNAL_JOB_PROFILE_FORMAT = "e4-external-job-profile-contract-v1"
# V4 fingerprints link latency; V3 continuation snapshots are intentionally
# rejected instead of silently restoring under different transfer semantics.
E4_SNAPSHOT_FORMAT = "e4-environment-snapshot-v4"
RELEASE_AUDIT_FORMAT = "e4-released-reservation-audit-v1"
_JOB_ID_LENGTH = 64


class E4Error(RuntimeError):
    """Base exception for E4 runtime contract failures."""


class StaleActionError(E4Error):
    """An exact policy handle no longer identifies an enabled action."""


class InvariantError(E4Error):
    """Internal state violates an exactly-once or resource invariant."""


class JobPhase(str, Enum):
    UNPLACED = "unplaced"
    INPUT_QUEUED = "input_queued"
    INPUT_ACTIVE = "input_active"
    INPUT_DELIVERED = "input_delivered"
    READY = "ready"
    RUNNING = "running"
    RESULT_QUEUED = "result_queued"
    RESULT_ACTIVE = "result_active"
    COMPLETED = "completed"
    VIOLATED = "violated"


class TransferKind(str, Enum):
    INPUT = "input"
    RESULT = "result"


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False).encode("ascii")


def _ascii_text(name: str, value: Any, maximum: int) -> str:
    result = str(value)
    try:
        encoded = result.encode("ascii")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{name} must be ASCII") from exc
    if not encoded or len(encoded) > maximum:
        raise ValueError(f"{name} must contain 1..{maximum} ASCII bytes")
    return result


def _job_id(value: Any) -> str:
    result = _ascii_text("job_id", value, _JOB_ID_LENGTH)
    if len(result) != _JOB_ID_LENGTH:
        raise ValueError("job_id must be a 64-character opaque hex value")
    try:
        int(result, 16)
    except ValueError as exc:
        raise ValueError("job_id must be hexadecimal") from exc
    if result.lower() != result:
        raise ValueError("job_id must use lowercase hexadecimal")
    return result


def _sha256_text(name: str, value: Any) -> str:
    result = _ascii_text(name, value, 64)
    if len(result) != 64:
        raise ValueError(f"{name} must contain 64 hexadecimal bytes")
    try:
        int(result, 16)
    except ValueError as exc:
        raise ValueError(f"{name} must be hexadecimal") from exc
    if result.lower() != result:
        raise ValueError(f"{name} must use lowercase hexadecimal")
    return result


def _float_vector(name: str, value: Sequence[float], length: int) -> tuple[float, ...]:
    result = tuple(float(item) for item in value)
    if len(result) != length:
        raise ValueError(f"{name} must have length {length}")
    if any(not math.isfinite(item) or item < 0.0 for item in result):
        raise ValueError(f"{name} must be finite and non-negative")
    return result


def _float_matrix(
        name: str, value: Sequence[Sequence[float]], rows: int,
        columns: int) -> tuple[tuple[float, ...], ...]:
    result = tuple(_float_vector(f"{name}[{row}]", data, columns)
                   for row, data in enumerate(value))
    if len(result) != rows:
        raise ValueError(f"{name} must have {rows} rows")
    return result


def _bool_matrix(
        name: str, value: Sequence[Sequence[bool]], rows: int,
        columns: int) -> tuple[tuple[bool, ...], ...]:
    result = tuple(tuple(item for item in row) for row in value)
    if len(result) != rows or any(len(row) != columns for row in result):
        raise ValueError(f"{name} must have shape [{rows},{columns}]")
    if any(type(item) is not bool for row in result for item in row):
        raise ValueError(f"{name} values must be bool")
    return result


def _positive_choice(name: str, value: int | Sequence[int]) -> tuple[int, ...]:
    if isinstance(value, (int, np.integer)):
        result = (int(value),)
    else:
        result = tuple(int(item) for item in value)
    if not result or any(item <= 0 for item in result):
        raise ValueError(f"{name} choices must be positive")
    return result


def _nonnegative_choice(name: str, value: int | Sequence[int]) -> tuple[int, ...]:
    if isinstance(value, (int, np.integer)):
        result = (int(value),)
    else:
        result = tuple(int(item) for item in value)
    if not result or any(item < 0 for item in result):
        raise ValueError(f"{name} choices must be non-negative")
    return result


@dataclass(frozen=True)
class E4ExternalJobProfileContract:
    """Immutable provenance for externally resolved Job profile values."""

    profile_source: str
    artifact_format: str
    artifact_semantic_sha256: str
    source_manifest_sha256: str
    draw_seed: int
    weighting: str
    profile_partition: str
    task_profile_count: int
    resolved_profile_count: int

    def __post_init__(self) -> None:
        for name, maximum in (
                ("profile_source", 64), ("artifact_format", 128),
                ("weighting", 32), ("profile_partition", 64)):
            object.__setattr__(
                self, name, _ascii_text(name, getattr(self, name), maximum))
        object.__setattr__(
            self, "artifact_semantic_sha256", _sha256_text(
                "artifact_semantic_sha256", self.artifact_semantic_sha256))
        object.__setattr__(
            self, "source_manifest_sha256", _sha256_text(
                "source_manifest_sha256", self.source_manifest_sha256))
        seed = int(self.draw_seed)
        tasks = int(self.task_profile_count)
        resolved = int(self.resolved_profile_count)
        if seed < 0 or tasks <= 0 or resolved < tasks:
            raise ValueError("external Job profile counts or seed are invalid")
        object.__setattr__(self, "draw_seed", seed)
        object.__setattr__(self, "task_profile_count", tasks)
        object.__setattr__(self, "resolved_profile_count", resolved)

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": E4_EXTERNAL_JOB_PROFILE_FORMAT,
            "profile_source": self.profile_source,
            "artifact_format": self.artifact_format,
            "artifact_semantic_sha256": self.artifact_semantic_sha256,
            "source_manifest_sha256": self.source_manifest_sha256,
            "draw_seed": self.draw_seed,
            "weighting": self.weighting,
            "profile_partition": self.profile_partition,
            "task_profile_count": self.task_profile_count,
            "resolved_profile_count": self.resolved_profile_count,
        }

    @classmethod
    def from_dict(
            cls, value: Mapping[str, Any]) -> "E4ExternalJobProfileContract":
        names = {
            "format", "profile_source", "artifact_format",
            "artifact_semantic_sha256", "source_manifest_sha256", "draw_seed",
            "weighting", "profile_partition", "task_profile_count",
            "resolved_profile_count",
        }
        if set(value) != names or value.get("format") != E4_EXTERNAL_JOB_PROFILE_FORMAT:
            raise ValueError("external Job profile contract fields are invalid")
        return cls(**{name: value[name] for name in names if name != "format"})


@dataclass(frozen=True)
class JobOffer:
    """Immutable complete-job offer from one origin device."""

    sequence: int
    job_id: str
    tick: int
    origin_device: int
    dag_id: str
    deadline_budget: int
    input_bits: int
    output_bits: int
    job_class: str = "balanced"
    cpu_work_multiplier: float = 1.0
    gpu_work_multiplier: float = 1.0
    memory_multiplier: float = 1.0

    def __post_init__(self) -> None:
        if int(self.sequence) < 0 or int(self.tick) < 0:
            raise ValueError("offer sequence and tick must be non-negative")
        if int(self.origin_device) < 0:
            raise ValueError("origin_device must be non-negative")
        if int(self.deadline_budget) <= 0:
            raise ValueError("deadline_budget must be positive")
        if int(self.input_bits) < 0 or int(self.output_bits) < 0:
            raise ValueError("payload sizes must be non-negative")
        object.__setattr__(self, "sequence", int(self.sequence))
        object.__setattr__(self, "job_id", _job_id(self.job_id))
        object.__setattr__(self, "tick", int(self.tick))
        object.__setattr__(self, "origin_device", int(self.origin_device))
        object.__setattr__(self, "dag_id", _ascii_text("dag_id", self.dag_id, 128))
        object.__setattr__(self, "deadline_budget", int(self.deadline_budget))
        object.__setattr__(self, "input_bits", int(self.input_bits))
        object.__setattr__(self, "output_bits", int(self.output_bits))
        profile = JobProfile(
            self.job_class, self.cpu_work_multiplier,
            self.gpu_work_multiplier, self.memory_multiplier)
        object.__setattr__(self, "job_class", profile.job_class)
        object.__setattr__(
            self, "cpu_work_multiplier", profile.cpu_work_multiplier)
        object.__setattr__(
            self, "gpu_work_multiplier", profile.gpu_work_multiplier)
        object.__setattr__(self, "memory_multiplier", profile.memory_multiplier)

    @property
    def absolute_deadline(self) -> int:
        return self.tick + self.deadline_budget

    @property
    def profile(self) -> JobProfile:
        return JobProfile(
            self.job_class, self.cpu_work_multiplier,
            self.gpu_work_multiplier, self.memory_multiplier)

    @property
    def has_default_profile(self) -> bool:
        return self.profile == JobProfile("balanced", 1.0, 1.0, 1.0)

    def work_multiplier(self, resource_id: int) -> float:
        """Return the work multiplier for resource 0=CPU or 1=GPU."""
        resource_id = int(resource_id)
        if resource_id == 0:
            return self.cpu_work_multiplier
        if resource_id == 1:
            return self.gpu_work_multiplier
        raise ValueError("Job work multipliers only define resource 0=CPU and 1=GPU")

    def to_dict(self, *, include_profile: bool = False) -> dict[str, Any]:
        payload = {
            "sequence": self.sequence,
            "job_id": self.job_id,
            "tick": self.tick,
            "origin_device": self.origin_device,
            "dag_id": self.dag_id,
            "deadline_budget": self.deadline_budget,
            "input_bits": self.input_bits,
            "output_bits": self.output_bits,
        }
        if include_profile:
            payload.update(self.profile.to_dict())
        return payload

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "JobOffer":
        base_names = (
            "sequence", "job_id", "tick", "origin_device", "dag_id",
            "deadline_budget", "input_bits", "output_bits")
        profile_names = (
            "job_class", "cpu_work_multiplier", "gpu_work_multiplier",
            "memory_multiplier")
        present = tuple(name in value for name in profile_names)
        if any(present) and not all(present):
            raise ValueError("Job offer contains a partial profile")
        payload = {name: value[name] for name in base_names}
        if all(present):
            payload.update({name: value[name] for name in profile_names})
        return cls(**payload)


@dataclass(frozen=True)
class E4ArrivalTape:
    """Typed, hashed, deterministic per-device complete-job tape."""

    n_devices: int
    horizon: int
    lambdas: tuple[float, ...]
    seed: int
    offers: tuple[JobOffer, ...] = field(repr=False)
    job_profile_seed: Optional[int] = None
    job_profile_weights: Optional[tuple[float, ...]] = None
    external_job_profile_contract: Optional[E4ExternalJobProfileContract] = None
    arrival_rate_multipliers: Optional[tuple[float, ...]] = None

    def __post_init__(self) -> None:
        n_devices = int(self.n_devices)
        horizon = int(self.horizon)
        if n_devices <= 0 or horizon <= 0:
            raise ValueError("n_devices and horizon must be positive")
        lambdas = _float_vector("lambdas", self.lambdas, n_devices)
        offers = tuple(self.offers)
        expected_sequence = tuple(range(len(offers)))
        if tuple(offer.sequence for offer in offers) != expected_sequence:
            raise ValueError("offers must have contiguous canonical sequences")
        ordering = tuple((offer.tick, offer.origin_device, offer.sequence) for offer in offers)
        if ordering != tuple(sorted(ordering)):
            raise ValueError("offers must be sorted by tick, origin, then sequence")
        ids = [offer.job_id for offer in offers]
        if len(ids) != len(set(ids)):
            raise ValueError("job IDs must be globally unique")
        for offer in offers:
            if offer.origin_device >= n_devices:
                raise ValueError("offer origin is out of range")
            if offer.tick >= horizon:
                raise ValueError("offer tick is outside tape horizon")
        object.__setattr__(self, "n_devices", n_devices)
        object.__setattr__(self, "horizon", horizon)
        object.__setattr__(self, "lambdas", lambdas)
        if int(self.seed) < 0:
            raise ValueError("seed must be non-negative")
        object.__setattr__(self, "seed", int(self.seed))
        object.__setattr__(self, "offers", offers)
        rate_multipliers = (
            None if self.arrival_rate_multipliers is None else
            _float_vector(
                "arrival_rate_multipliers",
                self.arrival_rate_multipliers,
                horizon))
        if rate_multipliers is not None and math.fsum(rate_multipliers) <= 0.0:
            raise ValueError("arrival rate multipliers must contain positive mass")
        object.__setattr__(
            self, "arrival_rate_multipliers", rate_multipliers)
        external_contract = self.external_job_profile_contract
        if external_contract is not None:
            if not isinstance(external_contract, E4ExternalJobProfileContract):
                raise ValueError(
                    "external_job_profile_contract has the wrong type")
            if self.job_profile_seed is not None or self.job_profile_weights is not None:
                raise ValueError(
                    "external and canonical Job profile contracts are exclusive")
            object.__setattr__(
                self, "external_job_profile_contract", external_contract)
        elif self.job_profile_seed is None:
            if self.job_profile_weights is not None:
                raise ValueError("job profile weights require a job profile seed")
            if any(not offer.has_default_profile for offer in offers):
                raise ValueError("non-default Job profiles require a job profile seed")
        else:
            profile_seed = int(self.job_profile_seed)
            if profile_seed < 0:
                raise ValueError("job profile seed must be non-negative")
            weights = normalize_job_profile_weights(self.job_profile_weights)
            panel = build_job_profile_panel(weights)
            for offer in offers:
                expected = panel.draw(offer.job_id, profile_seed)
                matches = (
                    offer.job_class == expected.job_class
                    and math.isclose(
                        offer.cpu_work_multiplier,
                        expected.cpu_work_multiplier,
                        rel_tol=0.0,
                        abs_tol=1e-12,
                    )
                    and math.isclose(
                        offer.gpu_work_multiplier,
                        expected.gpu_work_multiplier,
                        rel_tol=0.0,
                        abs_tol=1e-12,
                    )
                    and math.isclose(
                        offer.memory_multiplier,
                        expected.memory_multiplier,
                        rel_tol=0.0,
                        abs_tol=1e-12,
                    )
                )
                if not matches:
                    raise ValueError(
                        "resolved Job profile does not match the declared seed and panel")
            object.__setattr__(self, "job_profile_seed", profile_seed)
            object.__setattr__(self, "job_profile_weights", weights)

    @classmethod
    def generate(
            cls, lambdas: Sequence[float], horizon: int, seed: int,
            dag_ids: Sequence[str], deadline_budget: int | Sequence[int],
            input_bits: int | Sequence[int],
            output_bits: int | Sequence[int], *,
            job_profile_seed: Optional[int] = None,
            job_profile_weights: Mapping[str, float] | Sequence[float] | None = None,
            arrival_rate_multipliers: Optional[Sequence[float]] = None,
            ) -> "E4ArrivalTape":
        """Generate independent streams using one SeedSequence child per device."""
        rates = tuple(float(value) for value in lambdas)
        n_devices = len(rates)
        if n_devices <= 0:
            raise ValueError("lambdas must not be empty")
        rates = _float_vector("lambdas", rates, n_devices)
        horizon = int(horizon)
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        if int(seed) < 0:
            raise ValueError("seed must be non-negative")
        schedule = (
            None if arrival_rate_multipliers is None else
            _float_vector(
                "arrival_rate_multipliers", arrival_rate_multipliers, horizon))
        if schedule is not None and math.fsum(schedule) <= 0.0:
            raise ValueError("arrival rate multipliers must contain positive mass")
        dags = tuple(_ascii_text("dag_id", value, 128) for value in dag_ids)
        if not dags or len(set(dags)) != len(dags):
            raise ValueError("dag_ids must be non-empty and unique")
        deadlines = _positive_choice("deadline_budget", deadline_budget)
        inputs = _nonnegative_choice("input_bits", input_bits)
        outputs = _nonnegative_choice("output_bits", output_bits)

        generated: list[tuple[int, int, int, str, str, int, int, int]] = []
        seen_ids: set[str] = set()
        for origin, rate in enumerate(rates):
            rng = np.random.default_rng(np.random.SeedSequence([int(seed), origin]))
            local_sequence = 0
            for tick in range(horizon):
                effective_rate = rate * (
                    1.0 if schedule is None else schedule[tick])
                count = int(rng.poisson(effective_rate))
                for _ in range(count):
                    raw_id = rng.integers(0, 256, size=32, dtype=np.uint8).tobytes().hex()
                    if raw_id in seen_ids:
                        raise InvariantError("opaque job-ID collision")
                    seen_ids.add(raw_id)
                    dag_id = dags[int(rng.integers(0, len(dags)))]
                    deadline = deadlines[int(rng.integers(0, len(deadlines)))]
                    input_size = inputs[int(rng.integers(0, len(inputs)))]
                    output_size = outputs[int(rng.integers(0, len(outputs)))]
                    generated.append((
                        tick, origin, local_sequence, raw_id, dag_id, deadline,
                        input_size, output_size))
                    local_sequence += 1
        generated.sort(key=lambda item: (item[0], item[1], item[2]))
        offers = tuple(JobOffer(
            sequence=sequence, job_id=item[3], tick=item[0],
            origin_device=item[1], dag_id=item[4], deadline_budget=item[5],
            input_bits=item[6], output_bits=item[7])
            for sequence, item in enumerate(generated))
        if job_profile_seed is None:
            if job_profile_weights is not None:
                raise ValueError("job profile weights require a job profile seed")
            return cls(
                n_devices, horizon, rates, int(seed), offers,
                arrival_rate_multipliers=schedule)
        panel = build_job_profile_panel(job_profile_weights)
        profiles = panel.generate(
            tuple(offer.job_id for offer in offers), int(job_profile_seed))
        profiled_offers = tuple(JobOffer(
            **offer.to_dict(include_profile=False), **profile.to_dict())
            for offer, profile in zip(offers, profiles))
        return cls(
            n_devices, horizon, rates, int(seed), profiled_offers,
            int(job_profile_seed), panel.weights,
            arrival_rate_multipliers=schedule)

    @property
    def has_job_profiles(self) -> bool:
        return (
            self.job_profile_seed is not None
            or self.external_job_profile_contract is not None)

    @property
    def tape_format(self) -> str:
        if self.external_job_profile_contract is not None:
            return E4_EXTERNAL_PROFILE_TAPE_FORMAT
        return E4_PROFILE_TAPE_FORMAT if self.has_job_profiles else E4_TAPE_FORMAT

    def semantic_payload(self) -> dict[str, Any]:
        payload = {
            "format": E4_TAPE_FORMAT,
            "types": {
                "sequence": "int64",
                "job_id": "ascii-hex[64]",
                "tick": "int64",
                "origin_device": "int64",
                "dag_id": "ascii[1:128]",
                "deadline_budget": "int64",
                "input_bits": "int64",
                "output_bits": "int64",
                "lambdas": "float64[D]",
            },
            "n_devices": self.n_devices,
            "horizon": self.horizon,
            "lambdas": list(self.lambdas),
            "seed": self.seed,
            "offers": [
                offer.to_dict(include_profile=False) for offer in self.offers],
        }
        if self.arrival_rate_multipliers is not None:
            payload["types"]["arrival_rate_multipliers"] = "float64[T]"
            payload["arrival_rate_multipliers"] = list(
                self.arrival_rate_multipliers)
        if not self.has_job_profiles:
            return payload
        if self.external_job_profile_contract is not None:
            profile_metadata = self.external_job_profile_contract.to_dict()
            payload["format"] = E4_EXTERNAL_PROFILE_TAPE_FORMAT
        else:
            panel = build_job_profile_panel(self.job_profile_weights)
            profile_metadata = panel.to_dict()
            profile_metadata["seed"] = self.job_profile_seed
            payload["format"] = E4_PROFILE_TAPE_FORMAT
        payload["types"].update({
            "job_class": "ascii[1:16]",
            "cpu_work_multiplier": "float64",
            "gpu_work_multiplier": "float64",
            "memory_multiplier": "float64",
        })
        payload["job_profile"] = profile_metadata
        payload["offers"] = [
            offer.to_dict(include_profile=True) for offer in self.offers]
        return payload

    @property
    def semantic_sha256(self) -> str:
        return hashlib.sha256(_canonical_json(self.semantic_payload())).hexdigest()

    def save(self, path: os.PathLike[str] | str) -> str:
        """Atomically save typed arrays and their canonical semantic hash."""
        if (self.arrival_rate_multipliers is not None
                and self.external_job_profile_contract is None):
            raise ValueError(
                "scheduled arrivals require an external profiled-tape contract")
        target = os.path.abspath(os.fspath(path))
        directory = os.path.dirname(target)
        os.makedirs(directory, exist_ok=True)
        payload = self.semantic_payload()
        arrays = {
            "sequence": np.asarray([item.sequence for item in self.offers], dtype="<i8"),
            "job_id": np.asarray([item.job_id.encode("ascii") for item in self.offers], dtype="S64"),
            "tick": np.asarray([item.tick for item in self.offers], dtype="<i8"),
            "origin_device": np.asarray([item.origin_device for item in self.offers], dtype="<i8"),
            "dag_id": np.asarray([item.dag_id.encode("ascii") for item in self.offers], dtype="S128"),
            "deadline_budget": np.asarray([item.deadline_budget for item in self.offers], dtype="<i8"),
            "input_bits": np.asarray([item.input_bits for item in self.offers], dtype="<i8"),
            "output_bits": np.asarray([item.output_bits for item in self.offers], dtype="<i8"),
        }
        if self.has_job_profiles:
            arrays.update({
                "job_class": np.asarray(
                    [item.job_class.encode("ascii") for item in self.offers],
                    dtype="S16"),
                "cpu_work_multiplier": np.asarray(
                    [item.cpu_work_multiplier for item in self.offers], dtype="<f8"),
                "gpu_work_multiplier": np.asarray(
                    [item.gpu_work_multiplier for item in self.offers], dtype="<f8"),
                "memory_multiplier": np.asarray(
                    [item.memory_multiplier for item in self.offers], dtype="<f8"),
            })
        metadata = dict(payload)
        metadata.pop("offers")
        fd, temporary = tempfile.mkstemp(prefix=".e4-tape-", suffix=".npz", dir=directory)
        try:
            with os.fdopen(fd, "wb") as handle:
                np.savez_compressed(
                    handle, metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
                    sha256=np.asarray(self.semantic_sha256), **arrays)
            os.replace(temporary, target)
        except BaseException:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise
        return target

    @classmethod
    def load(cls, path: os.PathLike[str] | str) -> "E4ArrivalTape":
        """Load a tape fail-closed and verify schema, dtypes, and semantic hash."""
        base_required = {
            "metadata", "sha256", "sequence", "job_id", "tick",
            "origin_device", "dag_id", "deadline_budget", "input_bits",
            "output_bits",
        }
        profile_required = {
            "job_class", "cpu_work_multiplier", "gpu_work_multiplier",
            "memory_multiplier",
        }
        with np.load(os.path.abspath(os.fspath(path)), allow_pickle=False) as stored:
            if not {"metadata", "sha256"}.issubset(stored.files):
                raise ValueError("E4 tape fields do not match the canonical schema")
            metadata = json.loads(str(stored["metadata"].item()))
            if not isinstance(metadata, Mapping):
                raise ValueError("E4 tape metadata must be an object")
            saved_hash = str(stored["sha256"].item())
            tape_format = metadata.get("format")
            if tape_format == E4_TAPE_FORMAT:
                profiled = False
                required = base_required
            elif tape_format in {
                    E4_PROFILE_TAPE_FORMAT, E4_EXTERNAL_PROFILE_TAPE_FORMAT}:
                profiled = True
                required = base_required | profile_required
            else:
                raise ValueError("not an E4 complete-job tape")
            if set(stored.files) != required:
                raise ValueError("E4 tape fields do not match the canonical schema")
            expected_dtypes = {
                "sequence": np.dtype("<i8"), "job_id": np.dtype("S64"),
                "tick": np.dtype("<i8"), "origin_device": np.dtype("<i8"),
                "dag_id": np.dtype("S128"), "deadline_budget": np.dtype("<i8"),
                "input_bits": np.dtype("<i8"), "output_bits": np.dtype("<i8"),
            }
            if profiled:
                expected_dtypes.update({
                    "job_class": np.dtype("S16"),
                    "cpu_work_multiplier": np.dtype("<f8"),
                    "gpu_work_multiplier": np.dtype("<f8"),
                    "memory_multiplier": np.dtype("<f8"),
                })
            values: dict[str, np.ndarray] = {}
            length: int | None = None
            for name, expected in expected_dtypes.items():
                array = np.asarray(stored[name])
                if array.dtype != expected or array.ndim != 1:
                    raise ValueError(f"E4 tape field {name} has the wrong dtype or rank")
                if length is None:
                    length = len(array)
                elif len(array) != length:
                    raise ValueError("E4 tape arrays have inconsistent lengths")
                values[name] = array.copy()
        offers_list: list[JobOffer] = []
        for index in range(int(length or 0)):
            offer_payload: dict[str, Any] = {
                "sequence": int(values["sequence"][index]),
                "job_id": bytes(values["job_id"][index]).decode("ascii"),
                "tick": int(values["tick"][index]),
                "origin_device": int(values["origin_device"][index]),
                "dag_id": bytes(values["dag_id"][index]).decode("ascii"),
                "deadline_budget": int(values["deadline_budget"][index]),
                "input_bits": int(values["input_bits"][index]),
                "output_bits": int(values["output_bits"][index]),
            }
            if profiled:
                offer_payload.update({
                    "job_class": bytes(values["job_class"][index]).decode("ascii"),
                    "cpu_work_multiplier": float(
                        values["cpu_work_multiplier"][index]),
                    "gpu_work_multiplier": float(
                        values["gpu_work_multiplier"][index]),
                    "memory_multiplier": float(values["memory_multiplier"][index]),
                })
            offers_list.append(JobOffer(**offer_payload))
        offers = tuple(offers_list)
        profile_seed: Optional[int] = None
        profile_weights: Optional[tuple[float, ...]] = None
        external_contract: Optional[E4ExternalJobProfileContract] = None
        if profiled:
            profile_metadata = metadata.get("job_profile")
            if not isinstance(profile_metadata, Mapping):
                raise ValueError("profiled E4 tape requires Job profile metadata")
            if tape_format == E4_EXTERNAL_PROFILE_TAPE_FORMAT:
                external_contract = E4ExternalJobProfileContract.from_dict(
                    profile_metadata)
            else:
                if profile_metadata.get("format") != E4_JOB_PROFILE_FORMAT:
                    raise ValueError("unsupported E4 Job profile format")
                try:
                    profile_seed = int(profile_metadata["seed"])
                    profile_weights = tuple(
                        float(value) for value in profile_metadata["weights"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError("invalid E4 Job profile metadata") from exc
        tape = cls(
            n_devices=int(metadata["n_devices"]), horizon=int(metadata["horizon"]),
            lambdas=tuple(float(value) for value in metadata["lambdas"]),
            seed=int(metadata["seed"]), offers=offers,
            job_profile_seed=profile_seed,
            job_profile_weights=profile_weights,
            external_job_profile_contract=external_contract,
            arrival_rate_multipliers=(
                None if "arrival_rate_multipliers" not in metadata else
                tuple(float(value) for value in metadata[
                    "arrival_rate_multipliers"])))
        if metadata != {key: value for key, value in tape.semantic_payload().items()
                        if key != "offers"}:
            raise ValueError("E4 tape metadata is not canonical")
        if tape.semantic_sha256 != saved_hash:
            raise ValueError("E4 tape semantic SHA256 mismatch")
        return tape


@dataclass(frozen=True)
class DAGSpec:
    """One acyclic operation graph with compute and memory demand."""

    dag_id: str
    operation_slots: tuple[tuple[Optional[int], ...], ...]
    edges: tuple[tuple[int, int], ...]
    memory_demand: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        dag_id = _ascii_text("dag_id", self.dag_id, 128)
        slots = tuple(tuple(None if value is None else int(value) for value in row)
                      for row in self.operation_slots)
        if not slots or not slots[0]:
            raise ValueError("DAG must contain operations and resource types")
        n_resources = len(slots[0])
        for row in slots:
            if len(row) != n_resources:
                raise ValueError("operation resource vectors must have equal length")
            if all(value is None for value in row):
                raise ValueError("every operation needs at least one supported resource")
            if any(value is not None and value <= 0 for value in row):
                raise ValueError("supported operation busy slots must be positive")
        n_operations = len(slots)
        if self.memory_demand:
            memory = _float_vector(
                "memory_demand", self.memory_demand, n_operations)
        else:
            memory = tuple(0.0 for _ in range(n_operations))
        edges = tuple(sorted({(int(source), int(target)) for source, target in self.edges}))
        if len(edges) != len(self.edges):
            raise ValueError("DAG edges must be unique")
        predecessors = [set() for _ in range(n_operations)]
        successors = [set() for _ in range(n_operations)]
        for source, target in edges:
            if not 0 <= source < n_operations or not 0 <= target < n_operations:
                raise ValueError("DAG edge endpoint is out of range")
            if source == target:
                raise ValueError("DAG self loops are forbidden")
            predecessors[target].add(source)
            successors[source].add(target)
        indegree = [len(row) for row in predecessors]
        frontier = [index for index, value in enumerate(indegree) if value == 0]
        visited = 0
        while frontier:
            node = frontier.pop()
            visited += 1
            for target in successors[node]:
                indegree[target] -= 1
                if indegree[target] == 0:
                    frontier.append(target)
        if visited != n_operations:
            raise ValueError("operation graph must be acyclic")
        object.__setattr__(self, "dag_id", dag_id)
        object.__setattr__(self, "operation_slots", slots)
        object.__setattr__(self, "edges", edges)
        object.__setattr__(self, "memory_demand", memory)

    @property
    def n_operations(self) -> int:
        return len(self.operation_slots)

    @property
    def n_resources(self) -> int:
        return len(self.operation_slots[0])

    @property
    def predecessors(self) -> tuple[tuple[int, ...], ...]:
        rows = [[] for _ in range(self.n_operations)]
        for source, target in self.edges:
            rows[target].append(source)
        return tuple(tuple(row) for row in rows)

    @property
    def successors(self) -> tuple[tuple[int, ...], ...]:
        rows = [[] for _ in range(self.n_operations)]
        for source, target in self.edges:
            rows[source].append(target)
        return tuple(tuple(row) for row in rows)

    @property
    def sources(self) -> tuple[int, ...]:
        return tuple(index for index, row in enumerate(self.predecessors) if not row)

    @property
    def sinks(self) -> tuple[int, ...]:
        return tuple(index for index, row in enumerate(self.successors) if not row)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dag_id": self.dag_id,
            "operation_slots": [list(row) for row in self.operation_slots],
            "edges": [list(edge) for edge in self.edges],
            "memory_demand": list(self.memory_demand),
        }


@dataclass(frozen=True)
class E4Config:
    """Static E4 configuration with directed network and device resources."""

    n_devices: int
    link_bits_per_slot: tuple[tuple[float, ...], ...]
    initial_energy: tuple[float, ...]
    battery_capacity: tuple[float, ...]
    compute_energy_per_slot: tuple[tuple[float, ...], ...]
    tx_energy_per_slot: tuple[tuple[float, ...], ...]
    ready_queue_capacity: tuple[int, ...]
    rx_energy_per_slot: Optional[tuple[tuple[float, ...], ...]] = None
    energy_arrival_per_slot: Optional[tuple[float, ...]] = None
    max_live_jobs: Optional[int] = None
    warmup_slots: int = 0
    measurement_slots: int = 0
    memory_capacity: Optional[tuple[float, ...]] = None
    link_latency_slots: Optional[tuple[tuple[int, ...], ...]] = None
    compute_rate: Optional[tuple[tuple[float, ...], ...]] = None
    resource_available: Optional[tuple[tuple[bool, ...], ...]] = None
    memory_bandwidth: Optional[tuple[float, ...]] = None
    resource_types: Optional[tuple[str, ...]] = None

    def __post_init__(self) -> None:
        devices = int(self.n_devices)
        if devices <= 0:
            raise ValueError("n_devices must be positive")
        links = _float_matrix(
            "link_bits_per_slot", self.link_bits_per_slot, devices, devices)
        link_latency = normalize_link_latency_slots(
            self.link_latency_slots, devices)
        initial = _float_vector("initial_energy", self.initial_energy, devices)
        capacities = _float_vector("battery_capacity", self.battery_capacity, devices)
        if any(capacity <= 0.0 for capacity in capacities):
            raise ValueError("battery capacities must be positive")
        if any(value > capacities[index] for index, value in enumerate(initial)):
            raise ValueError("initial energy exceeds battery capacity")
        compute_rows = tuple(tuple(float(value) for value in row)
                             for row in self.compute_energy_per_slot)
        if len(compute_rows) != devices or not compute_rows or not compute_rows[0]:
            raise ValueError("compute_energy_per_slot must have shape [D,H]")
        resources = len(compute_rows[0])
        compute = _float_matrix(
            "compute_energy_per_slot", compute_rows, devices, resources)
        memory_value = self.memory_capacity
        if memory_value is None:
            memory_value = tuple(1.0 for _ in range(devices))
        memory = _float_vector("memory_capacity", memory_value, devices)
        if any(value <= 0.0 for value in memory):
            raise ValueError("memory_capacity must be positive for every device")
        compute_rate_value = self.compute_rate
        if compute_rate_value is None:
            compute_rate_value = tuple(
                tuple(1.0 for _ in range(resources))
                for _ in range(devices))
        compute_rate = _float_matrix(
            "compute_rate", compute_rate_value, devices, resources)
        if any(value <= 0.0 for row in compute_rate for value in row):
            raise ValueError("compute_rate must be positive for every resource")
        resource_available_value = self.resource_available
        if resource_available_value is None:
            resource_available_value = tuple(
                tuple(True for _ in range(resources))
                for _ in range(devices))
        resource_available = _bool_matrix(
            "resource_available", resource_available_value,
            devices, resources)
        if any(not any(row) for row in resource_available):
            raise ValueError("every device requires one available resource")
        memory_bandwidth_value = self.memory_bandwidth
        memory_bandwidth = None
        if memory_bandwidth_value is not None:
            memory_bandwidth = _float_vector(
                "memory_bandwidth", memory_bandwidth_value, devices)
            if any(value <= 0.0 for value in memory_bandwidth):
                raise ValueError(
                    "memory_bandwidth must be positive when enabled")
        resource_types_value = self.resource_types
        if resource_types_value is None:
            resource_types_value = tuple(
                f"resource-{resource}" for resource in range(resources))
        resource_types = tuple(
            _ascii_text(f"resource_types[{index}]", value, 64)
            for index, value in enumerate(resource_types_value))
        if len(resource_types) != resources or len(set(resource_types)) != resources:
            raise ValueError("resource_types must uniquely label every resource")
        tx = _float_matrix("tx_energy_per_slot", self.tx_energy_per_slot, devices, devices)
        rx_value = self.rx_energy_per_slot
        if rx_value is None:
            rx_value = tuple(tuple(0.0 for _ in range(devices)) for _ in range(devices))
        rx = _float_matrix("rx_energy_per_slot", rx_value, devices, devices)
        arrivals_value = self.energy_arrival_per_slot
        if arrivals_value is None:
            arrivals_value = tuple(0.0 for _ in range(devices))
        arrivals = _float_vector("energy_arrival_per_slot", arrivals_value, devices)
        ready = tuple(int(value) for value in self.ready_queue_capacity)
        if len(ready) != devices or any(value <= 0 for value in ready):
            raise ValueError("ready_queue_capacity must be positive for every device")
        if any(links[index][index] != 0.0 for index in range(devices)):
            raise ValueError("diagonal link rates must be zero")
        if any(link_latency[index][index] != 0 for index in range(devices)):
            raise ValueError("diagonal link latencies must be zero")
        if any(tx[index][index] != 0.0 or rx[index][index] != 0.0
               for index in range(devices)):
            raise ValueError("diagonal communication energy costs must be zero")
        if any(
                links[source][target] == 0.0
                and link_latency[source][target] != 0
                for source in range(devices)
                for target in range(devices)):
            raise ValueError("nonexistent links cannot carry link latency")
        max_live = self.max_live_jobs
        if max_live is not None and int(max_live) <= 0:
            raise ValueError("max_live_jobs must be positive when set")
        warmup = int(self.warmup_slots)
        measurement = int(self.measurement_slots)
        if warmup < 0 or measurement < 0:
            raise ValueError("occupancy windows must be non-negative")
        object.__setattr__(self, "n_devices", devices)
        object.__setattr__(self, "link_bits_per_slot", links)
        object.__setattr__(self, "link_latency_slots", link_latency)
        object.__setattr__(self, "initial_energy", initial)
        object.__setattr__(self, "battery_capacity", capacities)
        object.__setattr__(self, "compute_energy_per_slot", compute)
        object.__setattr__(self, "memory_capacity", memory)
        object.__setattr__(self, "compute_rate", compute_rate)
        object.__setattr__(self, "resource_available", resource_available)
        object.__setattr__(self, "memory_bandwidth", memory_bandwidth)
        object.__setattr__(self, "resource_types", resource_types)
        object.__setattr__(self, "tx_energy_per_slot", tx)
        object.__setattr__(self, "rx_energy_per_slot", rx)
        object.__setattr__(self, "energy_arrival_per_slot", arrivals)
        object.__setattr__(self, "ready_queue_capacity", ready)
        object.__setattr__(self, "max_live_jobs", None if max_live is None else int(max_live))
        object.__setattr__(self, "warmup_slots", warmup)
        object.__setattr__(self, "measurement_slots", measurement)

    @property
    def n_resources(self) -> int:
        return len(self.compute_energy_per_slot[0])

    def feasible_devices(self, origin: int) -> tuple[int, ...]:
        origin = int(origin)
        if not 0 <= origin < self.n_devices:
            raise ValueError("origin is out of range")
        neighbors = [device for device in range(self.n_devices)
                     if device != origin
                     and self.link_bits_per_slot[origin][device] > 0.0
                     and self.link_bits_per_slot[device][origin] > 0.0]
        return (origin, *neighbors)

    def fingerprint_payload(self) -> dict[str, Any]:
        return {
            "n_devices": self.n_devices,
            "link_bits_per_slot": [list(row) for row in self.link_bits_per_slot],
            "link_latency_slots": [
                list(row) for row in self.link_latency_slots or ()],
            "initial_energy": list(self.initial_energy),
            "battery_capacity": list(self.battery_capacity),
            "compute_energy_per_slot": [list(row) for row in self.compute_energy_per_slot],
            "memory_capacity": list(self.memory_capacity or ()),
            "compute_rate": [list(row) for row in self.compute_rate or ()],
            "resource_available": [
                list(row) for row in self.resource_available or ()],
            "memory_bandwidth": (
                None if self.memory_bandwidth is None
                else list(self.memory_bandwidth)),
            "resource_types": list(self.resource_types or ()),
            "tx_energy_per_slot": [list(row) for row in self.tx_energy_per_slot],
            "rx_energy_per_slot": [list(row) for row in self.rx_energy_per_slot or ()],
            "energy_arrival_per_slot": list(self.energy_arrival_per_slot or ()),
            "ready_queue_capacity": list(self.ready_queue_capacity),
            "max_live_jobs": self.max_live_jobs,
            "warmup_slots": self.warmup_slots,
            "measurement_slots": self.measurement_slots,
        }

    def device_profile_payload(self) -> dict[str, Any]:
        return {
            "compute_rate": [list(row) for row in self.compute_rate or ()],
            "resource_available": [
                list(row) for row in self.resource_available or ()],
            "compute_energy_per_slot": [
                list(row) for row in self.compute_energy_per_slot],
            "memory_capacity": list(self.memory_capacity or ()),
            "memory_bandwidth": (
                None if self.memory_bandwidth is None
                else list(self.memory_bandwidth)),
            "initial_energy": list(self.initial_energy),
            "battery_capacity": list(self.battery_capacity),
            "energy_arrival_per_slot": list(
                self.energy_arrival_per_slot or ()),
            "resource_types": list(self.resource_types or ()),
        }


def effective_memory_demand(
        base_memory_demand: float, memory_multiplier: float = 1.0) -> float:
    base = float(base_memory_demand)
    multiplier = float(memory_multiplier)
    if (not math.isfinite(base) or base < 0.0
            or not math.isfinite(multiplier) or multiplier <= 0.0):
        raise ValueError("memory demand and multiplier must be finite and valid")
    return base * multiplier


def effective_operation_busy_slots(
        config: E4Config, *, device: int, resource: int,
        base_slots: float, work_multiplier: float = 1.0,
        memory_demand: float = 0.0, memory_multiplier: float = 1.0,
) -> int:
    """Return the frozen V1 compute/memory service duration."""

    device = int(device)
    resource = int(resource)
    if not 0 <= device < config.n_devices or not 0 <= resource < config.n_resources:
        raise ValueError("device or resource is out of range")
    if not (config.resource_available or ())[device][resource]:
        raise ValueError("operation uses an unavailable device resource")
    work = float(base_slots) * float(work_multiplier)
    if (not math.isfinite(work) or work <= 0.0):
        raise ValueError("operation work must be finite and positive")
    compute_slots = int(math.ceil(
        work / (config.compute_rate or ())[device][resource]))
    memory = effective_memory_demand(memory_demand, memory_multiplier)
    memory_slots = 0
    if config.memory_bandwidth is not None and memory > 0.0:
        memory_slots = int(math.ceil(
            memory / config.memory_bandwidth[device]))
    return max(1, compute_slots, memory_slots)


@dataclass(frozen=True)
class PlacementDecision:
    """One exact, fully masked whole-job placement action."""

    epoch: int
    job_id: str
    execution_device: int
    arrival_sequence: int
    origin_device: int
    absolute_deadline: int


@dataclass(frozen=True)
class OperationDecision:
    """One exact, fully masked operation/resource start action."""

    epoch: int
    job_id: str
    operation_id: int
    resource_id: int
    arrival_sequence: int
    execution_device: int
    absolute_deadline: int
    busy_slots: int
    memory_demand: float


@dataclass(frozen=True)
class AccountingSnapshot:
    """Exactly-once logical-job accounting at one decision boundary."""

    offered: int
    admitted: int
    rejected: int
    completed: int
    violated: int
    pending: int
    completed_ids: tuple[str, ...]
    violated_ids: tuple[str, ...]
    pending_ids: tuple[str, ...]

    @property
    def reconciled(self) -> bool:
        return self.admitted == self.completed + self.violated + self.pending


@dataclass(frozen=True)
class E4Metrics:
    """Counters that supplement, but never replace, logical-job accounting."""

    accounting: AccountingSnapshot
    local_placements: int
    remote_placements: int
    input_transfers_started: int
    result_transfers_started: int
    invalid_actions: int
    spent_energy: tuple[float, ...]


@dataclass(frozen=True)
class ReservationView:
    """Read-only active reusable-resource ownership."""

    reservation_id: int
    kind: str
    resource_key: tuple[int, ...]
    job_id: str
    acquired_at: int
    finish_time: int
    transfer_kind: Optional[TransferKind] = None
    operation_id: Optional[int] = None
    memory_allocation: Optional[tuple[int, float]] = None


@dataclass(frozen=True)
class JobView:
    """Immutable policy observation for one admitted job."""

    job_id: str
    arrival_sequence: int
    origin_device: int
    arrival_time: int
    absolute_deadline: int
    input_bits: int
    output_bits: int
    dag_id: str
    phase: JobPhase
    execution_device: Optional[int]
    ready_operations: tuple[int, ...]
    running_operations: tuple[int, ...]
    completed_operations: tuple[int, ...]
    edge_tokens: tuple[tuple[int, int], ...]
    sink_tokens: tuple[int, ...]
    sink_gate: bool
    live_token: bool
    result_created: bool
    job_class: str = "balanced"
    cpu_work_multiplier: float = 1.0
    gpu_work_multiplier: float = 1.0
    memory_multiplier: float = 1.0

    def work_multiplier(self, resource_id: int) -> float:
        """Return the work multiplier for resource 0=CPU or 1=GPU."""
        resource_id = int(resource_id)
        if resource_id == 0:
            return self.cpu_work_multiplier
        if resource_id == 1:
            return self.gpu_work_multiplier
        raise ValueError(
            "Job work multipliers only define resource 0=CPU and 1=GPU")


@dataclass(frozen=True)
class E4StateView:
    """Read-only state used by policies without exposing mutable internals."""

    time: int
    epoch: int
    battery: tuple[float, ...]
    battery_capacity: tuple[float, ...]
    energy_arrival_per_slot: tuple[float, ...]
    spent_energy: tuple[float, ...]
    jobs: tuple[JobView, ...]
    ready_queue_lengths: tuple[int, ...]
    ready_queue_capacities: tuple[int, ...]
    compute_busy: tuple[tuple[bool, ...], ...]
    compute_energy_per_slot: tuple[tuple[float, ...], ...]
    compute_rate: tuple[tuple[float, ...], ...]
    resource_available: tuple[tuple[bool, ...], ...]
    resource_types: tuple[str, ...]
    memory_capacity: tuple[float, ...]
    memory_available: tuple[float, ...]
    memory_bandwidth: Optional[tuple[float, ...]]
    link_busy: tuple[tuple[bool, ...], ...]
    link_queue_lengths: tuple[tuple[int, ...], ...]
    link_rates: tuple[tuple[float, ...], ...]
    link_latency_slots: tuple[tuple[int, ...], ...]
    communication_fifo: tuple[tuple[int, int, tuple[tuple[int, TransferKind, str], ...]], ...]
    active_reservations: tuple[ReservationView, ...]
    accounting: AccountingSnapshot


@dataclass
class _JobRuntime:
    offer: JobOffer
    phase: JobPhase = JobPhase.UNPLACED
    execution_device: Optional[int] = None
    source_expanded: bool = False
    ready_operations: set[int] = field(default_factory=set)
    running_operations: set[int] = field(default_factory=set)
    completed_operations: set[int] = field(default_factory=set)
    edge_tokens: set[tuple[int, int]] = field(default_factory=set)
    sink_tokens: set[int] = field(default_factory=set)
    sink_gate: bool = True
    live_token: bool = True
    result_created: bool = False
    terminal_time: Optional[int] = None
    terminal_reason: Optional[str] = None


@dataclass(frozen=True)
class _TransferRequest:
    sequence: int
    kind: TransferKind
    job_id: str
    source: int
    target: int
    bits: int
    busy_slots: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence, "kind": self.kind.value,
            "job_id": self.job_id, "source": self.source,
            "target": self.target, "bits": self.bits,
            "busy_slots": self.busy_slots,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "_TransferRequest":
        return cls(
            sequence=int(value["sequence"]), kind=TransferKind(value["kind"]),
            job_id=_job_id(value["job_id"]), source=int(value["source"]),
            target=int(value["target"]), bits=int(value["bits"]),
            busy_slots=int(value["busy_slots"]))


@dataclass
class _Reservation:
    reservation_id: int
    kind: str
    resource_key: tuple[int, ...]
    job_id: str
    acquired_at: int
    spent_energy: tuple[tuple[int, float], ...]
    memory_allocation: Optional[tuple[int, float]] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "reservation_id": self.reservation_id, "kind": self.kind,
            "resource_key": list(self.resource_key), "job_id": self.job_id,
            "acquired_at": self.acquired_at,
            "spent_energy": [[device, value] for device, value in self.spent_energy],
            "memory_allocation": (
                None if self.memory_allocation is None
                else list(self.memory_allocation)),
        }


@dataclass(frozen=True)
class _TransferService:
    request: _TransferRequest
    reservation_id: int
    finish_time: int


@dataclass(frozen=True)
class _ComputeService:
    job_id: str
    operation_id: int
    device: int
    resource_id: int
    reservation_id: int
    finish_time: int


class E4Environment:
    """Policy-facing E4 runtime with exact action and boundary semantics."""

    def __init__(
            self, config: E4Config, dags: Sequence[DAGSpec],
            tape: Optional[E4ArrivalTape] = None) -> None:
        self.config = config
        dag_rows = tuple(dags)
        if not dag_rows:
            raise ValueError("at least one DAGSpec is required")
        if any(dag.n_resources != config.n_resources for dag in dag_rows):
            raise ValueError("every DAG resource dimension must match E4Config")
        if len({dag.dag_id for dag in dag_rows}) != len(dag_rows):
            raise ValueError("DAG IDs must be unique")
        self.dags = {dag.dag_id: dag for dag in dag_rows}
        for origin in range(config.n_devices):
            for dag in dag_rows:
                if not self.feasible_execution_devices(origin, dag):
                    raise ValueError(
                        f"DAG {dag.dag_id!r} has no feasible execution device "
                        f"for origin {origin}")
        if tape is not None:
            if tape.n_devices != config.n_devices:
                raise ValueError("arrival tape device count does not match config")
            unknown = {offer.dag_id for offer in tape.offers} - set(self.dags)
            if unknown:
                raise ValueError(f"arrival tape references unknown DAGs: {sorted(unknown)}")
        self.tape = tape
        self._config_fingerprint = hashlib.sha256(_canonical_json({
            "config": config.fingerprint_payload(),
            "dags": [self.dags[name].to_dict() for name in sorted(self.dags)],
            "tape_sha256": None if tape is None else tape.semantic_sha256,
        })).hexdigest()

        self.time = 0
        self.epoch = 0
        self.closed = False
        self._initial_boundary_processed = False
        self._tape_cursor = 0
        self._queue_sequence = 0
        self._reservation_sequence = 0
        self._jobs: dict[str, _JobRuntime] = {}
        self._offered_ids: set[str] = set()
        self._offer_sequence_by_id: dict[str, int] = {}
        self._rejected_ids: set[str] = set()
        self._completed_ids: set[str] = set()
        self._violated_ids: set[str] = set()
        self._ready_queues: list[list[tuple[int, str, int]]] = [
            [] for _ in range(config.n_devices)]
        self._communication_queues: dict[tuple[int, int], list[_TransferRequest]] = {
            (source, target): []
            for source in range(config.n_devices)
            for target in range(config.n_devices)
            if source != target and config.link_bits_per_slot[source][target] > 0.0
        }
        self._active_transfers: dict[tuple[int, int], _TransferService] = {}
        self._active_compute: dict[tuple[int, int], _ComputeService] = {}
        self._reservations: dict[int, _Reservation] = {}
        self._released_reservation_count = 0
        self._released_reservation_digest = hashlib.sha256(_canonical_json({
            "format": RELEASE_AUDIT_FORMAT,
        })).hexdigest()
        self._memory_available = list(config.memory_capacity or ())
        self._battery = list(config.initial_energy)
        self._spent_energy = [0.0] * config.n_devices
        self._local_placements = 0
        self._remote_placements = 0
        self._input_transfers_started = 0
        self._result_transfers_started = 0
        self._invalid_actions = 0
        self._occupancy: Optional[FixedWindowOccupancy]
        if config.measurement_slots > 0:
            compute_capacity = np.ones(
                (config.n_devices, config.n_resources), dtype=np.float64)
            link_capacity = np.asarray(
                [[0.0 if source == target or
                  config.link_bits_per_slot[source][target] <= 0.0 else 1.0
                  for target in range(config.n_devices)]
                 for source in range(config.n_devices)], dtype=np.float64)
            self._occupancy = FixedWindowOccupancy(
                config.warmup_slots, config.measurement_slots,
                compute_capacity, link_capacity,
                np.asarray(config.memory_capacity, dtype=np.float64))
        else:
            self._occupancy = None

    @property
    def battery(self) -> tuple[float, ...]:
        return tuple(self._battery)

    @property
    def tape_cursor(self) -> int:
        return self._tape_cursor

    def feasible_execution_devices(
            self, origin: int, dag: DAGSpec | str, *,
            memory_multiplier: float = 1.0) -> tuple[int, ...]:
        """Return topology-, queue-, and memory-feasible whole-job targets."""
        origin = int(origin)
        dag_spec = self.dags[dag] if isinstance(dag, str) else dag
        if dag_spec.dag_id not in self.dags or self.dags[dag_spec.dag_id] != dag_spec:
            raise ValueError("DAG is not registered in this environment")
        effective_memory = tuple(
            effective_memory_demand(demand, memory_multiplier)
            for demand in dag_spec.memory_demand)
        result: list[int] = []
        for device in self.config.feasible_devices(origin):
            if self.config.ready_queue_capacity[device] < len(dag_spec.sources):
                continue
            every_operation_fits = all(
                capacity_allows(
                    (self.config.memory_capacity or ())[device],
                    effective_memory[operation])
                and any(
                    slots is not None
                    and (self.config.resource_available or ())[device][resource]
                    for resource, slots in enumerate(
                        dag_spec.operation_slots[operation]))
                for operation in range(dag_spec.n_operations))
            if every_operation_fits:
                result.append(device)
        return tuple(result)

    def accounting(self) -> AccountingSnapshot:
        pending = set(self._jobs) - self._completed_ids - self._violated_ids
        key = lambda job_id: self._jobs[job_id].offer.sequence
        completed = tuple(sorted(self._completed_ids, key=key))
        violated = tuple(sorted(self._violated_ids, key=key))
        pending_ids = tuple(sorted(pending, key=key))
        result = AccountingSnapshot(
            offered=len(self._offered_ids), admitted=len(self._jobs),
            rejected=len(self._rejected_ids), completed=len(completed),
            violated=len(violated), pending=len(pending_ids),
            completed_ids=completed, violated_ids=violated,
            pending_ids=pending_ids)
        if not result.reconciled:
            raise InvariantError("admitted accounting does not reconcile")
        return result

    def view(self) -> E4StateView:
        jobs = tuple(JobView(
            job_id=runtime.offer.job_id,
            arrival_sequence=runtime.offer.sequence,
            origin_device=runtime.offer.origin_device,
            arrival_time=runtime.offer.tick,
            absolute_deadline=runtime.offer.absolute_deadline,
            input_bits=runtime.offer.input_bits,
            output_bits=runtime.offer.output_bits,
            dag_id=runtime.offer.dag_id,
            job_class=runtime.offer.job_class,
            cpu_work_multiplier=runtime.offer.cpu_work_multiplier,
            gpu_work_multiplier=runtime.offer.gpu_work_multiplier,
            memory_multiplier=runtime.offer.memory_multiplier,
            phase=runtime.phase,
            execution_device=runtime.execution_device,
            ready_operations=tuple(sorted(runtime.ready_operations)),
            running_operations=tuple(sorted(runtime.running_operations)),
            completed_operations=tuple(sorted(runtime.completed_operations)),
            edge_tokens=tuple(sorted(runtime.edge_tokens)),
            sink_tokens=tuple(sorted(runtime.sink_tokens)),
            sink_gate=runtime.sink_gate,
            live_token=runtime.live_token,
            result_created=runtime.result_created,
        ) for runtime in sorted(self._jobs.values(), key=lambda item: item.offer.sequence))
        compute_busy = tuple(tuple((device, resource) in self._active_compute
                                   for resource in range(self.config.n_resources))
                             for device in range(self.config.n_devices))
        link_busy = tuple(tuple((source, target) in self._active_transfers
                                for target in range(self.config.n_devices))
                          for source in range(self.config.n_devices))
        link_queues = tuple(tuple(len(self._communication_queues.get((source, target), ()))
                                  for target in range(self.config.n_devices))
                            for source in range(self.config.n_devices))
        fifo = tuple((source, target, tuple(
            (request.sequence, request.kind, request.job_id)
            for request in self._communication_queues[(source, target)]))
            for source, target in sorted(self._communication_queues))
        active: list[ReservationView] = []
        for service in self._active_compute.values():
            reservation = self._reservations[service.reservation_id]
            active.append(ReservationView(
                reservation_id=reservation.reservation_id, kind=reservation.kind,
                resource_key=reservation.resource_key, job_id=reservation.job_id,
                acquired_at=reservation.acquired_at,
                finish_time=service.finish_time,
                operation_id=service.operation_id,
                memory_allocation=reservation.memory_allocation))
        for service in self._active_transfers.values():
            reservation = self._reservations[service.reservation_id]
            active.append(ReservationView(
                reservation_id=reservation.reservation_id, kind=reservation.kind,
                resource_key=reservation.resource_key, job_id=reservation.job_id,
                acquired_at=reservation.acquired_at,
                finish_time=service.finish_time,
                transfer_kind=service.request.kind))
        active.sort(key=lambda item: item.reservation_id)
        return E4StateView(
            time=self.time, epoch=self.epoch, battery=tuple(self._battery),
            battery_capacity=self.config.battery_capacity,
            energy_arrival_per_slot=self.config.energy_arrival_per_slot or (),
            spent_energy=tuple(self._spent_energy), jobs=jobs,
            ready_queue_lengths=tuple(len(row) for row in self._ready_queues),
            ready_queue_capacities=self.config.ready_queue_capacity,
            compute_busy=compute_busy,
            compute_energy_per_slot=self.config.compute_energy_per_slot,
            compute_rate=self.config.compute_rate or (),
            resource_available=self.config.resource_available or (),
            resource_types=self.config.resource_types or (),
            memory_capacity=self.config.memory_capacity or (),
            memory_available=tuple(self._memory_available),
            memory_bandwidth=self.config.memory_bandwidth,
            link_busy=link_busy,
            link_queue_lengths=link_queues,
            link_rates=self.config.link_bits_per_slot,
            link_latency_slots=self.config.link_latency_slots or (),
            communication_fifo=fifo,
            active_reservations=tuple(active),
            accounting=self.accounting())

    def metrics(self) -> E4Metrics:
        return E4Metrics(
            accounting=self.accounting(),
            local_placements=self._local_placements,
            remote_placements=self._remote_placements,
            input_transfers_started=self._input_transfers_started,
            result_transfers_started=self._result_transfers_started,
            invalid_actions=self._invalid_actions,
            spent_energy=tuple(self._spent_energy))

    def legal_placements(self) -> tuple[PlacementDecision, ...]:
        if self.closed:
            return ()
        result: list[PlacementDecision] = []
        for runtime in sorted(self._jobs.values(), key=lambda item: item.offer.sequence):
            if runtime.phase != JobPhase.UNPLACED:
                continue
            offer = runtime.offer
            dag = self.dags[offer.dag_id]
            for device in self.feasible_execution_devices(
                    offer.origin_device, dag,
                    memory_multiplier=offer.memory_multiplier):
                result.append(PlacementDecision(
                    epoch=self.epoch, job_id=offer.job_id,
                    execution_device=device, arrival_sequence=offer.sequence,
                    origin_device=offer.origin_device,
                    absolute_deadline=offer.absolute_deadline))
        return tuple(result)

    def legal_operations(self) -> tuple[OperationDecision, ...]:
        if self.closed:
            return ()
        result: list[OperationDecision] = []
        for runtime in sorted(self._jobs.values(), key=lambda item: item.offer.sequence):
            if runtime.phase not in {JobPhase.READY, JobPhase.RUNNING}:
                continue
            if runtime.execution_device is None:
                raise InvariantError("ready job lacks execution device")
            device = runtime.execution_device
            dag = self.dags[runtime.offer.dag_id]
            for operation in sorted(runtime.ready_operations):
                base_memory_demand = dag.memory_demand[operation]
                memory_demand = effective_memory_demand(
                    base_memory_demand, runtime.offer.memory_multiplier)
                for resource, base_slots in enumerate(dag.operation_slots[operation]):
                    if (base_slots is None
                            or not (self.config.resource_available or ())
                            [device][resource]
                            or (device, resource) in self._active_compute):
                        continue
                    if not capacity_allows(
                            self._memory_available[device], memory_demand):
                        continue
                    busy_slots = effective_operation_busy_slots(
                        self.config, device=device, resource=resource,
                        base_slots=base_slots,
                        work_multiplier=runtime.offer.work_multiplier(resource),
                        memory_demand=base_memory_demand,
                        memory_multiplier=runtime.offer.memory_multiplier)
                    energy = (
                        busy_slots
                        * self.config.compute_energy_per_slot[device][resource])
                    if self._battery[device] + 1e-12 < energy:
                        continue
                    result.append(OperationDecision(
                        epoch=self.epoch, job_id=runtime.offer.job_id,
                        operation_id=operation, resource_id=resource,
                        arrival_sequence=runtime.offer.sequence,
                        execution_device=device,
                        absolute_deadline=runtime.offer.absolute_deadline,
                        busy_slots=busy_slots,
                        memory_demand=memory_demand))
        return tuple(result)

    def admit(self, offer: JobOffer) -> bool:
        """Admit one complete job at its arrival boundary, or reject atomically."""
        if self.closed:
            raise E4Error("environment is closed")
        if not self._initial_boundary_processed:
            # Public fixture admission is still a boundary-0 action.  Open the
            # slot first so it cannot bypass t=0 energy arrival.  advance_to()
            # marks the boundary processed before replaying tape offers, which
            # prevents their internal admit() calls from recursing here.
            self.advance_to(0)
        if offer.tick != self.time:
            raise ValueError("offer tick must equal the current decision boundary")
        if offer.origin_device >= self.config.n_devices:
            raise ValueError("offer origin is outside the configured topology")
        if offer.dag_id not in self.dags:
            raise ValueError("offer references an unknown DAG")
        if offer.job_id in self._offered_ids:
            raise ValueError("duplicate offered job ID")
        if offer.sequence in self._offer_sequence_by_id.values():
            raise ValueError("duplicate offered arrival sequence")
        self._offered_ids.add(offer.job_id)
        self._offer_sequence_by_id[offer.job_id] = offer.sequence
        live = self.accounting().pending
        if self.config.max_live_jobs is not None and live >= self.config.max_live_jobs:
            self._rejected_ids.add(offer.job_id)
            self.epoch += 1
            return False
        self._jobs[offer.job_id] = _JobRuntime(offer=offer)
        self.epoch += 1
        return True

    def place(self, decision: PlacementDecision) -> None:
        """Apply one exact placement; no stale or aggregate fallback is allowed."""
        if self.closed:
            self._invalid("environment is closed")
        if not isinstance(decision, PlacementDecision):
            self._invalid("place requires PlacementDecision")
        if decision.epoch != self.epoch or decision not in self.legal_placements():
            self._invalid("placement decision is stale or no longer legal")
        runtime = self._jobs[decision.job_id]
        if runtime.execution_device is not None:
            self._invalid("execution device was already selected")
        runtime.execution_device = decision.execution_device
        origin = runtime.offer.origin_device
        if decision.execution_device == origin:
            self._local_placements += 1
            runtime.phase = JobPhase.INPUT_DELIVERED
        else:
            self._remote_placements += 1
            if runtime.offer.input_bits == 0:
                runtime.phase = JobPhase.INPUT_DELIVERED
            else:
                runtime.phase = JobPhase.INPUT_QUEUED
                self._enqueue_transfer(
                    runtime, TransferKind.INPUT, origin,
                    decision.execution_device, runtime.offer.input_bits)
        self._structural_closure()
        self._activate_communications()
        self.epoch += 1
        self.assert_invariants()

    def start_operation(self, decision: OperationDecision) -> None:
        """Start the exact selected job operation on the exact resource."""
        if self.closed:
            self._invalid("environment is closed")
        if not isinstance(decision, OperationDecision):
            self._invalid("start_operation requires OperationDecision")
        if decision.epoch != self.epoch or decision not in self.legal_operations():
            self._invalid("operation decision is stale or no longer legal")
        runtime = self._jobs[decision.job_id]
        device = decision.execution_device
        resource = decision.resource_id
        key = (device, resource)
        energy = (decision.busy_slots *
                  self.config.compute_energy_per_slot[device][resource])
        reservation_id = self._acquire_reservation(
            "compute", key, decision.job_id, ((device, energy),),
            memory_allocation=(device, decision.memory_demand))
        self._remove_ready(runtime, decision.operation_id)
        runtime.running_operations.add(decision.operation_id)
        runtime.phase = JobPhase.RUNNING
        self._active_compute[key] = _ComputeService(
            job_id=decision.job_id, operation_id=decision.operation_id,
            device=device, resource_id=resource,
            reservation_id=reservation_id,
            finish_time=self.time + decision.busy_slots)
        # Starting one operation frees a bounded ready-queue slot.  Fill that
        # slot immediately from already-delivered or dependency-enabled work.
        self._structural_closure()
        self.epoch += 1
        self.assert_invariants()

    def apply(self, decision: PlacementDecision | OperationDecision) -> None:
        """Apply either public decision type."""
        if isinstance(decision, PlacementDecision):
            self.place(decision)
        elif isinstance(decision, OperationDecision):
            self.start_operation(decision)
        else:
            self._invalid("unsupported E4 decision type")

    def advance_to(
            self, target_time: int, *,
            accept_offers_at_target: bool = True) -> E4StateView:
        """Advance through integer boundaries using completion-first ordering.

        The keyword is false only for explicit horizon closeout.  In that case
        the target boundary completes service, closes structure, and sweeps
        deadlines without opening slot ``target``: it does not consume offers,
        harvest target-boundary energy, or acquire a new communication service.
        """
        if self.closed:
            raise E4Error("environment is closed")
        target = int(target_time)
        if target < self.time:
            raise ValueError("cannot move time backwards")
        if not self._initial_boundary_processed:
            # Set this before tape replay: _consume_tape_offers() calls the
            # public admission path, which must observe an already-open slot.
            self._initial_boundary_processed = True
            self._process_boundary(
                initial=True,
                accept_offers=(self.time < target or accept_offers_at_target))
        while self.time < target:
            self._record_occupancy_slot(self.time)
            self.time += 1
            self._process_boundary(
                initial=False,
                accept_offers=(self.time < target or accept_offers_at_target))
        self.assert_invariants()
        return self.view()

    def run_until(
            self, horizon: int, policy: Optional[Any] = None,
            max_decisions_per_boundary: int = 100000) -> AccountingSnapshot:
        """Run slots ``[current_time, horizon)`` and explicitly close at horizon.

        ``policy`` is an optional callable receiving this environment and
        returning a current legal decision or ``None``.  It is repeatedly
        queried at a boundary until it yields ``None``.
        """
        horizon = int(horizon)
        if horizon < self.time:
            raise ValueError("horizon precedes current time")
        if int(max_decisions_per_boundary) <= 0:
            raise ValueError("max_decisions_per_boundary must be positive")
        self.advance_to(
            self.time, accept_offers_at_target=(self.time < horizon))
        while self.time < horizon:
            if policy is not None:
                decisions = 0
                while True:
                    selected = policy(self)
                    if selected is None:
                        break
                    self.apply(selected)
                    decisions += 1
                    if decisions >= int(max_decisions_per_boundary):
                        raise E4Error("policy exceeded per-boundary decision limit")
            next_boundary = self.time + 1
            self.advance_to(
                next_boundary,
                accept_offers_at_target=(next_boundary < horizon))
        return self.close_horizon(horizon)

    def close_horizon(self, horizon: int) -> AccountingSnapshot:
        """Process boundary ``horizon``, retain pending jobs, and freeze the run."""
        horizon = int(horizon)
        if self.closed:
            if horizon != self.time:
                raise E4Error("environment already closed at another horizon")
            return self.accounting()
        self.advance_to(horizon, accept_offers_at_target=False)
        self.closed = True
        self.epoch += 1
        result = self.accounting()
        if not result.reconciled:
            raise InvariantError("horizon accounting does not reconcile")
        self.assert_invariants()
        return result

    def utilization(self, require_complete: bool = True) -> UtilizationReport:
        """Return fixed-window realized pressure; unavailable when disabled."""
        if self._occupancy is None:
            raise E4Error("measurement_slots is zero; occupancy tracking is disabled")
        return self._occupancy.report(require_complete=require_complete)

    def _invalid(self, message: str) -> None:
        self._invalid_actions += 1
        raise StaleActionError(message)

    def _process_boundary(self, initial: bool, accept_offers: bool) -> None:
        self._complete_services()
        self._structural_closure()
        self._sweep_deadlines()
        # Atomic cancellation can free bounded queues and reusable resources.
        self._structural_closure()
        if accept_offers:
            # Every opened slot boundary, including t=0, receives its frozen
            # energy arrival before offers and service acquisition.  Horizon
            # closeout passes accept_offers=False and therefore does not
            # harvest energy for a slot that will never open.
            self._harvest_energy()
            self._consume_tape_offers()
            self._activate_communications()
        self.epoch += 1

    def _consume_tape_offers(self) -> None:
        if self.tape is None:
            return
        offers = self.tape.offers
        if self._tape_cursor < len(offers) and offers[self._tape_cursor].tick < self.time:
            raise InvariantError("arrival tape cursor fell behind current time")
        while self._tape_cursor < len(offers):
            offer = offers[self._tape_cursor]
            if offer.tick != self.time:
                break
            self._tape_cursor += 1
            self.admit(offer)

    def _harvest_energy(self) -> None:
        arrivals = self.config.energy_arrival_per_slot or ()
        for device, value in enumerate(arrivals):
            self._battery[device] = min(
                self.config.battery_capacity[device], self._battery[device] + value)

    def _record_occupancy_slot(self, slot: int) -> None:
        if self._occupancy is None:
            return
        compute = np.zeros(
            (self.config.n_devices, self.config.n_resources), dtype=np.float64)
        links = np.zeros(
            (self.config.n_devices, self.config.n_devices), dtype=np.float64)
        for device, resource in self._active_compute:
            compute[device, resource] = 1.0
        for source, target in self._active_transfers:
            links[source, target] = 1.0
        memory = np.asarray(self.config.memory_capacity, dtype=np.float64) - np.asarray(
            self._memory_available, dtype=np.float64)
        self._occupancy.record(slot, compute, links, memory)

    def _next_queue_sequence(self) -> int:
        result = self._queue_sequence
        self._queue_sequence += 1
        return result

    def _enqueue_ready(self, runtime: _JobRuntime, operation: int) -> None:
        if runtime.execution_device is None:
            raise InvariantError("cannot enqueue operation before placement")
        device = runtime.execution_device
        if len(self._ready_queues[device]) >= self.config.ready_queue_capacity[device]:
            raise InvariantError("ready enqueue exceeded bounded capacity")
        if operation in runtime.ready_operations:
            raise InvariantError("operation is already ready")
        runtime.ready_operations.add(operation)
        self._ready_queues[device].append(
            (self._next_queue_sequence(), runtime.offer.job_id, operation))

    def _remove_ready(self, runtime: _JobRuntime, operation: int) -> None:
        if runtime.execution_device is None or operation not in runtime.ready_operations:
            raise InvariantError("selected operation is not ready")
        device = runtime.execution_device
        matches = [index for index, (_, job_id, candidate) in
                   enumerate(self._ready_queues[device])
                   if job_id == runtime.offer.job_id and candidate == operation]
        if len(matches) != 1:
            raise InvariantError("ready queue does not contain exactly one selected handle")
        self._ready_queues[device].pop(matches[0])
        runtime.ready_operations.remove(operation)

    def _enqueue_transfer(
            self, runtime: _JobRuntime, kind: TransferKind,
            source: int, target: int, bits: int) -> None:
        if source == target or bits <= 0:
            raise InvariantError("only positive remote transfers enter a link FIFO")
        rate = self.config.link_bits_per_slot[source][target]
        if rate <= 0.0 or (source, target) not in self._communication_queues:
            raise InvariantError("transfer requested on a nonexistent directed link")
        busy_slots = transfer_occupied_slots(
            bits, rate,
            (self.config.link_latency_slots or ())[source][target])
        if busy_slots <= 0:
            raise InvariantError("positive transfer must occupy at least one slot")
        request = _TransferRequest(
            sequence=self._next_queue_sequence(), kind=kind,
            job_id=runtime.offer.job_id, source=source, target=target,
            bits=int(bits), busy_slots=busy_slots)
        queue = self._communication_queues[(source, target)]
        if queue and request.sequence <= queue[-1].sequence:
            raise InvariantError("communication FIFO sequence is not increasing")
        queue.append(request)

    def _activate_communications(self) -> None:
        """Acquire each free directed channel for its FIFO head when affordable."""
        for link in sorted(self._communication_queues):
            if link in self._active_transfers:
                continue
            queue = self._communication_queues[link]
            while queue:
                head = queue[0]
                runtime = self._jobs.get(head.job_id)
                if runtime is None or not runtime.live_token:
                    queue.pop(0)
                    continue
                expected = (JobPhase.INPUT_QUEUED if head.kind == TransferKind.INPUT
                            else JobPhase.RESULT_QUEUED)
                if runtime.phase != expected:
                    raise InvariantError("queued transfer disagrees with job phase")
                source, target = link
                source_energy = (head.busy_slots *
                                 self.config.tx_energy_per_slot[source][target])
                target_energy = (head.busy_slots *
                                 (self.config.rx_energy_per_slot or ())[source][target])
                if self._battery[source] + 1e-12 < source_energy:
                    break
                if self._battery[target] + 1e-12 < target_energy:
                    break
                queue.pop(0)
                spend = [(source, source_energy)]
                if target == source:
                    spend[0] = (source, source_energy + target_energy)
                else:
                    spend.append((target, target_energy))
                reservation_id = self._acquire_reservation(
                    "link", link, head.job_id, tuple(spend))
                self._active_transfers[link] = _TransferService(
                    request=head, reservation_id=reservation_id,
                    finish_time=self.time + head.busy_slots)
                if head.kind == TransferKind.INPUT:
                    runtime.phase = JobPhase.INPUT_ACTIVE
                    self._input_transfers_started += 1
                else:
                    runtime.phase = JobPhase.RESULT_ACTIVE
                    self._result_transfers_started += 1
                break

    def _acquire_reservation(
            self, kind: str, resource_key: tuple[int, ...], job_id: str,
            spending: tuple[tuple[int, float], ...], *,
            memory_allocation: Optional[tuple[int, float]] = None) -> int:
        if kind == "compute" and resource_key in self._active_compute:
            raise InvariantError("compute resource is already reserved")
        if kind == "link" and resource_key in self._active_transfers:
            raise InvariantError("link resource is already reserved")
        combined: dict[int, float] = {}
        for device, value in spending:
            device = int(device)
            value = float(value)
            if not 0 <= device < self.config.n_devices:
                raise InvariantError("energy charge device is out of range")
            if not math.isfinite(value) or value < 0.0:
                raise InvariantError("energy charge must be finite and non-negative")
            combined[device] = combined.get(device, 0.0) + value
        for device, value in combined.items():
            if self._battery[device] + 1e-12 < value:
                raise InvariantError("reservation acquired without sufficient energy")
        normalized_memory: Optional[tuple[int, float]] = None
        if memory_allocation is not None:
            device, amount = memory_allocation
            device = int(device)
            amount = float(amount)
            if kind != "compute":
                raise InvariantError("only compute reservations may allocate memory")
            if len(resource_key) != 2 or resource_key[0] != device:
                raise InvariantError("memory allocation device disagrees with reservation")
            if not 0 <= device < self.config.n_devices:
                raise InvariantError("memory allocation device is out of range")
            if not math.isfinite(amount) or amount < 0.0:
                raise InvariantError("memory allocation must be finite and non-negative")
            if not capacity_allows(self._memory_available[device], amount):
                raise InvariantError("reservation acquired without sufficient memory")
            normalized_memory = (device, amount)

        # Energy and memory are committed only after every reusable and
        # consumable resource check above has succeeded.
        for device, value in combined.items():
            self._battery[device] -= value
            if abs(self._battery[device]) < 1e-12:
                self._battery[device] = 0.0
            self._spent_energy[device] += value
        if normalized_memory is not None:
            device, amount = normalized_memory
            self._memory_available[device] -= amount
            if abs(self._memory_available[device]) <= CAPACITY_ABS_TOLERANCE:
                self._memory_available[device] = 0.0
        reservation_id = self._reservation_sequence
        self._reservation_sequence += 1
        self._reservations[reservation_id] = _Reservation(
            reservation_id=reservation_id, kind=kind,
            resource_key=tuple(int(value) for value in resource_key),
            job_id=job_id, acquired_at=self.time,
            spent_energy=tuple(sorted(combined.items())),
            memory_allocation=normalized_memory)
        return reservation_id

    def _release_reservation(self, reservation_id: int) -> None:
        reservation = self._reservations.get(int(reservation_id))
        if reservation is None:
            raise InvariantError("unknown reservation release")
        restored_memory: Optional[tuple[int, float]] = None
        if reservation.memory_allocation is not None:
            device, amount = reservation.memory_allocation
            capacity = (self.config.memory_capacity or ())[device]
            restored = self._memory_available[device] + amount
            if not capacity_allows(capacity, restored):
                raise InvariantError("memory release exceeds configured capacity")
            restored_memory = (
                device,
                capacity if math.isclose(
                    restored, capacity, rel_tol=0.0,
                    abs_tol=CAPACITY_ABS_TOLERANCE) else restored,
            )
        event = {
            "released_at": self.time,
            "reservation": reservation.to_dict(),
        }
        digest = hashlib.sha256(
            bytes.fromhex(self._released_reservation_digest)
            + _canonical_json(event)).hexdigest()
        if restored_memory is not None:
            device, restored = restored_memory
            self._memory_available[device] = restored
        self._released_reservation_count += 1
        self._released_reservation_digest = digest
        self._reservations.pop(int(reservation_id))

    def _complete_services(self) -> None:
        transfer_links = sorted(
            (link for link, service in self._active_transfers.items()
             if service.finish_time <= self.time),
            key=lambda link: self._active_transfers[link].reservation_id)
        for link in transfer_links:
            service = self._active_transfers.pop(link)
            if service.finish_time != self.time:
                raise InvariantError("transfer completion boundary was skipped")
            self._release_reservation(service.reservation_id)
            runtime = self._jobs[service.request.job_id]
            if not runtime.live_token:
                raise InvariantError("terminal job retained an active transfer")
            if service.request.kind == TransferKind.INPUT:
                if runtime.phase != JobPhase.INPUT_ACTIVE:
                    raise InvariantError("input completion disagrees with phase")
                runtime.phase = JobPhase.INPUT_DELIVERED
            else:
                if runtime.phase != JobPhase.RESULT_ACTIVE:
                    raise InvariantError("result completion disagrees with phase")
                self._complete_job(runtime)

        compute_keys = sorted(
            (key for key, service in self._active_compute.items()
             if service.finish_time <= self.time),
            key=lambda key: self._active_compute[key].reservation_id)
        for key in compute_keys:
            service = self._active_compute.pop(key)
            if service.finish_time != self.time:
                raise InvariantError("compute completion boundary was skipped")
            self._release_reservation(service.reservation_id)
            runtime = self._jobs[service.job_id]
            if not runtime.live_token:
                raise InvariantError("terminal job retained active compute")
            if service.operation_id not in runtime.running_operations:
                raise InvariantError("compute completion lacks running operation")
            runtime.running_operations.remove(service.operation_id)
            runtime.completed_operations.add(service.operation_id)
            dag = self.dags[runtime.offer.dag_id]
            for successor in dag.successors[service.operation_id]:
                token = (service.operation_id, successor)
                if token in runtime.edge_tokens:
                    raise InvariantError("per-edge dependency token emitted twice")
                runtime.edge_tokens.add(token)
            if service.operation_id in dag.sinks:
                if service.operation_id in runtime.sink_tokens:
                    raise InvariantError("sink token emitted twice")
                runtime.sink_tokens.add(service.operation_id)
            runtime.phase = (JobPhase.RUNNING if runtime.running_operations
                             else JobPhase.READY)

    def _structural_closure(self) -> None:
        """Apply source expansion, dependency readiness, and sink aggregation."""
        changed = True
        while changed:
            changed = False
            for runtime in sorted(
                    self._jobs.values(), key=lambda item: item.offer.sequence):
                if not runtime.live_token or runtime.execution_device is None:
                    continue
                dag = self.dags[runtime.offer.dag_id]
                device = runtime.execution_device
                if runtime.phase == JobPhase.INPUT_DELIVERED and not runtime.source_expanded:
                    available = (self.config.ready_queue_capacity[device] -
                                 len(self._ready_queues[device]))
                    if available >= len(dag.sources):
                        for operation in dag.sources:
                            self._enqueue_ready(runtime, operation)
                        runtime.source_expanded = True
                        runtime.phase = JobPhase.READY
                        changed = True
                    continue
                if not runtime.source_expanded:
                    continue

                predecessors = dag.predecessors
                for operation in range(dag.n_operations):
                    if not predecessors[operation]:
                        continue
                    if (operation in runtime.ready_operations or
                            operation in runtime.running_operations or
                            operation in runtime.completed_operations):
                        continue
                    required = {(source, operation) for source in predecessors[operation]}
                    if not required.issubset(runtime.edge_tokens):
                        continue
                    if len(self._ready_queues[device]) >= self.config.ready_queue_capacity[device]:
                        continue
                    runtime.edge_tokens.difference_update(required)
                    self._enqueue_ready(runtime, operation)
                    runtime.phase = (JobPhase.RUNNING if runtime.running_operations
                                     else JobPhase.READY)
                    changed = True

                if (runtime.sink_gate and not runtime.result_created and
                        set(dag.sinks).issubset(runtime.sink_tokens)):
                    runtime.sink_tokens.difference_update(dag.sinks)
                    runtime.sink_gate = False
                    runtime.result_created = True
                    origin = runtime.offer.origin_device
                    if device == origin or runtime.offer.output_bits == 0:
                        self._complete_job(runtime)
                    else:
                        runtime.phase = JobPhase.RESULT_QUEUED
                        self._enqueue_transfer(
                            runtime, TransferKind.RESULT, device, origin,
                            runtime.offer.output_bits)
                    changed = True

    def _complete_job(self, runtime: _JobRuntime) -> None:
        job_id = runtime.offer.job_id
        if not runtime.live_token:
            raise InvariantError("job attempted a second terminal transition")
        if job_id in self._violated_ids or job_id in self._completed_ids:
            raise InvariantError("terminal ID sets are not disjoint")
        runtime.live_token = False
        runtime.phase = JobPhase.COMPLETED
        runtime.terminal_time = self.time
        runtime.terminal_reason = "result_delivered"
        self._completed_ids.add(job_id)
        self._cleanup_job_resources(runtime)

    def _violate_job(self, runtime: _JobRuntime, reason: str) -> None:
        job_id = runtime.offer.job_id
        if not runtime.live_token:
            raise InvariantError("job attempted a second terminal transition")
        if job_id in self._completed_ids or job_id in self._violated_ids:
            raise InvariantError("terminal ID sets are not disjoint")
        runtime.live_token = False
        runtime.phase = JobPhase.VIOLATED
        runtime.terminal_time = self.time
        runtime.terminal_reason = str(reason)
        self._violated_ids.add(job_id)
        self._cleanup_job_resources(runtime)

    def _cleanup_job_resources(self, runtime: _JobRuntime) -> None:
        job_id = runtime.offer.job_id
        for device in range(self.config.n_devices):
            self._ready_queues[device] = [
                entry for entry in self._ready_queues[device] if entry[1] != job_id]
        for link, queue in self._communication_queues.items():
            self._communication_queues[link] = [
                request for request in queue if request.job_id != job_id]
        transfer_services = sorted(
            list(self._active_transfers.items()),
            key=lambda item: item[1].reservation_id)
        for link, service in transfer_services:
            if service.request.job_id == job_id:
                self._active_transfers.pop(link)
                self._release_reservation(service.reservation_id)
        compute_services = sorted(
            list(self._active_compute.items()),
            key=lambda item: item[1].reservation_id)
        for key, service in compute_services:
            if service.job_id == job_id:
                self._active_compute.pop(key)
                self._release_reservation(service.reservation_id)
        runtime.ready_operations.clear()
        runtime.running_operations.clear()
        runtime.edge_tokens.clear()
        runtime.sink_tokens.clear()

    def _sweep_deadlines(self) -> None:
        expired = sorted(
            (runtime for runtime in self._jobs.values()
             if runtime.live_token and self.time >= runtime.offer.absolute_deadline),
            key=lambda item: item.offer.sequence)
        for runtime in expired:
            self._violate_job(runtime, "absolute_deadline")

    def assert_invariants(self) -> None:
        """Fail closed on identity, accounting, queue, or reservation corruption."""
        accounting = self.accounting()
        if not accounting.reconciled:
            raise InvariantError("logical-job accounting does not reconcile")
        if self._completed_ids & self._violated_ids:
            raise InvariantError("completed and violated ID sets overlap")
        if set(self._jobs) - self._offered_ids:
            raise InvariantError("admitted job was never offered")
        if self._rejected_ids & set(self._jobs):
            raise InvariantError("rejected job was also admitted")
        if self._offered_ids != set(self._jobs) | self._rejected_ids:
            raise InvariantError("offered IDs do not partition into admitted/rejected")
        if set(self._offer_sequence_by_id) != self._offered_ids:
            raise InvariantError("offer sequence ledger disagrees with offered IDs")
        if len(set(self._offer_sequence_by_id.values())) != len(self._offer_sequence_by_id):
            raise InvariantError("offered arrival sequences are not unique")

        ready_handles: set[tuple[str, int]] = set()
        for device, queue in enumerate(self._ready_queues):
            if len(queue) > self.config.ready_queue_capacity[device]:
                raise InvariantError("ready queue exceeds bounded capacity")
            sequences = [entry[0] for entry in queue]
            if len(sequences) != len(set(sequences)):
                raise InvariantError("ready queue sequences are not unique")
            for _, job_id, operation in queue:
                handle = (job_id, operation)
                if handle in ready_handles:
                    raise InvariantError("ready handle appears more than once")
                ready_handles.add(handle)
                runtime = self._jobs.get(job_id)
                if (runtime is None or runtime.execution_device != device or
                        operation not in runtime.ready_operations or not runtime.live_token):
                    raise InvariantError("ready queue disagrees with job state")
        expected_ready = {
            (runtime.offer.job_id, operation)
            for runtime in self._jobs.values()
            for operation in runtime.ready_operations
        }
        if ready_handles != expected_ready:
            raise InvariantError("job ready sets disagree with ready queues")

        active_reservations: set[int] = set()
        for key, service in self._active_compute.items():
            if key != (service.device, service.resource_id):
                raise InvariantError("compute resource key mismatch")
            if not (self.config.resource_available or ())[
                    service.device][service.resource_id]:
                raise InvariantError("active compute uses an unavailable resource")
            runtime = self._jobs.get(service.job_id)
            if runtime is None or service.operation_id not in runtime.running_operations:
                raise InvariantError("active compute disagrees with job state")
            reservation = self._reservations.get(service.reservation_id)
            if (reservation is None or reservation.kind != "compute" or
                    reservation.resource_key != key or
                    reservation.job_id != service.job_id):
                raise InvariantError("compute reservation metadata disagrees with service")
            expected_memory = effective_memory_demand(
                self.dags[runtime.offer.dag_id].memory_demand[
                    service.operation_id],
                runtime.offer.memory_multiplier)
            allocation = reservation.memory_allocation
            if (allocation is None or allocation[0] != service.device or
                    not math.isclose(
                        allocation[1], expected_memory,
                        rel_tol=0.0, abs_tol=CAPACITY_ABS_TOLERANCE)):
                raise InvariantError("compute reservation has incorrect memory allocation")
            active_reservations.add(service.reservation_id)
        for link, service in self._active_transfers.items():
            if link != (service.request.source, service.request.target):
                raise InvariantError("active transfer link mismatch")
            runtime = self._jobs.get(service.request.job_id)
            expected = (JobPhase.INPUT_ACTIVE if service.request.kind == TransferKind.INPUT
                        else JobPhase.RESULT_ACTIVE)
            if runtime is None or runtime.phase != expected:
                raise InvariantError("active transfer disagrees with job state")
            reservation = self._reservations.get(service.reservation_id)
            if (reservation is None or reservation.kind != "link" or
                    reservation.resource_key != link or
                    reservation.job_id != service.request.job_id or
                    reservation.memory_allocation is not None):
                raise InvariantError("link reservation metadata disagrees with service")
            active_reservations.add(service.reservation_id)
        if len(active_reservations) != len(self._active_compute) + len(self._active_transfers):
            raise InvariantError("one reservation backs multiple active services")
        if set(self._reservations) != active_reservations:
            raise InvariantError("reservation ledger disagrees with active resources")
        memory_reserved = [0.0 for _ in range(self.config.n_devices)]
        for reservation in self._reservations.values():
            if reservation.memory_allocation is None:
                if reservation.kind == "compute":
                    raise InvariantError("compute reservation lacks memory allocation")
                continue
            if reservation.kind != "compute":
                raise InvariantError("non-compute reservation allocated memory")
            device, amount = reservation.memory_allocation
            if not 0 <= device < self.config.n_devices:
                raise InvariantError("memory reservation device is out of range")
            if not math.isfinite(amount) or amount < 0.0:
                raise InvariantError("memory reservation amount is invalid")
            memory_reserved[device] += amount
        for device in range(self.config.n_devices):
            capacity = (self.config.memory_capacity or ())[device]
            available = self._memory_available[device]
            expected = capacity - memory_reserved[device]
            if (not capacity_allows(available, 0.0) or
                    not capacity_allows(capacity, available)):
                raise InvariantError("memory availability is outside capacity bounds")
            if not math.isclose(
                    available, expected, rel_tol=0.0,
                    abs_tol=CAPACITY_ABS_TOLERANCE):
                raise InvariantError("memory ledger does not conserve capacity")

        all_queue_sequences: list[int] = []
        for link, queue in self._communication_queues.items():
            sequences = [request.sequence for request in queue]
            if sequences != sorted(sequences) or len(sequences) != len(set(sequences)):
                raise InvariantError("communication FIFO is not sequence ordered")
            all_queue_sequences.extend(sequences)
            for request in queue:
                if (request.source, request.target) != link:
                    raise InvariantError("communication queue link mismatch")
                runtime = self._jobs.get(request.job_id)
                expected = (JobPhase.INPUT_QUEUED if request.kind == TransferKind.INPUT
                            else JobPhase.RESULT_QUEUED)
                if runtime is None or runtime.phase != expected:
                    raise InvariantError("queued transfer disagrees with job state")
        if len(all_queue_sequences) != len(set(all_queue_sequences)):
            raise InvariantError("communication queue sequences must be globally unique")

        for runtime in self._jobs.values():
            dag = self.dags[runtime.offer.dag_id]
            terminal = runtime.offer.job_id in self._completed_ids | self._violated_ids
            if terminal != (not runtime.live_token):
                raise InvariantError("live token disagrees with terminal accounting")
            if runtime.execution_device is not None:
                if runtime.execution_device not in self.feasible_execution_devices(
                        runtime.offer.origin_device, dag,
                        memory_multiplier=runtime.offer.memory_multiplier):
                    raise InvariantError("job placement is statically infeasible")
            if runtime.live_token:
                if (runtime.phase == JobPhase.UNPLACED) != (runtime.execution_device is None):
                    raise InvariantError("live placement state disagrees with job phase")
                if runtime.phase in {
                        JobPhase.READY, JobPhase.RUNNING,
                        JobPhase.RESULT_QUEUED, JobPhase.RESULT_ACTIVE} and not runtime.source_expanded:
                    raise InvariantError("execution phase precedes atomic source expansion")
                if runtime.phase in {JobPhase.RESULT_QUEUED, JobPhase.RESULT_ACTIVE}:
                    if not runtime.result_created or runtime.sink_gate:
                        raise InvariantError("result phase lacks consumed sink gate")
            if runtime.result_created and runtime.sink_gate:
                raise InvariantError("result exists while one-shot sink gate remains")
            if runtime.ready_operations & runtime.running_operations:
                raise InvariantError("operation is both ready and running")
            if runtime.ready_operations & runtime.completed_operations:
                raise InvariantError("operation is both ready and completed")
            if runtime.running_operations & runtime.completed_operations:
                raise InvariantError("operation is both running and completed")
            all_operations = (runtime.ready_operations | runtime.running_operations |
                              runtime.completed_operations | runtime.sink_tokens)
            if any(not 0 <= operation < dag.n_operations for operation in all_operations):
                raise InvariantError("job state contains an invalid operation index")
            if not runtime.edge_tokens.issubset(set(dag.edges)):
                raise InvariantError("job state contains a non-DAG dependency token")
        for device, value in enumerate(self._battery):
            if (not math.isfinite(value) or value < -1e-10 or
                    value > self.config.battery_capacity[device] + 1e-10):
                raise InvariantError("battery is outside finite capacity bounds")
        if self._reservations and self._reservation_sequence <= max(self._reservations):
            raise InvariantError("reservation sequence would reuse an identifier")
        if (self._released_reservation_count < 0 or
                self._reservation_sequence !=
                self._released_reservation_count + len(self._reservations)):
            raise InvariantError("compact reservation audit does not reconcile")
        if (len(self._released_reservation_digest) != 64 or
                self._released_reservation_digest.lower() !=
                self._released_reservation_digest):
            raise InvariantError("released-reservation digest is not canonical")
        try:
            int(self._released_reservation_digest, 16)
        except ValueError as exc:
            raise InvariantError(
                "released-reservation digest is not hexadecimal") from exc
        used_queue_sequences = [entry[0] for row in self._ready_queues for entry in row]
        used_queue_sequences.extend(
            request.sequence for row in self._communication_queues.values()
            for request in row)
        used_queue_sequences.extend(
            service.request.sequence for service in self._active_transfers.values())
        if used_queue_sequences and self._queue_sequence <= max(used_queue_sequences):
            raise InvariantError("queue sequence would reuse an identifier")
        if any(service.finish_time <= self.time
               for service in self._active_compute.values()):
            raise InvariantError("active compute has a non-future finish time")
        if any(service.finish_time <= self.time
               for service in self._active_transfers.values()):
            raise InvariantError("active transfer has a non-future finish time")
        if self._occupancy is not None:
            expected_last_slot = None if self.time == 0 else self.time - 1
            if self._occupancy.last_slot != expected_last_slot:
                raise InvariantError("occupancy slot ledger disagrees with time")
            measurement_end = (
                self.config.warmup_slots + self.config.measurement_slots)
            expected_recorded = max(
                0,
                min(self.time, measurement_end) - self.config.warmup_slots)
            if (self._occupancy.recorded_measurement_slots !=
                    expected_recorded):
                raise InvariantError(
                    "occupancy measurement count disagrees with time")

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-compatible exact continuation snapshot."""
        self.assert_invariants()
        jobs: list[dict[str, Any]] = []
        for runtime in sorted(self._jobs.values(), key=lambda item: item.offer.sequence):
            jobs.append({
                "offer": runtime.offer.to_dict(
                    include_profile=not runtime.offer.has_default_profile),
                "phase": runtime.phase.value,
                "execution_device": runtime.execution_device,
                "source_expanded": runtime.source_expanded,
                "ready_operations": sorted(runtime.ready_operations),
                "running_operations": sorted(runtime.running_operations),
                "completed_operations": sorted(runtime.completed_operations),
                "edge_tokens": [list(value) for value in sorted(runtime.edge_tokens)],
                "sink_tokens": sorted(runtime.sink_tokens),
                "sink_gate": runtime.sink_gate,
                "live_token": runtime.live_token,
                "result_created": runtime.result_created,
                "terminal_time": runtime.terminal_time,
                "terminal_reason": runtime.terminal_reason,
            })
        return {
            "format": E4_SNAPSHOT_FORMAT,
            "config_fingerprint": self._config_fingerprint,
            "device_profile": self.config.device_profile_payload(),
            "time": self.time,
            "epoch": self.epoch,
            "closed": self.closed,
            "initial_boundary_processed": self._initial_boundary_processed,
            "tape_cursor": self._tape_cursor,
            "queue_sequence": self._queue_sequence,
            "reservation_sequence": self._reservation_sequence,
            "jobs": jobs,
            "offered_ids": sorted(self._offered_ids),
            "offer_sequence_by_id": [
                [job_id, self._offer_sequence_by_id[job_id]]
                for job_id in sorted(self._offer_sequence_by_id)],
            "rejected_ids": sorted(self._rejected_ids),
            "completed_ids": sorted(self._completed_ids),
            "violated_ids": sorted(self._violated_ids),
            "ready_queues": [
                [[sequence, job_id, operation] for sequence, job_id, operation in row]
                for row in self._ready_queues],
            "communication_queues": [
                {"source": source, "target": target,
                 "requests": [request.to_dict() for request in queue]}
                for (source, target), queue in sorted(self._communication_queues.items())],
            "active_transfers": [
                {"source": source, "target": target,
                 "request": service.request.to_dict(),
                 "reservation_id": service.reservation_id,
                 "finish_time": service.finish_time}
                for (source, target), service in sorted(self._active_transfers.items())],
            "active_compute": [
                {"job_id": service.job_id,
                 "operation_id": service.operation_id,
                 "device": service.device, "resource_id": service.resource_id,
                 "reservation_id": service.reservation_id,
                 "finish_time": service.finish_time}
                for _, service in sorted(self._active_compute.items())],
            "reservations": [
                self._reservations[identifier].to_dict()
                for identifier in sorted(self._reservations)],
            "reservation_audit": {
                "format": RELEASE_AUDIT_FORMAT,
                "released_count": self._released_reservation_count,
                "rolling_sha256": self._released_reservation_digest,
            },
            "memory_available": list(self._memory_available),
            "battery": list(self._battery),
            "spent_energy": list(self._spent_energy),
            "counters": {
                "local_placements": self._local_placements,
                "remote_placements": self._remote_placements,
                "input_transfers_started": self._input_transfers_started,
                "result_transfers_started": self._result_transfers_started,
                "invalid_actions": self._invalid_actions,
            },
            "occupancy": None if self._occupancy is None else self._occupancy.snapshot(),
        }

    def restore(self, state: Mapping[str, Any]) -> E4StateView:
        """Restore an exact continuation snapshot for the same config/DAG/tape."""
        if state.get("format") != E4_SNAPSHOT_FORMAT:
            raise ValueError("unsupported E4 snapshot format")
        if state.get("config_fingerprint") != self._config_fingerprint:
            raise ValueError("snapshot config, DAG, or arrival tape mismatch")
        if state.get("device_profile") != self.config.device_profile_payload():
            raise ValueError("snapshot device profile mismatch")
        time = int(state["time"])
        epoch = int(state["epoch"])
        tape_cursor = int(state["tape_cursor"])
        queue_sequence = int(state["queue_sequence"])
        reservation_sequence = int(state["reservation_sequence"])
        if min(time, epoch, tape_cursor, queue_sequence, reservation_sequence) < 0:
            raise ValueError("snapshot counters must be non-negative")
        if self.tape is None:
            if tape_cursor != 0:
                raise ValueError("snapshot has a cursor without an arrival tape")
        elif tape_cursor > len(self.tape.offers):
            raise ValueError("snapshot tape cursor is out of range")

        jobs: dict[str, _JobRuntime] = {}
        for item in state["jobs"]:
            offer = JobOffer.from_dict(item["offer"])
            if offer.job_id in jobs:
                raise ValueError("snapshot contains duplicate job IDs")
            if offer.dag_id not in self.dags:
                raise ValueError("snapshot references unknown DAG")
            runtime = _JobRuntime(
                offer=offer, phase=JobPhase(item["phase"]),
                execution_device=(None if item["execution_device"] is None
                                  else int(item["execution_device"])),
                source_expanded=bool(item["source_expanded"]),
                ready_operations={int(value) for value in item["ready_operations"]},
                running_operations={int(value) for value in item["running_operations"]},
                completed_operations={int(value) for value in item["completed_operations"]},
                edge_tokens={tuple(int(value) for value in edge)
                             for edge in item["edge_tokens"]},
                sink_tokens={int(value) for value in item["sink_tokens"]},
                sink_gate=bool(item["sink_gate"]),
                live_token=bool(item["live_token"]),
                result_created=bool(item["result_created"]),
                terminal_time=(None if item["terminal_time"] is None
                               else int(item["terminal_time"])),
                terminal_reason=(None if item["terminal_reason"] is None
                                 else str(item["terminal_reason"])))
            jobs[offer.job_id] = runtime

        ready_queues = [[(int(entry[0]), _job_id(entry[1]), int(entry[2]))
                         for entry in row] for row in state["ready_queues"]]
        if len(ready_queues) != self.config.n_devices:
            raise ValueError("snapshot ready-queue device count mismatch")

        communication_queues = {key: [] for key in self._communication_queues}
        seen_link_rows: set[tuple[int, int]] = set()
        for item in state["communication_queues"]:
            key = (int(item["source"]), int(item["target"]))
            if key not in communication_queues or key in seen_link_rows:
                raise ValueError("snapshot communication-queue topology mismatch")
            seen_link_rows.add(key)
            communication_queues[key] = [
                _TransferRequest.from_dict(value) for value in item["requests"]]
        if seen_link_rows != set(communication_queues):
            raise ValueError("snapshot omits a directed communication queue")

        active_transfers: dict[tuple[int, int], _TransferService] = {}
        for item in state["active_transfers"]:
            key = (int(item["source"]), int(item["target"]))
            if key in active_transfers or key not in communication_queues:
                raise ValueError("snapshot has duplicate or unknown active link")
            request = _TransferRequest.from_dict(item["request"])
            active_transfers[key] = _TransferService(
                request=request, reservation_id=int(item["reservation_id"]),
                finish_time=int(item["finish_time"]))

        active_compute: dict[tuple[int, int], _ComputeService] = {}
        for item in state["active_compute"]:
            service = _ComputeService(
                job_id=_job_id(item["job_id"]),
                operation_id=int(item["operation_id"]), device=int(item["device"]),
                resource_id=int(item["resource_id"]),
                reservation_id=int(item["reservation_id"]),
                finish_time=int(item["finish_time"]))
            key = (service.device, service.resource_id)
            if key in active_compute:
                raise ValueError("snapshot double-books a compute resource")
            active_compute[key] = service

        reservations: dict[int, _Reservation] = {}
        for item in state["reservations"]:
            identifier = int(item["reservation_id"])
            if identifier in reservations:
                raise ValueError("snapshot contains duplicate reservations")
            memory_row = item.get("memory_allocation")
            memory_allocation = None
            if memory_row is not None:
                if len(memory_row) != 2:
                    raise ValueError("snapshot memory allocation must have two fields")
                memory_allocation = (int(memory_row[0]), float(memory_row[1]))
                device, amount = memory_allocation
                if (not 0 <= device < self.config.n_devices or
                        not math.isfinite(amount) or amount < 0.0):
                    raise ValueError("snapshot memory allocation is invalid")
            reservations[identifier] = _Reservation(
                reservation_id=identifier, kind=str(item["kind"]),
                resource_key=tuple(int(value) for value in item["resource_key"]),
                job_id=_job_id(item["job_id"]), acquired_at=int(item["acquired_at"]),
                spent_energy=tuple((int(row[0]), float(row[1]))
                                   for row in item["spent_energy"]),
                memory_allocation=memory_allocation)

        audit = state["reservation_audit"]
        if audit.get("format") != RELEASE_AUDIT_FORMAT:
            raise ValueError("unsupported released-reservation audit format")
        released_reservation_count = int(audit["released_count"])
        released_reservation_digest = str(audit["rolling_sha256"])
        if released_reservation_count < 0:
            raise ValueError("released-reservation count must be non-negative")
        if (len(released_reservation_digest) != 64 or
                released_reservation_digest.lower() != released_reservation_digest):
            raise ValueError("released-reservation digest is not canonical")
        try:
            int(released_reservation_digest, 16)
        except ValueError as exc:
            raise ValueError(
                "released-reservation digest is not hexadecimal") from exc

        memory_available = list(_float_vector(
            "memory_available", state["memory_available"],
            self.config.n_devices))
        for device, available in enumerate(memory_available):
            capacity = (self.config.memory_capacity or ())[device]
            if (not capacity_allows(available, 0.0) or
                    not capacity_allows(capacity, available)):
                raise ValueError("snapshot memory availability is outside capacity bounds")
        battery = list(_float_vector("battery", state["battery"], self.config.n_devices))
        spent_energy = list(_float_vector(
            "spent_energy", state["spent_energy"], self.config.n_devices))
        counters = state["counters"]
        counter_values = {
            name: int(counters[name]) for name in (
                "local_placements", "remote_placements",
                "input_transfers_started", "result_transfers_started",
                "invalid_actions")}
        if any(value < 0 for value in counter_values.values()):
            raise ValueError("snapshot metrics counters must be non-negative")

        offered_ids = {_job_id(value) for value in state["offered_ids"]}
        offer_sequence_by_id = {
            _job_id(row[0]): int(row[1]) for row in state["offer_sequence_by_id"]}
        if set(offer_sequence_by_id) != offered_ids:
            raise ValueError("snapshot offer sequence map disagrees with offered IDs")
        if len(set(offer_sequence_by_id.values())) != len(offer_sequence_by_id):
            raise ValueError("snapshot offered arrival sequences are not unique")
        rejected_ids = {_job_id(value) for value in state["rejected_ids"]}
        completed_ids = {_job_id(value) for value in state["completed_ids"]}
        violated_ids = {_job_id(value) for value in state["violated_ids"]}

        # Build and validate a complete candidate state first.  No field on the
        # live environment changes unless occupancy and all cross-ledger
        # invariants pass, so a tampered snapshot cannot partially restore.
        candidate = E4Environment(
            self.config,
            tuple(self.dags[name] for name in sorted(self.dags)),
            tape=self.tape)
        candidate.time = time
        candidate.epoch = epoch
        candidate.closed = bool(state["closed"])
        candidate._initial_boundary_processed = bool(
            state["initial_boundary_processed"])
        candidate._tape_cursor = tape_cursor
        candidate._queue_sequence = queue_sequence
        candidate._reservation_sequence = reservation_sequence
        candidate._jobs = jobs
        candidate._offered_ids = offered_ids
        candidate._offer_sequence_by_id = offer_sequence_by_id
        candidate._rejected_ids = rejected_ids
        candidate._completed_ids = completed_ids
        candidate._violated_ids = violated_ids
        candidate._ready_queues = ready_queues
        candidate._communication_queues = communication_queues
        candidate._active_transfers = active_transfers
        candidate._active_compute = active_compute
        candidate._reservations = reservations
        candidate._released_reservation_count = released_reservation_count
        candidate._released_reservation_digest = released_reservation_digest
        candidate._memory_available = memory_available
        candidate._battery = battery
        candidate._spent_energy = spent_energy
        candidate._local_placements = counter_values["local_placements"]
        candidate._remote_placements = counter_values["remote_placements"]
        candidate._input_transfers_started = counter_values[
            "input_transfers_started"]
        candidate._result_transfers_started = counter_values[
            "result_transfers_started"]
        candidate._invalid_actions = counter_values["invalid_actions"]
        occupancy_state = state.get("occupancy")
        if candidate._occupancy is None:
            if occupancy_state is not None:
                raise ValueError("snapshot has occupancy state but tracking is disabled")
        else:
            if occupancy_state is None:
                raise ValueError("snapshot omits enabled occupancy tracking")
            candidate._occupancy.restore(occupancy_state)
        candidate.assert_invariants()
        self.__dict__ = candidate.__dict__.copy()
        return self.view()
