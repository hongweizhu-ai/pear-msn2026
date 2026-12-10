"""Deterministic, mean-normalized E4 Job profile generation.

Profile sampling is deliberately independent from arrival generation.  A
profile is selected from the explicit profile seed and opaque Job ID, so
changing the panel cannot consume or perturb the Poisson/offer RNG streams.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any, Mapping, Sequence


E4_JOB_PROFILE_FORMAT = "e4-job-profile-panel-v1"
JOB_PROFILE_CLASSES = (
    "balanced",
    "cpu-preferred",
    "gpu-preferred",
    "memory-heavy",
)
DEFAULT_JOB_PROFILE_WEIGHTS = (0.25, 0.25, 0.25, 0.25)

_CPU_GPU_CONTRAST = 0.8
_MEMORY_CONTRAST = 0.6
_MEAN_TOLERANCE = 1e-12


def _positive_finite(name: str, value: Any) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def normalize_job_profile_weights(
        weights: Mapping[str, float] | Sequence[float] | None = None,
        ) -> tuple[float, ...]:
    """Return canonical positive weights in ``JOB_PROFILE_CLASSES`` order."""
    if weights is None:
        values = DEFAULT_JOB_PROFILE_WEIGHTS
    elif isinstance(weights, Mapping):
        if set(weights) != set(JOB_PROFILE_CLASSES):
            raise ValueError("job profile weights must name all canonical classes")
        values = tuple(weights[name] for name in JOB_PROFILE_CLASSES)
    else:
        values = tuple(weights)
        if len(values) != len(JOB_PROFILE_CLASSES):
            raise ValueError("job profile weights must have four entries")
    validated = tuple(
        _positive_finite(f"job profile weight {name}", value)
        for name, value in zip(JOB_PROFILE_CLASSES, values))
    total = math.fsum(validated)
    head = tuple(value / total for value in validated[:-1])
    tail = 1.0 - math.fsum(head)
    if tail <= 0.0:
        raise ValueError("job profile weights cannot be normalized safely")
    return head + (tail,)


@dataclass(frozen=True)
class JobProfile:
    """One resolved immutable Job class and its causal multipliers."""

    job_class: str
    cpu_work_multiplier: float
    gpu_work_multiplier: float
    memory_multiplier: float

    def __post_init__(self) -> None:
        job_class = str(self.job_class)
        if job_class not in JOB_PROFILE_CLASSES:
            raise ValueError(f"unknown E4 job class: {job_class!r}")
        cpu = _positive_finite("cpu_work_multiplier", self.cpu_work_multiplier)
        gpu = _positive_finite("gpu_work_multiplier", self.gpu_work_multiplier)
        memory = _positive_finite("memory_multiplier", self.memory_multiplier)
        if job_class == "balanced" and not math.isclose(
                cpu, gpu, rel_tol=0.0, abs_tol=_MEAN_TOLERANCE):
            raise ValueError("balanced Job profile must have equal CPU and GPU work")
        if job_class == "cpu-preferred" and not cpu < gpu:
            raise ValueError("cpu-preferred Job profile must favor CPU work")
        if job_class == "gpu-preferred" and not gpu < cpu:
            raise ValueError("gpu-preferred Job profile must favor GPU work")
        if job_class == "memory-heavy" and not memory > max(cpu, gpu):
            raise ValueError("memory-heavy Job profile must have the largest memory multiplier")
        object.__setattr__(self, "job_class", job_class)
        object.__setattr__(self, "cpu_work_multiplier", cpu)
        object.__setattr__(self, "gpu_work_multiplier", gpu)
        object.__setattr__(self, "memory_multiplier", memory)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_class": self.job_class,
            "cpu_work_multiplier": self.cpu_work_multiplier,
            "gpu_work_multiplier": self.gpu_work_multiplier,
            "memory_multiplier": self.memory_multiplier,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "JobProfile":
        names = {
            "job_class", "cpu_work_multiplier", "gpu_work_multiplier",
            "memory_multiplier",
        }
        if set(value) != names:
            raise ValueError("Job profile fields do not match the canonical schema")
        return cls(**{name: value[name] for name in names})


@dataclass(frozen=True)
class JobProfilePanel:
    """Four-class panel with a mean multiplier of one in every dimension."""

    weights: tuple[float, ...]
    profiles: tuple[JobProfile, ...]

    def __post_init__(self) -> None:
        weights = normalize_job_profile_weights(self.weights)
        profiles = tuple(self.profiles)
        if tuple(profile.job_class for profile in profiles) != JOB_PROFILE_CLASSES:
            raise ValueError("Job profile panel must use canonical class order")
        for field_name in (
                "cpu_work_multiplier", "gpu_work_multiplier", "memory_multiplier"):
            mean = math.fsum(
                weight * getattr(profile, field_name)
                for weight, profile in zip(weights, profiles))
            if not math.isclose(mean, 1.0, rel_tol=0.0, abs_tol=_MEAN_TOLERANCE):
                raise ValueError(f"Job profile panel {field_name} mean must equal 1")
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "profiles", profiles)

    def profile_for_class(self, job_class: str) -> JobProfile:
        try:
            index = JOB_PROFILE_CLASSES.index(str(job_class))
        except ValueError as exc:
            raise ValueError(f"unknown E4 job class: {job_class!r}") from exc
        return self.profiles[index]

    def draw(self, job_id: str, seed: int) -> JobProfile:
        """Draw one profile without sharing mutable RNG state between Jobs."""
        seed = int(seed)
        if seed < 0:
            raise ValueError("job profile seed must be non-negative")
        identifier = str(job_id)
        try:
            encoded = identifier.encode("ascii")
        except UnicodeEncodeError as exc:
            raise ValueError("job_id must be ASCII") from exc
        if len(encoded) != 64:
            raise ValueError("job_id must contain 64 ASCII hexadecimal bytes")
        try:
            int(identifier, 16)
        except ValueError as exc:
            raise ValueError("job_id must be hexadecimal") from exc
        if identifier.lower() != identifier:
            raise ValueError("job_id must use lowercase hexadecimal")
        digest = hashlib.sha256(
            E4_JOB_PROFILE_FORMAT.encode("ascii") + b"\0"
            + str(seed).encode("ascii") + b"\0" + encoded).digest()
        sample = int.from_bytes(digest[:8], "big") / float(1 << 64)
        cumulative = 0.0
        for weight, profile in zip(self.weights[:-1], self.profiles[:-1]):
            cumulative += weight
            if sample < cumulative:
                return profile
        return self.profiles[-1]

    def generate(self, job_ids: Sequence[str], seed: int) -> tuple[JobProfile, ...]:
        return tuple(self.draw(job_id, seed) for job_id in job_ids)

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": E4_JOB_PROFILE_FORMAT,
            "classes": list(JOB_PROFILE_CLASSES),
            "weights": list(self.weights),
            "profiles": [profile.to_dict() for profile in self.profiles],
        }


def build_job_profile_panel(
        weights: Mapping[str, float] | Sequence[float] | None = None,
        ) -> JobProfilePanel:
    """Build the canonical four-class panel for a configured Job mixture."""
    normalized = normalize_job_profile_weights(weights)
    _, cpu_weight, gpu_weight, memory_weight = normalized

    accelerator_mass = cpu_weight + gpu_weight
    cpu_preferred_cpu = 1.0 - _CPU_GPU_CONTRAST * gpu_weight / accelerator_mass
    gpu_preferred_cpu = 1.0 + _CPU_GPU_CONTRAST * cpu_weight / accelerator_mass
    cpu_preferred_gpu = 1.0 + _CPU_GPU_CONTRAST * gpu_weight / accelerator_mass
    gpu_preferred_gpu = 1.0 - _CPU_GPU_CONTRAST * cpu_weight / accelerator_mass

    nonbalanced_mass = cpu_weight + gpu_weight + memory_weight
    light_memory = 1.0 - _MEMORY_CONTRAST * memory_weight / nonbalanced_mass
    heavy_memory = (
        1.0 + _MEMORY_CONTRAST * (cpu_weight + gpu_weight) / nonbalanced_mass)

    profiles = (
        JobProfile("balanced", 1.0, 1.0, 1.0),
        JobProfile(
            "cpu-preferred", cpu_preferred_cpu, cpu_preferred_gpu,
            light_memory),
        JobProfile(
            "gpu-preferred", gpu_preferred_cpu, gpu_preferred_gpu,
            light_memory),
        JobProfile("memory-heavy", 1.0, 1.0, heavy_memory),
    )
    return JobProfilePanel(normalized, profiles)


DEFAULT_JOB_PROFILE_PANEL = build_job_profile_panel()


def generate_job_profiles(
        job_ids: Sequence[str], seed: int,
        weights: Mapping[str, float] | Sequence[float] | None = None,
        ) -> tuple[JobProfile, ...]:
    """Generate resolved profiles in input Job order from an independent seed."""
    return build_job_profile_panel(weights).generate(job_ids, seed)
