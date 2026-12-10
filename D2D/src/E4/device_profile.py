"""Frozen device-side heterogeneity profiles for the E4 runtime."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .model import E4Config


E4_DEVICE_PROFILE_FORMAT = "e4-device-profile-v1"


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False).encode("ascii")


def _ascii_label(name: str, value: Any) -> str:
    result = str(value)
    try:
        encoded = result.encode("ascii")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{name} must be ASCII") from exc
    if not encoded or len(encoded) > 64:
        raise ValueError(f"{name} must contain 1..64 ASCII bytes")
    return result


def _positive_matrix(
        name: str, value: Sequence[Sequence[float]], rows: int | None = None,
        columns: int | None = None) -> tuple[tuple[float, ...], ...]:
    result = tuple(tuple(float(item) for item in row) for row in value)
    if not result or not result[0]:
        raise ValueError(f"{name} must be a non-empty matrix")
    expected_rows = len(result) if rows is None else int(rows)
    expected_columns = len(result[0]) if columns is None else int(columns)
    if len(result) != expected_rows or any(
            len(row) != expected_columns for row in result):
        raise ValueError(
            f"{name} must have shape [{expected_rows},{expected_columns}]")
    if any(not math.isfinite(item) or item <= 0.0
           for row in result for item in row):
        raise ValueError(f"{name} must be finite and positive")
    return result


def _nonnegative_matrix(
        name: str, value: Sequence[Sequence[float]], rows: int,
        columns: int) -> tuple[tuple[float, ...], ...]:
    result = tuple(tuple(float(item) for item in row) for row in value)
    if len(result) != rows or any(len(row) != columns for row in result):
        raise ValueError(f"{name} must have shape [{rows},{columns}]")
    if any(not math.isfinite(item) or item < 0.0
           for row in result for item in row):
        raise ValueError(f"{name} must be finite and non-negative")
    return result


def _positive_vector(
        name: str, value: Sequence[float], length: int) -> tuple[float, ...]:
    result = tuple(float(item) for item in value)
    if len(result) != length or any(
            not math.isfinite(item) or item <= 0.0 for item in result):
        raise ValueError(f"{name} must contain {length} finite positive values")
    return result


def _nonnegative_vector(
        name: str, value: Sequence[float], length: int) -> tuple[float, ...]:
    result = tuple(float(item) for item in value)
    if len(result) != length or any(
            not math.isfinite(item) or item < 0.0 for item in result):
        raise ValueError(
            f"{name} must contain {length} finite non-negative values")
    return result


def _resource_types(resources: int) -> tuple[str, ...]:
    result = []
    for resource in range(int(resources)):
        if resource == 0:
            result.append("CPU")
        elif resource == 1:
            result.append("GPU")
        else:
            result.append(f"resource-{resource}")
    return tuple(result)


@dataclass(frozen=True)
class E4DeviceProfile:
    """Immutable device compute, memory, and energy profile artifact."""

    seed: int
    resource_types: tuple[str, ...]
    compute_rate: tuple[tuple[float, ...], ...]
    resource_available: tuple[tuple[bool, ...], ...]
    compute_energy_per_slot: tuple[tuple[float, ...], ...]
    memory_capacity: tuple[float, ...]
    memory_bandwidth: tuple[float, ...] | None
    initial_energy: tuple[float, ...]
    battery_capacity: tuple[float, ...]
    energy_arrival_per_slot: tuple[float, ...]

    def __post_init__(self) -> None:
        seed = int(self.seed)
        if seed < 0:
            raise ValueError("device profile seed must be non-negative")
        rates = _positive_matrix("compute_rate", self.compute_rate)
        devices = len(rates)
        resources = len(rates[0])
        availability = tuple(tuple(value for value in row)
                             for row in self.resource_available)
        if len(availability) != devices or any(
                len(row) != resources for row in availability):
            raise ValueError(
                f"resource_available must have shape [{devices},{resources}]")
        if any(type(value) is not bool for row in availability for value in row):
            raise ValueError("resource_available values must be bool")
        if any(not any(row) for row in availability):
            raise ValueError("every device requires one available compute resource")
        if any(not any(row[resource] for row in availability)
               for resource in range(resources)):
            raise ValueError("every resource type requires one available device")
        energy = _nonnegative_matrix(
            "compute_energy_per_slot", self.compute_energy_per_slot,
            devices, resources)
        memory_capacity = _positive_vector(
            "memory_capacity", self.memory_capacity, devices)
        memory_bandwidth = (
            None if self.memory_bandwidth is None else
            _positive_vector(
                "memory_bandwidth", self.memory_bandwidth, devices))
        battery_capacity = _positive_vector(
            "battery_capacity", self.battery_capacity, devices)
        initial_energy = _nonnegative_vector(
            "initial_energy", self.initial_energy, devices)
        if any(initial_energy[index] > battery_capacity[index]
               for index in range(devices)):
            raise ValueError("initial_energy exceeds battery_capacity")
        arrivals = _nonnegative_vector(
            "energy_arrival_per_slot", self.energy_arrival_per_slot, devices)
        resource_types = tuple(
            _ascii_label(f"resource_types[{index}]", value)
            for index, value in enumerate(self.resource_types))
        if len(resource_types) != resources or len(set(resource_types)) != resources:
            raise ValueError("resource_types must uniquely label every resource")
        expected = _resource_types(resources)
        if resource_types[:min(2, resources)] != expected[:min(2, resources)]:
            raise ValueError("resource 0/1 metadata must be CPU/GPU")
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "resource_types", resource_types)
        object.__setattr__(self, "compute_rate", rates)
        object.__setattr__(self, "resource_available", availability)
        object.__setattr__(self, "compute_energy_per_slot", energy)
        object.__setattr__(self, "memory_capacity", memory_capacity)
        object.__setattr__(self, "memory_bandwidth", memory_bandwidth)
        object.__setattr__(self, "initial_energy", initial_energy)
        object.__setattr__(self, "battery_capacity", battery_capacity)
        object.__setattr__(self, "energy_arrival_per_slot", arrivals)

    @property
    def n_devices(self) -> int:
        return len(self.compute_rate)

    @property
    def n_resources(self) -> int:
        return len(self.compute_rate[0])

    def _semantic_payload(self) -> dict[str, Any]:
        return {
            "format": E4_DEVICE_PROFILE_FORMAT,
            "seed": self.seed,
            "resource_types": list(self.resource_types),
            "compute_rate": [list(row) for row in self.compute_rate],
            "resource_available": [
                list(row) for row in self.resource_available],
            "compute_energy_per_slot": [
                list(row) for row in self.compute_energy_per_slot],
            "memory_capacity": list(self.memory_capacity),
            "memory_bandwidth": (
                None if self.memory_bandwidth is None
                else list(self.memory_bandwidth)),
            "initial_energy": list(self.initial_energy),
            "battery_capacity": list(self.battery_capacity),
            "energy_arrival_per_slot": list(self.energy_arrival_per_slot),
            "normalization": {
                "compute_capacity": (
                    "mean(compute_rate[:,h] * resource_available[:,h])"),
                "resource_0": "CPU",
                "resource_1": "GPU",
            },
        }

    @property
    def semantic_sha256(self) -> str:
        return hashlib.sha256(
            _canonical_bytes(self._semantic_payload())).hexdigest()

    def payload(self) -> dict[str, Any]:
        return {
            **self._semantic_payload(),
            "semantic_sha256": self.semantic_sha256,
        }

    def save(self, path: str | os.PathLike[str]) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
                mode="w", encoding="ascii", dir=target.parent,
                prefix=f".{target.name}.", suffix=".tmp",
                delete=False) as handle:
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
    def from_payload(cls, value: Mapping[str, Any]) -> "E4DeviceProfile":
        if value.get("format") != E4_DEVICE_PROFILE_FORMAT:
            raise ValueError("unsupported E4 device profile format")
        result = cls(**{name: value[name] for name in (
            "seed", "resource_types", "compute_rate", "resource_available",
            "compute_energy_per_slot", "memory_capacity", "memory_bandwidth",
            "initial_energy", "battery_capacity", "energy_arrival_per_slot")})
        if value.get("semantic_sha256") != result.semantic_sha256:
            raise ValueError("device profile semantic SHA256 mismatch")
        return result

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "E4DeviceProfile":
        with Path(path).open("r", encoding="ascii") as handle:
            return cls.from_payload(json.load(handle))


def _normalized_positive(
        rng: np.random.Generator, count: int, mean: float,
        spread: float) -> np.ndarray:
    mean = float(mean)
    spread = float(spread)
    if not math.isfinite(mean) or mean <= 0.0:
        raise ValueError("declared positive mean must be finite and positive")
    if not math.isfinite(spread) or spread < 0.0:
        raise ValueError("spread must be finite and non-negative")
    raw = np.exp(rng.normal(0.0, spread, size=int(count)))
    return raw * (mean / float(np.mean(raw)))


def _mean_vector(
        name: str, value: float | Sequence[float],
        length: int, *, positive: bool) -> tuple[float, ...]:
    if isinstance(value, (int, float, np.integer, np.floating)):
        result = tuple(float(value) for _ in range(length))
    else:
        result = tuple(float(item) for item in value)
    if len(result) != length:
        raise ValueError(f"{name} must contain {length} values")
    if any(not math.isfinite(item) or (item <= 0.0 if positive else item < 0.0)
           for item in result):
        qualifier = "positive" if positive else "non-negative"
        raise ValueError(f"{name} must contain finite {qualifier} values")
    return result


def generate_seeded_device_profile(
        *, n_devices: int, n_resources: int, seed: int,
        compute_rate_mean: float | Sequence[float] = 1.0,
        resource_availability_probability: float | Sequence[float] | None = None,
        compute_energy_per_slot_mean: float | Sequence[float] = 1.0,
        memory_capacity_mean: float = 1.0,
        memory_bandwidth_mean: float = 1.0,
        battery_capacity_mean: float = 1_000.0,
        initial_energy_fraction: float = 1.0,
        energy_arrival_per_slot_mean: float = 0.0,
        spread: float = 0.25,
) -> E4DeviceProfile:
    """Generate one deterministic profile with normalized effective capacity."""

    devices = int(n_devices)
    resources = int(n_resources)
    seed = int(seed)
    if devices <= 0 or resources <= 0 or seed < 0:
        raise ValueError("device/resource counts must be positive and seed non-negative")
    rate_means = _mean_vector(
        "compute_rate_mean", compute_rate_mean, resources, positive=True)
    energy_means = _mean_vector(
        "compute_energy_per_slot_mean", compute_energy_per_slot_mean,
        resources, positive=False)
    if resource_availability_probability is None:
        resource_availability_probability = tuple(
            1.0 if resource == 0 else 0.8
            for resource in range(resources))
    probabilities = _mean_vector(
        "resource_availability_probability",
        resource_availability_probability, resources, positive=False)
    if any(value > 1.0 for value in probabilities):
        raise ValueError("resource availability probabilities must be in [0, 1]")
    initial_fraction = float(initial_energy_fraction)
    if (not math.isfinite(initial_fraction)
            or not 0.0 <= initial_fraction <= 1.0):
        raise ValueError("initial_energy_fraction must be in [0, 1]")
    arrival_mean = float(energy_arrival_per_slot_mean)
    if not math.isfinite(arrival_mean) or arrival_mean < 0.0:
        raise ValueError(
            "energy_arrival_per_slot_mean must be finite and non-negative")

    rng = np.random.default_rng(np.random.SeedSequence(seed))
    availability = rng.random((devices, resources)) < np.asarray(probabilities)
    for device in range(devices):
        if not bool(np.any(availability[device])):
            availability[device, device % resources] = True
    for resource in range(resources):
        if not bool(np.any(availability[:, resource])):
            availability[resource % devices, resource] = True

    rates = np.zeros((devices, resources), dtype=np.float64)
    energy = np.zeros((devices, resources), dtype=np.float64)
    for resource in range(resources):
        raw_rates = _normalized_positive(rng, devices, 1.0, spread)
        effective = raw_rates * availability[:, resource]
        rates[:, resource] = (
            raw_rates * (rate_means[resource] * devices / float(sum(effective))))
        if energy_means[resource] == 0.0:
            energy[:, resource] = 0.0
        else:
            energy[:, resource] = _normalized_positive(
                rng, devices, energy_means[resource], spread)

    memory_capacity = _normalized_positive(
        rng, devices, float(memory_capacity_mean), spread)
    memory_bandwidth = _normalized_positive(
        rng, devices, float(memory_bandwidth_mean), spread)
    battery_capacity = _normalized_positive(
        rng, devices, float(battery_capacity_mean), spread)
    initial_energy = battery_capacity * initial_fraction
    energy_arrival = (
        np.zeros(devices, dtype=np.float64)
        if arrival_mean == 0.0 else
        _normalized_positive(rng, devices, arrival_mean, spread))
    return E4DeviceProfile(
        seed=seed,
        resource_types=_resource_types(resources),
        compute_rate=tuple(tuple(float(value) for value in row) for row in rates),
        resource_available=tuple(
            tuple(bool(value) for value in row) for row in availability),
        compute_energy_per_slot=tuple(
            tuple(float(value) for value in row) for row in energy),
        memory_capacity=tuple(float(value) for value in memory_capacity),
        memory_bandwidth=tuple(float(value) for value in memory_bandwidth),
        initial_energy=tuple(float(value) for value in initial_energy),
        battery_capacity=tuple(float(value) for value in battery_capacity),
        energy_arrival_per_slot=tuple(float(value) for value in energy_arrival),
    )


def generate_seeded_device_profile_from_config(
        config: "E4Config", *, seed: int,
        resource_availability_probability: (
            float | Sequence[float] | None) = None,
        memory_bandwidth_mean: float | None = None,
        spread: float = 0.25,
) -> E4DeviceProfile:
    """Generate a profile around the effective/physical means of an E4Config."""

    devices = int(config.n_devices)
    resources = int(config.n_resources)
    rate_means = tuple(
        sum(
            (config.compute_rate or ())[device][resource]
            * float((config.resource_available or ())[device][resource])
            for device in range(devices)) / devices
        for resource in range(resources))
    if any(value <= 0.0 for value in rate_means):
        raise ValueError(
            "config requires positive effective capacity for every resource")
    energy_means = tuple(
        sum(config.compute_energy_per_slot[device][resource]
            for device in range(devices)) / devices
        for resource in range(resources))
    memory_mean = sum(config.memory_capacity or ()) / devices
    bandwidth_mean = (
        (sum(config.memory_bandwidth) / devices
         if config.memory_bandwidth is not None else memory_mean)
        if memory_bandwidth_mean is None
        else float(memory_bandwidth_mean))
    battery_mean = sum(config.battery_capacity) / devices
    initial_fraction = (
        sum(config.initial_energy) / sum(config.battery_capacity))
    arrivals = config.energy_arrival_per_slot or tuple(0.0 for _ in range(devices))
    return generate_seeded_device_profile(
        n_devices=devices,
        n_resources=resources,
        seed=int(seed),
        compute_rate_mean=rate_means,
        resource_availability_probability=resource_availability_probability,
        compute_energy_per_slot_mean=energy_means,
        memory_capacity_mean=memory_mean,
        memory_bandwidth_mean=bandwidth_mean,
        battery_capacity_mean=battery_mean,
        initial_energy_fraction=initial_fraction,
        energy_arrival_per_slot_mean=sum(arrivals) / devices,
        spread=float(spread),
    )


def apply_device_profile(
        config: "E4Config", profile: E4DeviceProfile) -> "E4Config":
    """Return a config with one frozen device profile applied exactly once."""

    if (profile.n_devices != config.n_devices
            or profile.n_resources != config.n_resources):
        raise ValueError("device profile shape does not match E4Config")
    return replace(
        config,
        initial_energy=profile.initial_energy,
        battery_capacity=profile.battery_capacity,
        compute_energy_per_slot=profile.compute_energy_per_slot,
        memory_capacity=profile.memory_capacity,
        energy_arrival_per_slot=profile.energy_arrival_per_slot,
        compute_rate=profile.compute_rate,
        resource_available=profile.resource_available,
        memory_bandwidth=profile.memory_bandwidth,
        resource_types=profile.resource_types,
    )


__all__ = [
    "E4_DEVICE_PROFILE_FORMAT",
    "E4DeviceProfile",
    "apply_device_profile",
    "generate_seeded_device_profile",
    "generate_seeded_device_profile_from_config",
]
