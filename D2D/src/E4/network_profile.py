"""Frozen directed-network profiles for the E4 whole-Job environment.

The runtime owns no stochastic network process.  A profile is sampled once
from an explicit seed, persisted, and then reused unchanged by every policy.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np


E4_NETWORK_PROFILE_FORMAT = "e4-network-profile-v1"
E4_NETWORK_PROFILE_GENERATOR = "e4-seeded-directed-links-v1"


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _float_matrix(
        name: str, value: Sequence[Sequence[float]],
        size: Optional[int] = None) -> tuple[tuple[float, ...], ...]:
    rows = tuple(tuple(float(item) for item in row) for row in value)
    dimension = len(rows) if size is None else int(size)
    if dimension <= 0 or len(rows) != dimension:
        raise ValueError(f"{name} must be a non-empty square matrix")
    if any(len(row) != dimension for row in rows):
        raise ValueError(f"{name} must have shape [D,D]")
    if any(not math.isfinite(item) or item < 0.0
           for row in rows for item in row):
        raise ValueError(f"{name} must be finite and non-negative")
    return rows


def normalize_link_latency_slots(
        value: Optional[Sequence[Sequence[int]]],
        n_devices: int) -> tuple[tuple[int, ...], ...]:
    """Normalize an optional non-negative integer latency matrix."""

    devices = int(n_devices)
    if devices <= 0:
        raise ValueError("n_devices must be positive")
    if value is None:
        return tuple(tuple(0 for _ in range(devices))
                     for _ in range(devices))
    rows = tuple(tuple(row) for row in value)
    if len(rows) != devices or any(len(row) != devices for row in rows):
        raise ValueError("link_latency_slots must have shape [D,D]")
    result: list[tuple[int, ...]] = []
    for row in rows:
        normalized: list[int] = []
        for item in row:
            if isinstance(item, (bool, np.bool_)) or int(item) != item:
                raise ValueError("link_latency_slots must contain integers")
            latency = int(item)
            if latency < 0:
                raise ValueError("link_latency_slots must be non-negative")
            normalized.append(latency)
        result.append(tuple(normalized))
    return tuple(result)


def transfer_occupied_slots(
        payload_bits: int, link_bits_per_slot: float,
        link_latency_slots: int = 0) -> int:
    """Return the exact occupied interval for one nonlocal payload transfer."""

    bits = int(payload_bits)
    if (isinstance(payload_bits, (bool, np.bool_))
            or bits != payload_bits or bits < 0):
        raise ValueError("payload_bits must be a non-negative integer")
    latency = int(link_latency_slots)
    if (isinstance(link_latency_slots, (bool, np.bool_))
            or latency != link_latency_slots or latency < 0):
        raise ValueError("link_latency_slots must be a non-negative integer")
    if bits == 0:
        return 0
    rate = float(link_bits_per_slot)
    if not math.isfinite(rate) or rate <= 0.0:
        raise ValueError("a positive payload requires a positive finite link rate")
    return latency + int(math.ceil(bits / rate))


@dataclass(frozen=True)
class E4NetworkProfileGeneration:
    """Provenance for one sampled immutable network profile."""

    method: str
    seed: int
    link_capacity_log_std: float
    energy_log_std: float
    latency_choices: tuple[int, ...]
    control_mean_link_capacity: float

    def __post_init__(self) -> None:
        if str(self.method) != E4_NETWORK_PROFILE_GENERATOR:
            raise ValueError("unsupported E4 network-profile generator")
        seed = int(self.seed)
        if (isinstance(self.seed, (bool, np.bool_))
                or seed != self.seed or seed < 0):
            raise ValueError("network profile seed must be non-negative")
        capacity_std = float(self.link_capacity_log_std)
        energy_std = float(self.energy_log_std)
        if (not math.isfinite(capacity_std) or capacity_std < 0.0
                or not math.isfinite(energy_std) or energy_std < 0.0):
            raise ValueError("network profile log standard deviations are invalid")
        raw_choices = tuple(self.latency_choices)
        if any(isinstance(value, (bool, np.bool_)) or int(value) != value
               for value in raw_choices):
            raise ValueError("latency_choices must contain integers")
        choices = tuple(int(value) for value in raw_choices)
        if (not choices or len(set(choices)) != len(choices)
                or tuple(sorted(choices)) != choices
                or any(value < 0 for value in choices)):
            raise ValueError(
                "latency_choices must be sorted unique non-negative integers")
        mean_capacity = float(self.control_mean_link_capacity)
        if not math.isfinite(mean_capacity) or mean_capacity < 0.0:
            raise ValueError("control mean link capacity must be finite and non-negative")
        object.__setattr__(self, "method", E4_NETWORK_PROFILE_GENERATOR)
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "link_capacity_log_std", capacity_std)
        object.__setattr__(self, "energy_log_std", energy_std)
        object.__setattr__(self, "latency_choices", choices)
        object.__setattr__(self, "control_mean_link_capacity", mean_capacity)

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "seed": self.seed,
            "link_capacity_log_std": self.link_capacity_log_std,
            "energy_log_std": self.energy_log_std,
            "latency_choices": list(self.latency_choices),
            "control_mean_link_capacity": self.control_mean_link_capacity,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "E4NetworkProfileGeneration":
        return cls(
            method=value["method"],
            seed=value["seed"],
            link_capacity_log_std=value["link_capacity_log_std"],
            energy_log_std=value["energy_log_std"],
            latency_choices=tuple(value["latency_choices"]),
            control_mean_link_capacity=value["control_mean_link_capacity"],
        )


@dataclass(frozen=True)
class E4NetworkProfile:
    """Immutable per-directed-link bandwidth, latency, and energy values."""

    link_bits_per_slot: tuple[tuple[float, ...], ...]
    tx_energy_per_slot: tuple[tuple[float, ...], ...]
    rx_energy_per_slot: tuple[tuple[float, ...], ...]
    link_latency_slots: Optional[tuple[tuple[int, ...], ...]] = None
    generation: Optional[E4NetworkProfileGeneration] = None

    def __post_init__(self) -> None:
        rates = _float_matrix("link_bits_per_slot", self.link_bits_per_slot)
        devices = len(rates)
        tx = _float_matrix(
            "tx_energy_per_slot", self.tx_energy_per_slot, devices)
        rx = _float_matrix(
            "rx_energy_per_slot", self.rx_energy_per_slot, devices)
        latency = normalize_link_latency_slots(
            self.link_latency_slots, devices)
        for device in range(devices):
            if (rates[device][device] != 0.0
                    or tx[device][device] != 0.0
                    or rx[device][device] != 0.0
                    or latency[device][device] != 0):
                raise ValueError("local network-profile diagonals must be zero")
        if any(
                rates[source][target] == 0.0
                and latency[source][target] != 0
                for source in range(devices)
                for target in range(devices)):
            raise ValueError("nonexistent links cannot carry link latency")
        generation = self.generation
        if generation is not None:
            positive = [
                rates[source][target]
                for source in range(devices)
                for target in range(devices)
                if rates[source][target] > 0.0
            ]
            observed_mean = (
                math.fsum(positive) / len(positive) if positive else 0.0)
            if not math.isclose(
                    observed_mean, generation.control_mean_link_capacity,
                    rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(
                    "sampled link capacity does not preserve the control mean")
        object.__setattr__(self, "link_bits_per_slot", rates)
        object.__setattr__(self, "tx_energy_per_slot", tx)
        object.__setattr__(self, "rx_energy_per_slot", rx)
        object.__setattr__(self, "link_latency_slots", latency)

    @property
    def n_devices(self) -> int:
        return len(self.link_bits_per_slot)

    @property
    def topology(self) -> tuple[tuple[bool, ...], ...]:
        return tuple(tuple(
            source != target and self.link_bits_per_slot[source][target] > 0.0
            for target in range(self.n_devices))
            for source in range(self.n_devices))

    @property
    def mean_link_capacity(self) -> float:
        positive = [
            self.link_bits_per_slot[source][target]
            for source in range(self.n_devices)
            for target in range(self.n_devices)
            if self.link_bits_per_slot[source][target] > 0.0
        ]
        return math.fsum(positive) / len(positive) if positive else 0.0

    def config_kwargs(self) -> dict[str, Any]:
        """Return the four E4Config network fields owned by this profile."""

        return {
            "link_bits_per_slot": self.link_bits_per_slot,
            "tx_energy_per_slot": self.tx_energy_per_slot,
            "rx_energy_per_slot": self.rx_energy_per_slot,
            "link_latency_slots": self.link_latency_slots,
        }

    @classmethod
    def from_config(cls, config: Any) -> "E4NetworkProfile":
        """Freeze the normalized network fields of an existing E4Config."""

        return cls(
            link_bits_per_slot=config.link_bits_per_slot,
            tx_energy_per_slot=config.tx_energy_per_slot,
            rx_energy_per_slot=config.rx_energy_per_slot,
            link_latency_slots=getattr(config, "link_latency_slots", None),
        )

    def semantic_payload(self) -> dict[str, Any]:
        return {
            "format": E4_NETWORK_PROFILE_FORMAT,
            "types": {
                "link_bits_per_slot": "float64[D,D]",
                "tx_energy_per_slot": "float64[D,D]",
                "rx_energy_per_slot": "float64[D,D]",
                "link_latency_slots": "int64[D,D]",
            },
            "n_devices": self.n_devices,
            "link_bits_per_slot": [list(row) for row in self.link_bits_per_slot],
            "tx_energy_per_slot": [list(row) for row in self.tx_energy_per_slot],
            "rx_energy_per_slot": [list(row) for row in self.rx_energy_per_slot],
            "link_latency_slots": [list(row) for row in self.link_latency_slots],
            "generation": (
                None if self.generation is None else self.generation.to_dict()),
        }

    @property
    def semantic_sha256(self) -> str:
        return hashlib.sha256(_canonical_bytes(self.semantic_payload())).hexdigest()

    def save(self, path: str | os.PathLike[str]) -> None:
        """Atomically persist one profile and its semantic digest as JSON."""

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = self.semantic_payload()
        payload["semantic_sha256"] = self.semantic_sha256
        temporary = destination.with_name(
            f".{destination.name}.tmp-{os.getpid()}")
        try:
            with temporary.open("w", encoding="ascii", newline="\n") as handle:
                json.dump(
                    payload, handle, sort_keys=True, indent=2,
                    ensure_ascii=True, allow_nan=False)
                handle.write("\n")
            os.replace(temporary, destination)
        finally:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "E4NetworkProfile":
        with Path(path).open("r", encoding="ascii") as handle:
            payload = json.load(handle)
        if payload.get("format") != E4_NETWORK_PROFILE_FORMAT:
            raise ValueError("unsupported E4 network-profile format")
        expected = str(payload.pop("semantic_sha256"))
        generation_value = payload["generation"]
        profile = cls(
            link_bits_per_slot=tuple(
                tuple(row) for row in payload["link_bits_per_slot"]),
            tx_energy_per_slot=tuple(
                tuple(row) for row in payload["tx_energy_per_slot"]),
            rx_energy_per_slot=tuple(
                tuple(row) for row in payload["rx_energy_per_slot"]),
            link_latency_slots=tuple(
                tuple(row) for row in payload["link_latency_slots"]),
            generation=(
                None if generation_value is None
                else E4NetworkProfileGeneration.from_dict(generation_value)),
        )
        if profile.semantic_payload() != payload:
            raise ValueError("persisted E4 network-profile payload is not canonical")
        if profile.semantic_sha256 != expected:
            raise ValueError("persisted E4 network-profile digest does not match")
        return profile


def _sample_energy_matrix(
        base: tuple[tuple[float, ...], ...],
        topology: tuple[tuple[bool, ...], ...],
        rng: np.random.Generator,
        log_std: float) -> tuple[tuple[float, ...], ...]:
    result = [
        [0.0 for _ in row]
        for row in base]
    for source, row in enumerate(topology):
        for target, present in enumerate(row):
            if not present:
                continue
            value = base[source][target]
            if value > 0.0 and log_std > 0.0:
                multiplier = math.exp(
                    log_std * float(rng.normal())
                    - 0.5 * log_std * log_std)
                value *= multiplier
            result[source][target] = value
    return tuple(tuple(row) for row in result)


def generate_seeded_network_profile(
        base: E4NetworkProfile | Any, *, seed: int,
        link_capacity_log_std: float = 0.35,
        energy_log_std: float = 0.20,
        latency_choices: Sequence[int] = (0, 1, 2, 3),
        ) -> E4NetworkProfile:
    """Sample independent directed-link values once and preserve mean capacity."""

    control = (
        base if isinstance(base, E4NetworkProfile)
        else E4NetworkProfile.from_config(base))
    seed_value = int(seed)
    if (isinstance(seed, (bool, np.bool_))
            or seed_value != seed or seed_value < 0):
        raise ValueError("network profile seed must be non-negative")
    capacity_std = float(link_capacity_log_std)
    energy_std = float(energy_log_std)
    if (not math.isfinite(capacity_std) or capacity_std < 0.0
            or not math.isfinite(energy_std) or energy_std < 0.0):
        raise ValueError("network profile log standard deviations are invalid")
    choices = tuple(sorted({int(value) for value in latency_choices}))
    if not choices or any(value < 0 for value in choices):
        raise ValueError("latency_choices must contain non-negative integers")
    if any(isinstance(value, (bool, np.bool_)) or int(value) != value
           for value in latency_choices):
        raise ValueError("latency_choices must contain integers")

    rate_seed, tx_seed, rx_seed, latency_seed = np.random.SeedSequence(
        seed_value).spawn(4)
    rate_rng = np.random.default_rng(rate_seed)
    tx_rng = np.random.default_rng(tx_seed)
    rx_rng = np.random.default_rng(rx_seed)
    latency_rng = np.random.default_rng(latency_seed)
    topology = control.topology
    positive_links = [
        (source, target)
        for source in range(control.n_devices)
        for target in range(control.n_devices)
        if topology[source][target]
    ]

    sampled_rates = [list(row) for row in control.link_bits_per_slot]
    if capacity_std > 0.0 and positive_links:
        raw_values: list[float] = []
        for source, target in positive_links:
            multiplier = math.exp(
                capacity_std * float(rate_rng.normal())
                - 0.5 * capacity_std * capacity_std)
            raw_values.append(
                control.link_bits_per_slot[source][target] * multiplier)
        target_sum = math.fsum(
            control.link_bits_per_slot[source][target]
            for source, target in positive_links)
        raw_sum = math.fsum(raw_values)
        if not math.isfinite(raw_sum) or raw_sum <= 0.0:
            raise ValueError("sampled link capacities are not finite and positive")
        scaled = [value * target_sum / raw_sum for value in raw_values]
        scaled[-1] += target_sum - math.fsum(scaled)
        if any(not math.isfinite(value) or value <= 0.0 for value in scaled):
            raise ValueError("normalized link capacities are not finite and positive")
        for (source, target), value in zip(positive_links, scaled):
            sampled_rates[source][target] = value

    sampled_latency = [
        [0 for _ in range(control.n_devices)]
        for _ in range(control.n_devices)]
    for source, target in positive_links:
        sampled_latency[source][target] = int(latency_rng.choice(choices))

    generation = E4NetworkProfileGeneration(
        method=E4_NETWORK_PROFILE_GENERATOR,
        seed=seed_value,
        link_capacity_log_std=capacity_std,
        energy_log_std=energy_std,
        latency_choices=choices,
        control_mean_link_capacity=control.mean_link_capacity,
    )
    return E4NetworkProfile(
        link_bits_per_slot=tuple(tuple(row) for row in sampled_rates),
        tx_energy_per_slot=_sample_energy_matrix(
            control.tx_energy_per_slot, topology, tx_rng, energy_std),
        rx_energy_per_slot=_sample_energy_matrix(
            control.rx_energy_per_slot, topology, rx_rng, energy_std),
        link_latency_slots=tuple(tuple(row) for row in sampled_latency),
        generation=generation,
    )


__all__ = [
    "E4_NETWORK_PROFILE_FORMAT",
    "E4_NETWORK_PROFILE_GENERATOR",
    "E4NetworkProfile",
    "E4NetworkProfileGeneration",
    "generate_seeded_network_profile",
    "normalize_link_latency_slots",
    "transfer_occupied_slots",
]
