"""Reference-capacity and realized-load utilities for the E4 environment.

The reference program is deliberately policy independent.  It normalizes the
offered complete-job rate, while :class:`FixedWindowOccupancy` measures what a
particular policy actually occupied during a frozen evaluation window.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import linprog


REFERENCE_LOAD_FORMAT = "e4-reference-load-v3"
OCCUPANCY_FORMAT = "e4-fixed-window-occupancy-v3"
CAPACITY_ABS_TOLERANCE = 1e-10


class ReferenceLoadError(ValueError):
    """Raised when a reference-capacity problem is invalid or degenerate."""


class UnboundedReferenceCapacityError(ReferenceLoadError):
    """Raised when zero-work routes make nominal capacity unbounded."""


def capacity_allows(available: float, demand: float) -> bool:
    """Return whether a finite non-negative capacity can serve a demand."""
    available = float(available)
    demand = float(demand)
    return (
        math.isfinite(available)
        and math.isfinite(demand)
        and available >= -CAPACITY_ABS_TOLERANCE
        and demand >= 0.0
        and available + CAPACITY_ABS_TOLERANCE >= demand
    )


def _capacity_arrays_allow(capacity: np.ndarray, demand: np.ndarray) -> bool:
    return all(
        capacity_allows(available, requested)
        for available, requested in zip(capacity.flat, demand.flat))


def _canonical_json(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False).encode("ascii")


def _finite_array(name: str, value: Any, ndim: int) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != ndim:
        raise ReferenceLoadError(f"{name} must have {ndim} dimensions")
    if not np.isfinite(result).all() or np.any(result < 0.0):
        raise ReferenceLoadError(f"{name} must be finite and non-negative")
    return result


@dataclass(frozen=True)
class ReferenceLoadResult:
    """Solution of the frozen policy-independent reference LP."""

    lambda_ref: float
    flows: tuple[tuple[float, ...], ...]
    semantic_sha256: str
    solver_status: int
    solver_message: str

    def __post_init__(self) -> None:
        value = float(self.lambda_ref)
        if not math.isfinite(value) or value <= 0.0:
            raise ReferenceLoadError("Lambda_ref must be positive and finite")
        rows = tuple(tuple(float(item) for item in row) for row in self.flows)
        if not rows or any(len(row) != len(rows) for row in rows):
            raise ReferenceLoadError("reference flows must be a non-empty square matrix")
        if any(not math.isfinite(item) or item < 0.0
               for row in rows for item in row):
            raise ReferenceLoadError("reference flows must be finite and non-negative")
        digest = str(self.semantic_sha256)
        if len(digest) != 64:
            raise ReferenceLoadError("semantic_sha256 must contain 64 hex characters")
        try:
            int(digest, 16)
        except ValueError as exc:
            raise ReferenceLoadError("semantic_sha256 must be hexadecimal") from exc
        object.__setattr__(self, "lambda_ref", value)
        object.__setattr__(self, "flows", rows)
        object.__setattr__(self, "semantic_sha256", digest.lower())
        object.__setattr__(self, "solver_status", int(self.solver_status))
        object.__setattr__(self, "solver_message", str(self.solver_message))

    def lambda_i(self, eta: float, origin_shares: Sequence[float]) -> tuple[float, ...]:
        """Return per-origin arrival rates for a dimensionless load ``eta``."""
        eta = float(eta)
        shares = tuple(float(value) for value in origin_shares)
        if not math.isfinite(eta) or eta < 0.0:
            raise ReferenceLoadError("eta must be finite and non-negative")
        if not math.isfinite(self.lambda_ref) or self.lambda_ref <= 0.0:
            raise ReferenceLoadError("Lambda_ref must be positive and finite")
        if len(shares) != len(self.flows):
            raise ReferenceLoadError("origin_shares length does not match flows")
        if any(not math.isfinite(value) or value < 0.0 for value in shares):
            raise ReferenceLoadError("origin_shares must be finite and non-negative")
        if not math.isclose(sum(shares), 1.0, rel_tol=0.0, abs_tol=1e-10):
            raise ReferenceLoadError("origin_shares must sum to one")
        return tuple(value * eta * self.lambda_ref for value in shares)


@dataclass(frozen=True)
class ReferenceLoadProblem:
    """Frozen mean-demand inputs for the E4 reference-capacity LP.

    ``compute_busy_slots[i, j, h]`` is the mean number of occupied type-``h``
    compute slots for a job offered at ``i`` and placed at ``j``.
    ``memory_time[i, j]`` is the mean integrated occupancy of the one shared
    memory pool on execution device ``j`` for that whole job.
    ``input_busy_slots[i, j]`` occupies directed pool ``i -> j`` and
    ``output_busy_slots[i, j]`` occupies ``j -> i``.  Entries outside
    ``feasible_devices[i]`` are ignored.  The MVP uses unit capacities, but the
    explicit capacity arrays keep dimensional checks visible.
    """

    origin_shares: tuple[float, ...]
    feasible_devices: tuple[tuple[int, ...], ...]
    compute_busy_slots: Any
    input_busy_slots: Any
    output_busy_slots: Any
    compute_capacity: Any
    link_capacity: Any
    memory_time: Any = None
    memory_capacity: Any = None

    def __post_init__(self) -> None:
        shares = tuple(float(value) for value in self.origin_shares)
        n_devices = len(shares)
        if n_devices == 0:
            raise ReferenceLoadError("at least one origin is required")
        if any(not math.isfinite(value) or value < 0.0 for value in shares):
            raise ReferenceLoadError("origin_shares must be finite and non-negative")
        if not math.isclose(sum(shares), 1.0, rel_tol=0.0, abs_tol=1e-10):
            raise ReferenceLoadError("origin_shares must sum to one")

        feasible: list[tuple[int, ...]] = []
        if len(self.feasible_devices) != n_devices:
            raise ReferenceLoadError("feasible_devices must have one row per origin")
        for origin, row in enumerate(self.feasible_devices):
            normalized = tuple(sorted({int(device) for device in row}))
            if not normalized:
                raise ReferenceLoadError("each origin needs a feasible execution device")
            if normalized[0] < 0 or normalized[-1] >= n_devices:
                raise ReferenceLoadError("feasible device index is out of range")
            feasible.append(normalized)

        compute = _finite_array("compute_busy_slots", self.compute_busy_slots, 3)
        input_busy = _finite_array("input_busy_slots", self.input_busy_slots, 2)
        output_busy = _finite_array("output_busy_slots", self.output_busy_slots, 2)
        compute_capacity = _finite_array("compute_capacity", self.compute_capacity, 2)
        link_capacity = _finite_array("link_capacity", self.link_capacity, 2)
        memory_time_value = self.memory_time
        if memory_time_value is None:
            memory_time_value = np.zeros((n_devices, n_devices), dtype=np.float64)
        memory_time = _finite_array("memory_time", memory_time_value, 2)
        memory_capacity_value = self.memory_capacity
        if memory_capacity_value is None:
            memory_capacity_value = np.ones(n_devices, dtype=np.float64)
        memory_capacity = _finite_array(
            "memory_capacity", memory_capacity_value, 1)
        if compute.shape[:2] != (n_devices, n_devices):
            raise ReferenceLoadError("compute_busy_slots must have shape [D,D,H]")
        if input_busy.shape != (n_devices, n_devices):
            raise ReferenceLoadError("input_busy_slots must have shape [D,D]")
        if output_busy.shape != (n_devices, n_devices):
            raise ReferenceLoadError("output_busy_slots must have shape [D,D]")
        if compute_capacity.shape != (n_devices, compute.shape[2]):
            raise ReferenceLoadError("compute_capacity must have shape [D,H]")
        if memory_time.shape != (n_devices, n_devices):
            raise ReferenceLoadError("memory_time must have shape [D,D]")
        if memory_capacity.shape != (n_devices,):
            raise ReferenceLoadError("memory_capacity must have shape [D]")
        if link_capacity.shape != (n_devices, n_devices):
            raise ReferenceLoadError("link_capacity must have shape [D,D]")
        if np.any(np.sum(compute_capacity > 0.0, axis=1) == 0):
            raise ReferenceLoadError(
                "every device requires one positive compute capacity")
        if np.any(memory_capacity <= 0.0):
            raise ReferenceLoadError("memory capacities must be positive")
        if np.any(np.diag(link_capacity) != 0.0):
            raise ReferenceLoadError("local placement must not use a link pool")

        for origin, devices in enumerate(feasible):
            if input_busy[origin, origin] != 0.0 or output_busy[origin, origin] != 0.0:
                raise ReferenceLoadError("local transfer demand must be zero")
            for device in devices:
                if device == origin:
                    continue
                if link_capacity[origin, device] <= 0.0:
                    raise ReferenceLoadError("remote placement lacks input link capacity")
                if link_capacity[device, origin] <= 0.0:
                    raise ReferenceLoadError("remote placement lacks return link capacity")
        for origin, devices in enumerate(feasible):
            for device in devices:
                for resource in range(compute.shape[2]):
                    if (compute_capacity[device, resource] == 0.0
                            and compute[origin, device, resource] > 0.0):
                        raise ReferenceLoadError(
                            "compute demand uses a zero-capacity device resource")

        for array in (
                compute, input_busy, output_busy, compute_capacity,
                link_capacity, memory_time, memory_capacity):
            array.setflags(write=False)
        object.__setattr__(self, "origin_shares", shares)
        object.__setattr__(self, "feasible_devices", tuple(feasible))
        object.__setattr__(self, "compute_busy_slots", compute)
        object.__setattr__(self, "input_busy_slots", input_busy)
        object.__setattr__(self, "output_busy_slots", output_busy)
        object.__setattr__(self, "compute_capacity", compute_capacity)
        object.__setattr__(self, "link_capacity", link_capacity)
        object.__setattr__(self, "memory_time", memory_time)
        object.__setattr__(self, "memory_capacity", memory_capacity)

    @property
    def n_devices(self) -> int:
        return len(self.origin_shares)

    @property
    def n_resources(self) -> int:
        return int(self.compute_busy_slots.shape[2])

    def semantic_payload(self) -> dict[str, Any]:
        """Return the typed canonical problem representation."""
        return {
            "format": REFERENCE_LOAD_FORMAT,
            "types": {
                "origin_shares": "float64[D]",
                "compute_busy_slots": "float64[D,D,H]",
                "input_busy_slots": "float64[D,D]",
                "output_busy_slots": "float64[D,D]",
                "compute_capacity": "float64[D,H]",
                "link_capacity": "float64[D,D]",
                "memory_time": "float64[D,D]",
                "memory_capacity": "float64[D]",
            },
            "origin_shares": list(self.origin_shares),
            "feasible_devices": [list(row) for row in self.feasible_devices],
            "compute_busy_slots": self.compute_busy_slots.tolist(),
            "input_busy_slots": self.input_busy_slots.tolist(),
            "output_busy_slots": self.output_busy_slots.tolist(),
            "compute_capacity": self.compute_capacity.tolist(),
            "link_capacity": self.link_capacity.tolist(),
            "memory_time": self.memory_time.tolist(),
            "memory_capacity": self.memory_capacity.tolist(),
        }

    def semantic_sha256(self) -> str:
        return hashlib.sha256(_canonical_json(self.semantic_payload())).hexdigest()

    def solve(self) -> ReferenceLoadResult:
        """Solve the reference LP and reject zero, non-finite, or unbounded capacity."""
        variables = [
            (origin, device)
            for origin, devices in enumerate(self.feasible_devices)
            for device in devices
        ]
        n_variables = len(variables)
        objective = -np.ones(n_variables, dtype=np.float64)
        inequalities: list[np.ndarray] = []
        upper_bounds: list[float] = []

        for device in range(self.n_devices):
            for resource in range(self.n_resources):
                row = np.zeros(n_variables, dtype=np.float64)
                for index, (origin, target) in enumerate(variables):
                    if target == device:
                        row[index] = self.compute_busy_slots[origin, target, resource]
                inequalities.append(row)
                upper_bounds.append(float(self.compute_capacity[device, resource]))

            memory_row = np.zeros(n_variables, dtype=np.float64)
            for index, (origin, target) in enumerate(variables):
                if target == device:
                    memory_row[index] = self.memory_time[origin, target]
            inequalities.append(memory_row)
            upper_bounds.append(float(self.memory_capacity[device]))

        for source in range(self.n_devices):
            for target in range(self.n_devices):
                capacity = float(self.link_capacity[source, target])
                if source == target or capacity <= 0.0:
                    continue
                row = np.zeros(n_variables, dtype=np.float64)
                for index, (origin, device) in enumerate(variables):
                    if origin == source and device == target:
                        row[index] += self.input_busy_slots[origin, device]
                    if origin == target and device == source:
                        row[index] += self.output_busy_slots[origin, device]
                inequalities.append(row)
                upper_bounds.append(capacity)

        equalities = np.zeros((self.n_devices, n_variables), dtype=np.float64)
        for origin in range(self.n_devices):
            for index, (flow_origin, _) in enumerate(variables):
                if flow_origin == origin:
                    equalities[origin, index] += 1.0
                equalities[origin, index] -= self.origin_shares[origin]

        result = linprog(
            objective,
            A_ub=np.vstack(inequalities) if inequalities else None,
            b_ub=np.asarray(upper_bounds, dtype=np.float64) if inequalities else None,
            A_eq=equalities,
            b_eq=np.zeros(self.n_devices, dtype=np.float64),
            bounds=[(0.0, None)] * n_variables,
            method="highs",
        )
        if result.status == 3:
            raise UnboundedReferenceCapacityError(
                "reference capacity is unbounded; check zero-work placement routes")
        if not result.success:
            raise ReferenceLoadError(
                f"reference LP failed with status {result.status}: {result.message}")
        lambda_ref = float(-result.fun)
        if not math.isfinite(lambda_ref) or lambda_ref <= 0.0:
            raise ReferenceLoadError("Lambda_ref must be positive and finite")

        flows = np.zeros((self.n_devices, self.n_devices), dtype=np.float64)
        for value, (origin, device) in zip(result.x, variables):
            flows[origin, device] = max(0.0, float(value))
        return ReferenceLoadResult(
            lambda_ref=lambda_ref,
            flows=tuple(tuple(float(value) for value in row) for row in flows),
            semantic_sha256=self.semantic_sha256(),
            solver_status=int(result.status),
            solver_message=str(result.message),
        )


@dataclass(frozen=True)
class UtilizationReport:
    """Realized utilization over one complete fixed measurement window."""

    warmup_slots: int
    measurement_slots: int
    recorded_measurement_slots: int
    compute: tuple[tuple[float, ...], ...]
    memory: tuple[float, ...]
    links: tuple[tuple[int, int, float], ...]
    rho_compute: float
    rho_memory: float
    rho_link: float
    rho_sys: float


class FixedWindowOccupancy:
    """Accumulate occupied units with fixed warmup and denominator semantics."""

    def __init__(
            self, warmup_slots: int, measurement_slots: int,
            compute_capacity: Any, link_capacity: Any,
            memory_capacity: Any = None) -> None:
        self.warmup_slots = int(warmup_slots)
        self.measurement_slots = int(measurement_slots)
        if self.warmup_slots < 0 or self.measurement_slots <= 0:
            raise ValueError("warmup must be non-negative and measurement positive")
        self.compute_capacity = _finite_array(
            "compute_capacity", compute_capacity, 2).copy()
        self.link_capacity = _finite_array("link_capacity", link_capacity, 2).copy()
        if memory_capacity is None:
            memory_capacity = np.ones(self.compute_capacity.shape[0], dtype=np.float64)
        self.memory_capacity = _finite_array(
            "memory_capacity", memory_capacity, 1).copy()
        if np.any(self.compute_capacity <= 0.0):
            raise ValueError("compute capacities must be positive")
        if (self.memory_capacity.shape != (self.compute_capacity.shape[0],) or
                np.any(self.memory_capacity <= 0.0)):
            raise ValueError("memory capacities must be positive with shape [D]")
        if self.link_capacity.shape[0] != self.link_capacity.shape[1]:
            raise ValueError("link_capacity must be square")
        if self.compute_capacity.shape[0] != self.link_capacity.shape[0]:
            raise ValueError("compute and link device counts differ")
        if np.any(np.diag(self.link_capacity) != 0.0):
            raise ValueError("diagonal link capacity must be zero")
        self.compute_total = np.zeros_like(self.compute_capacity)
        self.memory_total = np.zeros_like(self.memory_capacity)
        self.link_total = np.zeros_like(self.link_capacity)
        self.recorded_measurement_slots = 0
        self.last_slot: int | None = None

    def record(
            self, slot: int, compute_occupied: Any, link_occupied: Any,
            memory_occupied: Any = None) -> None:
        """Record occupancy for half-open interval ``[slot, slot + 1)`` once."""
        slot = int(slot)
        if slot < 0:
            raise ValueError("slot must be non-negative")
        if self.last_slot is not None and slot != self.last_slot + 1:
            raise ValueError("occupancy slots must be recorded consecutively")
        compute = _finite_array("compute_occupied", compute_occupied, 2)
        links = _finite_array("link_occupied", link_occupied, 2)
        if memory_occupied is None:
            memory_occupied = np.zeros_like(self.memory_capacity)
        memory = _finite_array("memory_occupied", memory_occupied, 1)
        if compute.shape != self.compute_capacity.shape:
            raise ValueError("compute occupancy shape mismatch")
        if links.shape != self.link_capacity.shape:
            raise ValueError("link occupancy shape mismatch")
        if memory.shape != self.memory_capacity.shape:
            raise ValueError("memory occupancy shape mismatch")
        if not _capacity_arrays_allow(self.compute_capacity, compute):
            raise ValueError("compute occupancy exceeds capacity")
        if not _capacity_arrays_allow(self.link_capacity, links):
            raise ValueError("link occupancy exceeds capacity")
        if not _capacity_arrays_allow(self.memory_capacity, memory):
            raise ValueError("memory occupancy exceeds capacity")
        self.last_slot = slot
        end = self.warmup_slots + self.measurement_slots
        if self.warmup_slots <= slot < end:
            self.compute_total += compute
            self.memory_total += memory
            self.link_total += links
            self.recorded_measurement_slots += 1

    def report(self, require_complete: bool = True) -> UtilizationReport:
        """Return per-resource utilization and bottleneck pressure."""
        if require_complete and self.recorded_measurement_slots != self.measurement_slots:
            raise ValueError("fixed measurement window is incomplete")
        denominator = float(self.measurement_slots)
        compute = self.compute_total / (denominator * self.compute_capacity)
        memory = self.memory_total / (denominator * self.memory_capacity)
        links: list[tuple[int, int, float]] = []
        link_max = 0.0
        for source in range(self.link_capacity.shape[0]):
            for target in range(self.link_capacity.shape[1]):
                capacity = self.link_capacity[source, target]
                if capacity <= 0.0:
                    continue
                value = float(self.link_total[source, target] / (denominator * capacity))
                links.append((source, target, value))
                link_max = max(link_max, value)
        compute_max = float(np.max(compute)) if compute.size else 0.0
        memory_max = float(np.max(memory)) if memory.size else 0.0
        return UtilizationReport(
            warmup_slots=self.warmup_slots,
            measurement_slots=self.measurement_slots,
            recorded_measurement_slots=self.recorded_measurement_slots,
            compute=tuple(tuple(float(value) for value in row) for row in compute),
            memory=tuple(float(value) for value in memory),
            links=tuple(links),
            rho_compute=compute_max,
            rho_memory=memory_max,
            rho_link=link_max,
            rho_sys=max(compute_max, memory_max, link_max),
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "format": OCCUPANCY_FORMAT,
            "warmup_slots": self.warmup_slots,
            "measurement_slots": self.measurement_slots,
            "compute_capacity": self.compute_capacity.tolist(),
            "memory_capacity": self.memory_capacity.tolist(),
            "link_capacity": self.link_capacity.tolist(),
            "compute_total": self.compute_total.tolist(),
            "memory_total": self.memory_total.tolist(),
            "link_total": self.link_total.tolist(),
            "recorded_measurement_slots": self.recorded_measurement_slots,
            "last_slot": self.last_slot,
        }

    def restore(self, state: Mapping[str, Any]) -> None:
        if state.get("format") != OCCUPANCY_FORMAT:
            raise ValueError("unsupported occupancy snapshot format")
        if int(state["warmup_slots"]) != self.warmup_slots:
            raise ValueError("occupancy warmup mismatch")
        if int(state["measurement_slots"]) != self.measurement_slots:
            raise ValueError("occupancy measurement mismatch")
        if not np.array_equal(np.asarray(state["compute_capacity"]), self.compute_capacity):
            raise ValueError("occupancy compute-capacity mismatch")
        if not np.array_equal(np.asarray(state["memory_capacity"]), self.memory_capacity):
            raise ValueError("occupancy memory-capacity mismatch")
        if not np.array_equal(np.asarray(state["link_capacity"]), self.link_capacity):
            raise ValueError("occupancy link-capacity mismatch")
        compute_total = _finite_array("compute_total", state["compute_total"], 2)
        memory_total = _finite_array("memory_total", state["memory_total"], 1)
        link_total = _finite_array("link_total", state["link_total"], 2)
        if compute_total.shape != self.compute_total.shape:
            raise ValueError("occupancy compute-total shape mismatch")
        if link_total.shape != self.link_total.shape:
            raise ValueError("occupancy link-total shape mismatch")
        if memory_total.shape != self.memory_total.shape:
            raise ValueError("occupancy memory-total shape mismatch")
        recorded = int(state["recorded_measurement_slots"])
        if not 0 <= recorded <= self.measurement_slots:
            raise ValueError("invalid recorded measurement-slot count")
        if not _capacity_arrays_allow(
                recorded * self.compute_capacity, compute_total):
            raise ValueError("occupancy compute total exceeds recorded capacity")
        if not _capacity_arrays_allow(
                recorded * self.memory_capacity, memory_total):
            raise ValueError("occupancy memory total exceeds recorded capacity")
        if not _capacity_arrays_allow(
                recorded * self.link_capacity, link_total):
            raise ValueError("occupancy link total exceeds recorded capacity")
        last_slot = state.get("last_slot")
        if last_slot is not None and int(last_slot) < 0:
            raise ValueError("invalid last occupancy slot")
        if last_slot is None and recorded != 0:
            raise ValueError("occupancy count requires a recorded slot")
        self.compute_total = compute_total.copy()
        self.memory_total = memory_total.copy()
        self.link_total = link_total.copy()
        self.recorded_measurement_slots = recorded
        self.last_slot = None if last_slot is None else int(last_slot)
