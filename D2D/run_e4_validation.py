#!/usr/bin/env python3
"""Run the matched E4 whole-job placement validation matrix.

The suite generates each scenario tape once and reuses that exact immutable
tape for every policy.  It reports the algorithm-independent offered load
``eta`` separately from policy-dependent realized bottleneck occupancy
``rho_sys`` and always emits the two logical-job reconciliation checks.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


D2D_ROOT = Path(__file__).resolve().parent
REPO_ROOT = D2D_ROOT.parent
if str(D2D_ROOT) not in sys.path:
    sys.path.insert(0, str(D2D_ROOT))

from src.E4.model import (  # noqa: E402
    DAGSpec,
    E4ArrivalTape,
    E4Config,
    E4Environment,
    effective_operation_busy_slots,
    JobOffer,
    OperationDecision,
    PlacementDecision,
)
from src.E4.device_profile import (  # noqa: E402
    E4_DEVICE_PROFILE_FORMAT,
    E4DeviceProfile,
    apply_device_profile,
    generate_seeded_device_profile_from_config,
)
from src.E4.job_profiles import (  # noqa: E402
    E4_JOB_PROFILE_FORMAT,
    build_job_profile_panel,
)
from src.E4.network_profile import (  # noqa: E402
    E4_NETWORK_PROFILE_FORMAT,
    E4NetworkProfile,
    generate_seeded_network_profile,
    transfer_occupied_slots,
)
from src.E4.policies import (  # noqa: E402
    POLICY_DESCRIPTIONS,
    POLICY_NAMES,
    make_policy,
)
from src.E4.reference_load import (  # noqa: E402
    ReferenceLoadProblem,
    capacity_allows,
)
from src.E4.v2020_adapter import (  # noqa: E402
    ASSOCIATION_MODES,
    DEFAULT_V2020_DATA_DIR,
    DEVICE_SAMPLINGS,
    E4_V2020_CALIBRATION_FORMAT,
    E4V2020DeviceCalibration,
    PROFILE_SOURCE_V2020,
    TASK_WEIGHTINGS,
    V2020CalibrationArtifact,
    arrival_multipliers,
    apply_v2020_job_profiles_to_tape,
    build_v2020_calibration,
    build_v2020_device_calibration,
    v2020_external_job_profile_contract,
)
from src.E4.v2020_formal import (  # noqa: E402
    E4_V2020_FORMAL_FORMAT,
    PROFILE_SOURCE_V2020_FORMAL,
    V2020_FORMAL_WEIGHTINGS,
    V2020_PROFILE_SPLITS,
    V2020FormalCalibrationArtifact,
    apply_v2020_formal_job_profiles_to_tape,
    draw_v2020_formal_job_profile,
    v2020_formal_external_job_profile_contract,
)
from src.E4.v2020_full_pool import (  # noqa: E402
    V2020FullPoolCalibration,
    load_v2020_full_pool,
    source_group_audit_payload,
)
from src.alibaba_v2018.multi_dag import (  # noqa: E402
    DEFAULT_V2018_STRATA,
    V2018DAGPool,
    V2018DAGRecord,
    V2018V2020PairingManifest,
    apply_pairing_to_tape,
    pair_tape_jobs_with_v2018_dags,
)


SUITE_FORMAT = "e4-matched-validation-suite-v3"
RESULT_FORMAT = "e4-policy-scenario-result-v3"
SCENARIO_FORMAT = "e4-validation-scenario-v3"
CONTRACT_VERSION = "e4-origin-aware-shared-memory-v3"
HETEROGENEITY_FORMAT = "e4-causal-heterogeneity-v1"
HETEROGENEITY_MODES = (
    "off", "causal-v1", "v2020-aux-v1",
    "v2020-full-pool-v2018-v1",
)
DEFAULT_JOB_PROFILE_SEED = 570101
DEFAULT_DEVICE_PROFILE_SEED = 570102
DEFAULT_NETWORK_PROFILE_SEED = 570103
DEFAULT_V2018_SELECTION_SEED = 570104
DEFAULT_V2018_PAIRING_SEED = 570105
CAUSAL_V1_DEVICE_PROFILE_SPREAD = 0.50
SCENARIO_NAMES = (
    "uniform-light",
    "uniform-heavy",
    "hotspot",
    "tight-deadline",
    "sparse-ring-rate-stress",
    "memory-heavy",
)

CSV_FIELDS = (
    "scenario", "policy", "coordinator", "n_devices", "n_operations",
    "environment_seed", "policy_seed", "warmup_slots", "measurement_slots",
    "heterogeneity_mode", "job_profile_seed", "device_profile_seed",
    "network_profile_seed", "job_profile_sha256", "device_profile_sha256",
    "network_profile_sha256",
    "drain_slots", "arrival_horizon", "closeout_horizon", "outcome_cohort", "eta",
    "lambda_ref", "lambda_total", "lambda_i", "tape_semantic_sha256",
    "tape_file_sha256", "reference_sha256", "scenario_sha256", "offered",
    "admitted", "rejected", "completed", "violated", "pending", "jobs",
    "violations", "net", "offered_rate_jobs_per_slot",
    "admitted_rate_jobs_per_slot", "acceptance_rate", "rejection_rate_offered",
    "completion_rate_offered", "violation_rate_offered", "pending_rate_offered",
    "completion_rate_admitted", "violation_rate_admitted", "pending_rate_admitted",
    "rho_compute", "rho_memory", "rho_link", "rho_sys",
    "local_placements", "remote_placements", "placement_matrix",
    "input_transfers_started", "result_transfers_started", "spent_energy_total",
    "spent_energy_by_device", "placement_decisions", "operation_decisions",
    "invalid_actions", "offered_partition_delta", "reconciliation_delta",
    "reconciled", "action_trace_sha256", "runtime_seconds",
)


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False).encode("ascii")


def _semantic_sha(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("w", encoding="ascii", newline="\n") as handle:
            json.dump(
                value, handle, sort_keys=True, indent=2, ensure_ascii=True,
                allow_nan=False)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _atomic_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("w", encoding="ascii", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="raise")
            writer.writeheader()
            for row in rows:
                writer.writerow({name: row[name] for name in CSV_FIELDS})
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _compact(value: Any) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False)


def _full_mesh(n_devices: int, rate: float) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(
        0.0 if source == target else float(rate)
        for target in range(n_devices)) for source in range(n_devices))


def _sparse_ring(n_devices: int) -> tuple[tuple[float, ...], ...]:
    rates = [[0.0 for _ in range(n_devices)] for _ in range(n_devices)]
    for source in range(n_devices):
        target = (source + 1) % n_devices
        rates[source][target] = float(4 + 2 * (source % 3))
        rates[target][source] = float(3 + 2 * (source % 3))
    return tuple(tuple(row) for row in rates)


def build_validation_dag() -> DAGSpec:
    """Return the frozen six-operation, two-source Fork/Join DAG."""
    return DAGSpec(
        dag_id="e4-fork-join-6-v1",
        operation_slots=(
            (2, 3),
            (3, 2),
            (2, 4),
            (4, 2),
            (3, 3),
            (2, 2),
        ),
        edges=((0, 2), (0, 3), (1, 3), (2, 4), (3, 4), (4, 5)),
        memory_demand=(4.0, 4.0, 5.0, 5.0, 6.0, 4.0),
    )


@dataclass(frozen=True)
class ScenarioSpec:
    name: str
    description: str
    eta: float
    origin_shares: tuple[float, ...]
    link_bits_per_slot: tuple[tuple[float, ...], ...]
    deadline_budget: tuple[int, ...]
    input_bits: tuple[int, ...]
    output_bits: tuple[int, ...]
    memory_capacity: tuple[float, ...]

    def __post_init__(self) -> None:
        if self.name not in SCENARIO_NAMES:
            raise ValueError(f"unknown scenario name: {self.name}")
        n_devices = len(self.origin_shares)
        if n_devices <= 0:
            raise ValueError("scenario must contain origin shares")
        if len(self.link_bits_per_slot) != n_devices or any(
                len(row) != n_devices for row in self.link_bits_per_slot):
            raise ValueError("scenario link matrix must have shape [D,D]")
        if not math.isfinite(self.eta) or self.eta < 0.0:
            raise ValueError("scenario eta must be finite and non-negative")
        if any(not math.isfinite(value) or value < 0.0
               for value in self.origin_shares):
            raise ValueError("origin shares must be finite and non-negative")
        if not math.isclose(sum(self.origin_shares), 1.0, abs_tol=1e-10):
            raise ValueError("origin shares must sum to one")
        if not self.deadline_budget or any(value <= 0 for value in self.deadline_budget):
            raise ValueError("deadline budgets must be positive")
        if not self.input_bits or not self.output_bits:
            raise ValueError("payload choices must not be empty")
        if any(value < 0 for value in (*self.input_bits, *self.output_bits)):
            raise ValueError("payload choices must be non-negative")
        if (len(self.memory_capacity) != n_devices
                or any(not math.isfinite(value) or value <= 0.0
                       for value in self.memory_capacity)):
            raise ValueError(
                "scenario memory_capacity must be positive with shape [D]")

    @property
    def n_devices(self) -> int:
        return len(self.origin_shares)

    def payload(self) -> dict[str, Any]:
        return {
            "format": SCENARIO_FORMAT,
            "name": self.name,
            "description": self.description,
            "eta": self.eta,
            "origin_shares": list(self.origin_shares),
            "link_bits_per_slot": [list(row) for row in self.link_bits_per_slot],
            "deadline_budget": list(self.deadline_budget),
            "input_bits": list(self.input_bits),
            "output_bits": list(self.output_bits),
            "memory_capacity": list(self.memory_capacity),
        }


def build_scenarios(n_devices: int = 10) -> tuple[ScenarioSpec, ...]:
    if n_devices != 10:
        raise ValueError("the frozen E4 validation matrix requires exactly 10 devices")
    uniform = tuple(1.0 / n_devices for _ in range(n_devices))
    hotspot = (0.55, *tuple(0.05 for _ in range(n_devices - 1)))
    regular_memory = tuple(32.0 for _ in range(n_devices))
    constrained_memory = tuple(6.0 for _ in range(n_devices))
    return (
        ScenarioSpec(
            "uniform-light", "uniform origins below nominal reference capacity",
            0.35, uniform, _full_mesh(n_devices, 16.0),
            (48, 60), (0, 16, 32), (8, 16), regular_memory),
        ScenarioSpec(
            "uniform-heavy", "uniform origins above nominal reference capacity",
            1.15, uniform, _full_mesh(n_devices, 12.0),
            (36, 48), (12, 24, 36), (8, 16), regular_memory),
        ScenarioSpec(
            "hotspot", "55 percent of offered jobs originate at device zero",
            0.85, hotspot, _full_mesh(n_devices, 12.0),
            (40, 55), (12, 24, 36), (8, 16), regular_memory),
        ScenarioSpec(
            "tight-deadline", "uniform arrivals with end-to-end deadline stress",
            0.65, uniform, _full_mesh(n_devices, 16.0),
            (12, 16), (8, 16), (8, 16), regular_memory),
        ScenarioSpec(
            "sparse-ring-rate-stress",
            "bidirectional sparse ring with asymmetric low-rate links",
            0.80, uniform, _sparse_ring(n_devices),
            (32, 44), (24, 36, 48), (12, 24), regular_memory),
        ScenarioSpec(
            "memory-heavy",
            "uniform origins with memory-constrained operation concurrency",
            1.05, uniform, _full_mesh(n_devices, 16.0),
            (44, 56), (8, 16, 24), (8, 16), constrained_memory),
    )


def _build_config(
        scenario: ScenarioSpec, warmup_slots: int,
        measurement_slots: int) -> E4Config:
    devices = scenario.n_devices
    return E4Config(
        n_devices=devices,
        link_bits_per_slot=scenario.link_bits_per_slot,
        initial_energy=tuple(1_000_000.0 for _ in range(devices)),
        battery_capacity=tuple(1_000_000.0 for _ in range(devices)),
        compute_energy_per_slot=tuple((0.50, 0.75) for _ in range(devices)),
        tx_energy_per_slot=tuple(tuple(
            0.0 if source == target else 0.25
            for target in range(devices)) for source in range(devices)),
        rx_energy_per_slot=tuple(tuple(
            0.0 if source == target else 0.10
            for target in range(devices)) for source in range(devices)),
        ready_queue_capacity=tuple(128 for _ in range(devices)),
        memory_capacity=scenario.memory_capacity,
        max_live_jobs=4096,
        warmup_slots=warmup_slots,
        measurement_slots=measurement_slots,
    )


@dataclass(frozen=True)
class _ScenarioHeterogeneity:
    mode: str
    config: E4Config
    job_profile_seed: int | None
    device_profile: E4DeviceProfile | None
    network_profile: E4NetworkProfile | None
    v2020_artifact: V2020CalibrationArtifact | None = None
    v2020_formal_artifact: V2020FormalCalibrationArtifact | None = None
    v2020_device_calibration: E4V2020DeviceCalibration | None = None

    def seed_payload(self) -> dict[str, int | None]:
        return {
            "job_profile_seed": self.job_profile_seed,
            "device_profile_seed": (
                None if self.device_profile is None
                else self.device_profile.seed),
            "network_profile_seed": (
                None if self.network_profile is None
                or self.network_profile.generation is None
                else self.network_profile.generation.seed),
        }


def _nonnegative_seed(name: str, value: Any) -> int:
    result = int(value)
    if result < 0:
        raise ValueError(f"{name} must be non-negative")
    return result


def _resolve_scenario_heterogeneity(
        base_config: E4Config, *, mode: str,
        job_profile_seed: int = DEFAULT_JOB_PROFILE_SEED,
        device_profile_seed: int = DEFAULT_DEVICE_PROFILE_SEED,
        network_profile_seed: int = DEFAULT_NETWORK_PROFILE_SEED,
        v2020_artifact: V2020CalibrationArtifact | None = None,
        v2020_formal_artifact: V2020FormalCalibrationArtifact | None = None,
        v2020_device_sampling: str = "coverage",
        v2020_association_mode: str = "correlated",
        ) -> _ScenarioHeterogeneity:
    normalized = str(mode).strip().lower()
    if normalized not in HETEROGENEITY_MODES:
        raise ValueError(
            f"unknown heterogeneity mode {mode!r}; "
            f"expected one of {HETEROGENEITY_MODES}")
    if normalized == "off":
        return _ScenarioHeterogeneity(
            mode=normalized,
            config=base_config,
            job_profile_seed=None,
            device_profile=None,
            network_profile=None,
        )

    job_seed = _nonnegative_seed("job_profile_seed", job_profile_seed)
    device_seed = _nonnegative_seed(
        "device_profile_seed", device_profile_seed)
    network_seed = _nonnegative_seed(
        "network_profile_seed", network_profile_seed)
    v2020_device_calibration = None
    if normalized in {"v2020-aux-v1", "v2020-full-pool-v2018-v1"}:
        artifact = (
            v2020_artifact if normalized == "v2020-aux-v1"
            else v2020_formal_artifact)
        if artifact is None:
            raise ValueError(f"{normalized} requires a frozen v2020 artifact")
        v2020_device_calibration = build_v2020_device_calibration(
            base_config,
            artifact,
            seed=device_seed,
            device_sampling=v2020_device_sampling,
            association_mode=v2020_association_mode,
        )
        device_profile = v2020_device_calibration.profile
    else:
        if v2020_artifact is not None or v2020_formal_artifact is not None:
            raise ValueError("v2020 artifact is only valid in a v2020 mode")
        device_profile = generate_seeded_device_profile_from_config(
            base_config, seed=device_seed,
            spread=CAUSAL_V1_DEVICE_PROFILE_SPREAD)
    network_profile = generate_seeded_network_profile(
        base_config, seed=network_seed)
    config = apply_device_profile(base_config, device_profile)
    config = replace(config, **network_profile.config_kwargs())
    return _ScenarioHeterogeneity(
        mode=normalized,
        config=config,
        job_profile_seed=job_seed,
        device_profile=device_profile,
        network_profile=network_profile,
        v2020_artifact=v2020_artifact,
        v2020_formal_artifact=v2020_formal_artifact,
        v2020_device_calibration=v2020_device_calibration,
    )


def _persist_heterogeneity_artifacts(
        bundle: _ScenarioHeterogeneity, output: Path,
        scenario_name: str) -> dict[str, Any]:
    result: dict[str, Any] = {
        "format": HETEROGENEITY_FORMAT,
        "mode": bundle.mode,
        "seeds": bundle.seed_payload(),
        "generation": None,
        "job_profile": None,
        "device_profile": None,
        "network_profile": None,
    }
    if bundle.mode == "off":
        return result
    if (bundle.job_profile_seed is None
            or bundle.device_profile is None
            or bundle.network_profile is None):
        raise RuntimeError("causal heterogeneity bundle is incomplete")

    profile_dir = output / "profiles"
    if bundle.mode in {"v2020-aux-v1", "v2020-full-pool-v2018-v1"}:
        if (bundle.v2020_artifact is None
                and bundle.v2020_formal_artifact is None):
            raise RuntimeError("v2020 causal heterogeneity bundle is incomplete")
        if bundle.v2020_device_calibration is None:
            raise RuntimeError("v2020 device calibration is incomplete")
        formal = bundle.mode == "v2020-full-pool-v2018-v1"
        artifact = (
            bundle.v2020_formal_artifact if formal
            else bundle.v2020_artifact)
        if artifact is None:
            raise RuntimeError("v2020 artifact is incomplete")
        contract = (
            v2020_formal_external_job_profile_contract(
                artifact, seed=bundle.job_profile_seed)
            if formal else
            v2020_external_job_profile_contract(
                artifact, seed=bundle.job_profile_seed))
        artifact_path = profile_dir / (
            f"v2020-full-pool-{artifact.profile_split}.json" if formal
            else f"{scenario_name}.v2020-job.json")
        if not artifact_path.exists():
            artifact.save(artifact_path)
        artifact_type = (
            V2020FormalCalibrationArtifact if formal
            else V2020CalibrationArtifact)
        if artifact_type.load(artifact_path) != artifact:
            raise RuntimeError("persisted v2020 Job artifact changed on reload")
        result["generation"] = {
            "job_profile_source": (
                PROFILE_SOURCE_V2020_FORMAL if formal
                else PROFILE_SOURCE_V2020),
            "task_profile_count": len(artifact.task_profiles),
            "resolved_profile_count": len(artifact.job_profiles),
            "weighting": artifact.weighting,
            "device_sampling": bundle.v2020_device_calibration.device_sampling,
            "device_association_mode": (
                bundle.v2020_device_calibration.association_mode),
            "arrival_process": "v2020-diurnal-intensity-times-poisson-noise",
            **({
                "profile_split": artifact.profile_split,
                "source_group_disjoint": True,
            } if formal else {}),
        }
        result["job_profile"] = {
            "format": (
                E4_V2020_FORMAL_FORMAT if formal
                else E4_V2020_CALIBRATION_FORMAT),
            "profile_source": (
                PROFILE_SOURCE_V2020_FORMAL if formal
                else PROFILE_SOURCE_V2020),
            "seed": bundle.job_profile_seed,
            "semantic_sha256": artifact.semantic_sha256,
            "path": str(artifact_path.relative_to(output)),
            "file_sha256": _sha256_file(artifact_path),
            "source_manifest_sha256": artifact.source_manifest_sha256,
            "payload": contract.to_dict(),
        }
    else:
        job_payload = build_job_profile_panel().to_dict()
        job_payload["seed"] = bundle.job_profile_seed
        result["generation"] = {
            "device_profile_spread": CAUSAL_V1_DEVICE_PROFILE_SPREAD,
        }
        result["job_profile"] = {
            "format": E4_JOB_PROFILE_FORMAT,
            "seed": bundle.job_profile_seed,
            "semantic_sha256": _semantic_sha(job_payload),
            "payload": job_payload,
        }

    device_path = profile_dir / f"{scenario_name}.device.json"
    bundle.device_profile.save(device_path)
    if E4DeviceProfile.load(device_path) != bundle.device_profile:
        raise RuntimeError("persisted device profile changed on reload")
    device_payload = bundle.device_profile.payload()
    result["device_profile"] = {
        "format": E4_DEVICE_PROFILE_FORMAT,
        "seed": bundle.device_profile.seed,
        "semantic_sha256": bundle.device_profile.semantic_sha256,
        "path": str(device_path.relative_to(output)),
        "file_sha256": _sha256_file(device_path),
        "payload": device_payload,
    }
    if bundle.v2020_device_calibration is not None:
        result["device_profile"]["calibration"] = (
            bundle.v2020_device_calibration.semantic_payload())
        result["device_profile"]["calibration_semantic_sha256"] = (
            bundle.v2020_device_calibration.semantic_sha256)

    network_path = profile_dir / f"{scenario_name}.network.json"
    bundle.network_profile.save(network_path)
    if E4NetworkProfile.load(network_path) != bundle.network_profile:
        raise RuntimeError("persisted network profile changed on reload")
    network_payload = bundle.network_profile.semantic_payload()
    result["network_profile"] = {
        "format": E4_NETWORK_PROFILE_FORMAT,
        "seed": bundle.seed_payload()["network_profile_seed"],
        "semantic_sha256": bundle.network_profile.semantic_sha256,
        "path": str(network_path.relative_to(output)),
        "file_sha256": _sha256_file(network_path),
        "payload": network_payload,
    }
    return result


def _heterogeneity_summary(value: Mapping[str, Any]) -> dict[str, Any]:
    result = {
        "format": value["format"],
        "mode": value["mode"],
        "seeds": dict(value["seeds"]),
        "generation": value["generation"],
    }
    for name in ("job_profile", "device_profile", "network_profile"):
        profile = value[name]
        result[name] = (
            None if profile is None else {
                "format": profile["format"],
                "seed": profile["seed"],
                "semantic_sha256": profile["semantic_sha256"],
            })
    return result


def _assert_profiled_offers_have_feasible_paths(
        config: E4Config, dags: DAGSpec | Sequence[DAGSpec],
        offers: Sequence[JobOffer]) -> None:
    dag_rows = (dags,) if isinstance(dags, DAGSpec) else tuple(dags)
    probe = E4Environment(config, dag_rows)
    for offer in offers:
        feasible = probe.feasible_execution_devices(
            offer.origin_device,
            offer.dag_id,
            memory_multiplier=offer.memory_multiplier,
        )
        if not feasible:
            raise RuntimeError(
                "profiled Job has no feasible execution path under the "
                f"frozen config: sequence={offer.sequence}, "
                f"origin={offer.origin_device}, "
                f"job_class={offer.job_class}")


def _reference_problem(
        scenario: ScenarioSpec, config: E4Config,
        dag: DAGSpec | Sequence[DAGSpec]) -> ReferenceLoadProblem:
    dags = (dag,) if isinstance(dag, DAGSpec) else tuple(dag)
    if not dags or len({row.dag_id for row in dags}) != len(dags):
        raise ValueError("reference load requires unique non-empty DAGs")
    devices = scenario.n_devices
    resources = dags[0].n_resources
    if any(row.n_resources != resources for row in dags):
        raise ValueError("reference DAGs must share the resource schema")
    feasible = tuple(tuple(
        device for device in config.feasible_devices(origin)
        if all(
            config.ready_queue_capacity[device] >= len(item.sources)
            and all(
                any(
                    slots is not None
                    and (config.resource_available or ())[device][resource]
                    for resource, slots in enumerate(
                        item.operation_slots[operation]))
                and capacity_allows(
                    (config.memory_capacity or ())[device],
                    item.memory_demand[operation])
                for operation in range(item.n_operations))
            for item in dags))
        for origin in range(devices))
    compute = np.zeros((devices, devices, resources), dtype=np.float64)
    memory_time = np.zeros((devices, devices), dtype=np.float64)
    input_busy = np.zeros((devices, devices), dtype=np.float64)
    output_busy = np.zeros((devices, devices), dtype=np.float64)
    for origin, targets in enumerate(feasible):
        for target in targets:
            demand = np.zeros(resources, dtype=np.float64)
            integrated_memory = 0.0
            for item in dags:
                item_demand = np.zeros(resources, dtype=np.float64)
                item_memory = 0.0
                for operation, row in enumerate(item.operation_slots):
                    resource, slots = min((
                        (resource, effective_operation_busy_slots(
                            config,
                            device=target,
                            resource=resource,
                            base_slots=base_slots,
                            memory_demand=item.memory_demand[operation]))
                        for resource, base_slots in enumerate(row)
                        if (base_slots is not None
                            and (config.resource_available or ())
                            [target][resource])),
                        key=lambda value: (value[1], value[0]))
                    item_demand[resource] += float(slots)
                    item_memory += item.memory_demand[operation] * float(slots)
                demand += item_demand / len(dags)
                integrated_memory += item_memory / len(dags)
            compute[origin, target, :] = demand
            memory_time[origin, target] = integrated_memory
            if origin == target:
                continue
            input_rate = config.link_bits_per_slot[origin][target]
            output_rate = config.link_bits_per_slot[target][origin]
            input_latency = (
                config.link_latency_slots or ())[origin][target]
            output_latency = (
                config.link_latency_slots or ())[target][origin]
            input_busy[origin, target] = float(np.mean([
                transfer_occupied_slots(bits, input_rate, input_latency)
                for bits in scenario.input_bits]))
            output_busy[origin, target] = float(np.mean([
                transfer_occupied_slots(bits, output_rate, output_latency)
                for bits in scenario.output_bits]))
    link_capacity = np.asarray([
        [0.0 if source == target or
         config.link_bits_per_slot[source][target] <= 0.0 else 1.0
         for target in range(devices)]
        for source in range(devices)], dtype=np.float64)
    return ReferenceLoadProblem(
        origin_shares=scenario.origin_shares,
        feasible_devices=feasible,
        compute_busy_slots=compute,
        input_busy_slots=input_busy,
        output_busy_slots=output_busy,
        compute_capacity=np.asarray(
            config.resource_available, dtype=np.float64),
        link_capacity=link_capacity,
        memory_time=memory_time,
        memory_capacity=np.asarray(config.memory_capacity, dtype=np.float64),
    )


def _policy_seed(base_seed: int, scenario_index: int) -> int:
    state = np.random.SeedSequence([int(base_seed), int(scenario_index)]).generate_state(
        1, dtype=np.uint32)
    return int(state[0])


def run_episode(
        env: E4Environment, policy: Any, closeout_horizon: int,
        max_decisions_per_boundary: int = 100000) -> dict[str, Any]:
    """Run one exact policy/environment pair and return a reconciled result."""
    if max_decisions_per_boundary <= 0:
        raise ValueError("max_decisions_per_boundary must be positive")
    started = time.perf_counter()
    action_hash = hashlib.sha256()
    placement_matrix = [
        [0 for _ in range(env.config.n_devices)]
        for _ in range(env.config.n_devices)]
    placement_decisions = 0
    operation_decisions = 0
    env.advance_to(0)
    while env.time < closeout_horizon:
        boundary_decisions = 0
        while True:
            selected = policy.select(env)
            if selected is None:
                break
            decision = selected.decision
            action_hash.update(_canonical_bytes(selected.diagnostics.to_dict()))
            action_hash.update(b"\n")
            if isinstance(decision, PlacementDecision):
                placement_matrix[decision.origin_device][decision.execution_device] += 1
                placement_decisions += 1
            elif isinstance(decision, OperationDecision):
                operation_decisions += 1
            else:
                raise TypeError(f"unsupported policy decision: {type(decision)!r}")
            env.apply(decision)
            boundary_decisions += 1
            if boundary_decisions >= max_decisions_per_boundary:
                raise RuntimeError("policy exceeded the per-boundary decision limit")
        next_boundary = env.time + 1
        env.advance_to(
            next_boundary,
            accept_offers_at_target=(next_boundary < closeout_horizon))
    accounting = env.close_horizon(closeout_horizon)
    metrics = env.metrics()
    utilization = env.utilization(require_complete=True)
    runtime_seconds = time.perf_counter() - started

    offered_partition_delta = accounting.offered - accounting.admitted - accounting.rejected
    reconciliation_delta = (
        accounting.admitted - accounting.completed
        - accounting.violated - accounting.pending)
    if offered_partition_delta != 0 or reconciliation_delta != 0:
        raise RuntimeError("E4 logical-job accounting did not reconcile")
    if metrics.invalid_actions != 0:
        raise RuntimeError("a matched policy attempted an invalid or stale E4 action")
    if metrics.local_placements + metrics.remote_placements != placement_decisions:
        raise RuntimeError("placement audit matrix disagrees with environment metrics")

    return {
        "accounting": asdict(accounting),
        "metrics": {
            "local_placements": metrics.local_placements,
            "remote_placements": metrics.remote_placements,
            "input_transfers_started": metrics.input_transfers_started,
            "result_transfers_started": metrics.result_transfers_started,
            "invalid_actions": metrics.invalid_actions,
            "spent_energy": list(metrics.spent_energy),
        },
        "utilization": {
            "warmup_slots": utilization.warmup_slots,
            "measurement_slots": utilization.measurement_slots,
            "recorded_measurement_slots": utilization.recorded_measurement_slots,
            "compute": [list(row) for row in utilization.compute],
            "memory": list(utilization.memory),
            "links": [list(row) for row in utilization.links],
            "rho_compute": utilization.rho_compute,
            "rho_memory": utilization.rho_memory,
            "rho_link": utilization.rho_link,
            "rho_sys": utilization.rho_sys,
        },
        "placement_matrix": placement_matrix,
        "placement_decisions": placement_decisions,
        "operation_decisions": operation_decisions,
        "offered_partition_delta": offered_partition_delta,
        "reconciliation_delta": reconciliation_delta,
        "reconciled": accounting.reconciled,
        "action_trace_sha256": action_hash.hexdigest(),
        "runtime_seconds": runtime_seconds,
    }


def _result_row(
        scenario: ScenarioSpec, policy_name: str, coordinator: str,
        environment_seed: int, policy_seed: int, warmup_slots: int,
        measurement_slots: int, drain_slots: int, lambdas: Sequence[float],
        lambda_ref: float, tape_semantic_sha: str, tape_file_sha: str,
        reference_sha: str, scenario_sha: str,
        heterogeneity: Mapping[str, Any],
        result: Mapping[str, Any], *, n_operations: int = 6) -> dict[str, Any]:
    accounting = result["accounting"]
    metrics = result["metrics"]
    utilization = result["utilization"]
    admitted = int(accounting["admitted"])
    offered = int(accounting["offered"])
    completed = int(accounting["completed"])
    violated = int(accounting["violated"])
    rejected = int(accounting["rejected"])
    pending = int(accounting["pending"])
    arrival_horizon = warmup_slots + measurement_slots
    seeds = heterogeneity["seeds"]
    job_profile = heterogeneity["job_profile"]
    device_profile = heterogeneity["device_profile"]
    network_profile = heterogeneity["network_profile"]
    return {
        "scenario": scenario.name,
        "policy": policy_name,
        "coordinator": coordinator,
        "n_devices": scenario.n_devices,
        "n_operations": int(n_operations),
        "environment_seed": environment_seed,
        "policy_seed": policy_seed,
        "warmup_slots": warmup_slots,
        "measurement_slots": measurement_slots,
        "heterogeneity_mode": heterogeneity["mode"],
        "job_profile_seed": seeds["job_profile_seed"],
        "device_profile_seed": seeds["device_profile_seed"],
        "network_profile_seed": seeds["network_profile_seed"],
        "job_profile_sha256": (
            None if job_profile is None
            else job_profile["semantic_sha256"]),
        "device_profile_sha256": (
            None if device_profile is None
            else device_profile["semantic_sha256"]),
        "network_profile_sha256": (
            None if network_profile is None
            else network_profile["semantic_sha256"]),
        "drain_slots": drain_slots,
        "arrival_horizon": arrival_horizon,
        "closeout_horizon": arrival_horizon + drain_slots,
        "outcome_cohort": f"offers in [0,{arrival_horizon})",
        "eta": scenario.eta,
        "lambda_ref": lambda_ref,
        "lambda_total": sum(lambdas),
        "lambda_i": _compact(list(lambdas)),
        "tape_semantic_sha256": tape_semantic_sha,
        "tape_file_sha256": tape_file_sha,
        "reference_sha256": reference_sha,
        "scenario_sha256": scenario_sha,
        "offered": offered,
        "admitted": admitted,
        "rejected": rejected,
        "completed": completed,
        "violated": violated,
        "pending": pending,
        "jobs": completed,
        "violations": violated,
        "net": completed - violated,
        "offered_rate_jobs_per_slot": offered / arrival_horizon,
        "admitted_rate_jobs_per_slot": admitted / arrival_horizon,
        "acceptance_rate": admitted / offered if offered else 0.0,
        "rejection_rate_offered": rejected / offered if offered else 0.0,
        "completion_rate_offered": completed / offered if offered else 0.0,
        "violation_rate_offered": violated / offered if offered else 0.0,
        "pending_rate_offered": pending / offered if offered else 0.0,
        "completion_rate_admitted": completed / admitted if admitted else 0.0,
        "violation_rate_admitted": violated / admitted if admitted else 0.0,
        "pending_rate_admitted": pending / admitted if admitted else 0.0,
        "rho_compute": utilization["rho_compute"],
        "rho_memory": utilization["rho_memory"],
        "rho_link": utilization["rho_link"],
        "rho_sys": utilization["rho_sys"],
        "local_placements": metrics["local_placements"],
        "remote_placements": metrics["remote_placements"],
        "placement_matrix": _compact(result["placement_matrix"]),
        "input_transfers_started": metrics["input_transfers_started"],
        "result_transfers_started": metrics["result_transfers_started"],
        "spent_energy_total": sum(metrics["spent_energy"]),
        "spent_energy_by_device": _compact(metrics["spent_energy"]),
        "placement_decisions": result["placement_decisions"],
        "operation_decisions": result["operation_decisions"],
        "invalid_actions": metrics["invalid_actions"],
        "offered_partition_delta": result["offered_partition_delta"],
        "reconciliation_delta": result["reconciliation_delta"],
        "reconciled": result["reconciled"],
        "action_trace_sha256": result["action_trace_sha256"],
        "runtime_seconds": result["runtime_seconds"],
    }


def _git_metadata() -> dict[str, Any]:
    def run(*arguments: str) -> str:
        completed = subprocess.run(
            ("git", "-C", str(REPO_ROOT), *arguments), check=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return completed.stdout.strip()

    status = run("status", "--short")
    diff = subprocess.run(
        ("git", "-C", str(REPO_ROOT), "diff", "--binary", "HEAD", "--"),
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout
    return {
        "head": run("rev-parse", "HEAD"),
        "branch": run("branch", "--show-current"),
        "dirty": bool(status),
        "status_short": status.splitlines(),
        "tracked_diff_sha256": hashlib.sha256(diff).hexdigest(),
    }


def _runtime_metadata() -> dict[str, Any]:
    packages = {}
    for name in ("numpy", "scipy", "torch", "dgl"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    gpu_query = subprocess.run(
        ("nvidia-smi", "--query-gpu=name,driver_version,memory.total",
         "--format=csv,noheader"),
        check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version,
        "executable": sys.executable,
        "packages": packages,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_query": gpu_query.stdout.strip().splitlines() if gpu_query.returncode == 0 else [],
        "gpu_query_error": gpu_query.stderr.strip() if gpu_query.returncode else "",
    }


def _source_hashes() -> dict[str, str]:
    relative_paths = (
        "D2D/src/E4/__init__.py",
        "D2D/src/E4/device_profile.py",
        "D2D/src/E4/job_profiles.py",
        "D2D/src/E4/model.py",
        "D2D/src/E4/network_profile.py",
        "D2D/src/E4/pn_graph.py",
        "D2D/src/E4/reference_load.py",
        "D2D/src/E4/rl_features.py",
        "D2D/src/E4/policies.py",
        "D2D/src/E4/v2020_adapter.py",
        "D2D/src/E4/v2020_formal.py",
        "D2D/src/E4/v2020_full_pool.py",
        "D2D/src/alibaba_v2018/__init__.py",
        "D2D/src/alibaba_v2018/multi_dag.py",
        "D2D/src/E4/data/alibaba_gpu_v2020_aux/manifest.json",
        "D2D/src/E4/data/alibaba_gpu_v2020_aux/task_profiles.csv",
        "D2D/src/E4/data/alibaba_gpu_v2020_aux/device_profiles.csv",
        "D2D/src/E4/data/alibaba_gpu_v2020_aux/arrival_profile_5min.csv",
        "D2D/build_e4_v2020_v2018_pairing.py",
        "D2D/run_e4_validation.py",
        "D2D/verify_e4_validation.py",
        "D2D/tests/test_e4_environment.py",
        "D2D/tests/test_e4_device_profile.py",
        "D2D/tests/test_e4_dqn.py",
        "D2D/tests/test_e4_job_profiles.py",
        "D2D/tests/test_e4_network_profile.py",
        "D2D/tests/test_e4_pn_graph.py",
        "D2D/tests/test_e4_policies.py",
        "D2D/tests/test_e4_validation_heterogeneity.py",
        "D2D/tests/test_e4_v2020_adapter.py",
        "D2D/tests/test_e4_v2020_full_pool.py",
        "scripts/run_e4_validation_tmux.sh",
        "docs/job-id/E4-HETEROGENEITY-V1-CONTRACT.md",
        "docs/job-id/E4-ALIBABA-V2020-CALIBRATION-CONTRACT.md",
        "docs/job-id/E4-ALIBABA-V2020-FORMAL-CONTRACT.md",
        "docs/job-id/E4-V2020-FULL-POOL-V2018-MULTI-DAG-CONTRACT.md",
        "docs/job-id/ENVIRONMENT-CONTRACT.md",
        "docs/adr/0004-origin-aware-whole-job-placement.md",
    )
    result = {}
    for relative in relative_paths:
        path = REPO_ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(f"required E4 source is missing: {relative}")
        result[relative] = _sha256_file(path)
    return result


def _select_names(raw: str, allowed: Sequence[str], kind: str) -> tuple[str, ...]:
    values = tuple(item.strip() for item in raw.split(",") if item.strip())
    if not values:
        raise ValueError(f"at least one {kind} is required")
    if len(values) != len(set(values)):
        raise ValueError(f"duplicate {kind} names are forbidden")
    unknown = set(values) - set(allowed)
    if unknown:
        raise ValueError(f"unknown {kind}: {sorted(unknown)}")
    return values


def run_suite(args: argparse.Namespace) -> dict[str, Any]:
    output = Path(args.output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    for claimed in (output / "manifest.json", output / "results.csv"):
        if claimed.exists():
            raise FileExistsError(f"refusing to overwrite claimed suite: {claimed}")
    warmup = int(args.warmup_slots)
    measurement = int(args.measurement_slots)
    drain = int(args.drain_slots)
    if warmup < 0 or measurement <= 0 or drain < 0:
        raise ValueError("warmup/drain must be non-negative and measurement positive")
    heterogeneity_mode = str(
        getattr(args, "heterogeneity_mode", "off")).strip().lower()
    if heterogeneity_mode not in HETEROGENEITY_MODES:
        raise ValueError(
            f"unknown heterogeneity mode {heterogeneity_mode!r}; "
            f"expected one of {HETEROGENEITY_MODES}")
    configured_profile_seeds = {
        "job_profile_seed": _nonnegative_seed(
            "job_profile_seed",
            getattr(args, "job_profile_seed", DEFAULT_JOB_PROFILE_SEED)),
        "device_profile_seed": _nonnegative_seed(
            "device_profile_seed",
            getattr(args, "device_profile_seed", DEFAULT_DEVICE_PROFILE_SEED)),
        "network_profile_seed": _nonnegative_seed(
            "network_profile_seed",
            getattr(args, "network_profile_seed", DEFAULT_NETWORK_PROFILE_SEED)),
    }
    v2020_artifact = None
    v2020_full_pool: V2020FullPoolCalibration | None = None
    v2018_pool: V2018DAGPool | None = None
    v2018_records: tuple[V2018DAGRecord, ...] = ()
    v2018_catalog: dict[str, Any] | None = None
    v2018_catalog_path: Path | None = None
    source_group_audit: dict[str, Any] | None = None
    source_group_audit_path: Path | None = None
    v2020_full_pool_manifest_snapshot_path: Path | None = None
    v2020_profile_index_snapshot_path: Path | None = None
    v2020_profile_provenance_snapshot_path: Path | None = None
    v2018_source_library_snapshot_path: Path | None = None
    v2018_source_manifest_snapshot_path: Path | None = None
    v2020_device_sampling = str(
        getattr(args, "v2020_device_sampling", "coverage"))
    v2020_association_mode = str(
        getattr(args, "v2020_association_mode", "correlated"))
    if heterogeneity_mode == "v2020-aux-v1":
        v2020_artifact = build_v2020_calibration(
            getattr(args, "v2020_data_dir", str(DEFAULT_V2020_DATA_DIR)),
            weighting=str(getattr(args, "v2020_weighting", "trace")),
        )
    elif heterogeneity_mode == "v2020-full-pool-v2018-v1":
        full_pool_dir = getattr(args, "v2020_full_pool_dir", None)
        v2018_lib = getattr(args, "v2018_dag_lib", None)
        v2018_manifest_arg = getattr(args, "v2018_manifest", None)
        if not full_pool_dir or not v2018_lib or not v2018_manifest_arg:
            raise ValueError(
                "full-pool mode requires --v2020-full-pool-dir and "
                "--v2018-dag-lib and --v2018-manifest")
        profile_split = str(getattr(args, "v2020_profile_split", "validation"))
        v2020_full_pool = load_v2020_full_pool(
            full_pool_dir,
            profile_split=profile_split,
            weighting=str(getattr(args, "v2020_weighting", "trace")),
        )
        source_group_audit = source_group_audit_payload(full_pool_dir)
        source_group_audit_path = (
            output / "profiles" / "v2020-source-group-audit.json")
        _atomic_json(source_group_audit_path, source_group_audit)
        full_pool_root = Path(full_pool_dir).expanduser().resolve()
        v2020_full_pool_manifest_snapshot_path = (
            output / "profiles" / "v2020-full-pool-source-manifest.json")
        v2020_profile_provenance_snapshot_path = (
            output / "profiles" / "v2020-profile-provenance.csv")
        v2020_profile_index_snapshot_path = (
            output / "profiles" / "v2020-profile-index.json")
        shutil.copyfile(
            full_pool_root / "manifest.json",
            v2020_full_pool_manifest_snapshot_path)
        shutil.copyfile(
            full_pool_root / "profile_provenance.csv",
            v2020_profile_provenance_snapshot_path)
        shutil.copyfile(
            full_pool_root / "profile_index.json",
            v2020_profile_index_snapshot_path)
        if (_sha256_file(v2020_full_pool_manifest_snapshot_path)
                != v2020_full_pool.manifest.manifest_sha256
                or _sha256_file(v2020_profile_provenance_snapshot_path)
                != v2020_full_pool.manifest.provenance_sha256
                or _sha256_file(v2020_profile_index_snapshot_path)
                != v2020_full_pool.manifest.profile_index_sha256):
            raise RuntimeError("v2020 full-pool provenance changed while snapshotting")
        v2018_pool = V2018DAGPool.from_pickle(
            v2018_lib,
            manifest_path=v2018_manifest_arg,
        )
        if (v2018_pool.source_manifest_sha256 is None
                or v2018_pool.source_manifest_path is None):
            raise RuntimeError("v2018 source manifest provenance is missing")
        source_manifest = Path(v2018_manifest_arg).expanduser().resolve()
        suffix = source_manifest.suffix.lower()
        if not suffix or len(suffix) > 16:
            suffix = ".bin"
        v2018_source_manifest_snapshot_path = (
            output / "profiles" / f"v2018-source-manifest{suffix}")
        v2018_source_library_snapshot_path = (
            output / "profiles" / "v2018-dag-lib.pkl")
        v2018_source_manifest_snapshot_path.parent.mkdir(
            parents=True, exist_ok=True)
        shutil.copyfile(source_manifest, v2018_source_manifest_snapshot_path)
        shutil.copyfile(
            Path(v2018_lib).expanduser().resolve(),
            v2018_source_library_snapshot_path)
        if (_sha256_file(v2018_source_manifest_snapshot_path)
                != v2018_pool.source_manifest_sha256):
            raise RuntimeError("v2018 source manifest changed while snapshotting")
        if (_sha256_file(v2018_source_library_snapshot_path)
                != v2018_pool.source_sha256):
            raise RuntimeError("v2018 DAG library changed while snapshotting")
        selection_seed = _nonnegative_seed(
            "v2018_selection_seed",
            getattr(args, "v2018_selection_seed", DEFAULT_V2018_SELECTION_SEED))
        max_per_stratum = int(getattr(args, "v2018_max_per_stratum", 2))
        v2018_records, selection = v2018_pool.select_stratified(
            strata=DEFAULT_V2018_STRATA,
            max_per_stratum=max_per_stratum,
            seed=selection_seed,
        )
        if len(v2018_records) < 2 or len({
                row.topology_sha256 for row in v2018_records}) < 2:
            raise ValueError(
                "full-pool validation requires at least two distinct v2018 DAGs")
        mapping_controls = {
            "base_cpu_slots": float(getattr(args, "v2018_base_cpu_slots", 4.0)),
            "base_gpu_slots": float(getattr(args, "v2018_base_gpu_slots", 4.0)),
            "base_memory": float(getattr(args, "v2018_base_memory", 0.25)),
            "global_cpu_scale": float(
                getattr(args, "v2018_global_cpu_scale", 1.0)),
            "global_gpu_scale": float(
                getattr(args, "v2018_global_gpu_scale", 1.0)),
            "memory_scale": float(getattr(args, "v2018_memory_scale", 1.0)),
        }
        runtime_dags = tuple(
            row.to_e4_dag(**mapping_controls) for row in v2018_records)
        v2018_catalog = v2018_pool.manifest(
            v2018_records, seed=selection_seed,
            selection_summary=selection)
        v2018_catalog.pop("catalog_semantic_sha256", None)
        v2018_source = dict(v2018_catalog["source"])
        v2018_source.update({
            "manifest_snapshot_path": str(
                v2018_source_manifest_snapshot_path.relative_to(output)),
            "manifest_snapshot_sha256": v2018_pool.source_manifest_sha256,
            "library_snapshot_path": str(
                v2018_source_library_snapshot_path.relative_to(output)),
            "library_snapshot_sha256": v2018_pool.source_sha256,
        })
        v2018_catalog["source"] = v2018_source
        v2018_catalog.update({
            "mapping_controls": mapping_controls,
            "e4_dags": [row.to_dict() for row in runtime_dags],
            "v2020_full_pool_manifest_sha256": (
                v2020_full_pool.manifest.manifest_sha256),
            "v2020_full_pool_semantic_sha256": (
                v2020_full_pool.semantic_sha256),
            "v2020_profile_split": profile_split,
            "v2020_weighting": v2020_full_pool.artifact.weighting,
            "source_group_disjoint": True,
            "source_group_audit_semantic_sha256": (
                source_group_audit["semantic_sha256"]),
            "row_level_trace_join": False,
        })
        v2018_catalog["catalog_semantic_sha256"] = _semantic_sha(v2018_catalog)
        v2018_catalog_path = output / "profiles" / "v2018-dag-catalog.json"
        _atomic_json(v2018_catalog_path, v2018_catalog)
    v2020_slot_seconds = float(
        getattr(args, "v2020_slot_seconds", 300.0))
    v2020_phase_offset_seconds = float(
        getattr(args, "v2020_phase_offset_seconds", 0.0))
    v2020_rate_schedule = None
    v2020_window_rate_mean = None
    arrival_artifact = (
        v2020_artifact if v2020_artifact is not None else
        (None if v2020_full_pool is None else v2020_full_pool.artifact))
    if arrival_artifact is not None:
        raw_schedule = arrival_multipliers(
            arrival_artifact,
            warmup + measurement,
            slot_seconds=v2020_slot_seconds,
            phase_offset_seconds=v2020_phase_offset_seconds,
        )
        v2020_window_rate_mean = math.fsum(raw_schedule) / len(raw_schedule)
        if v2020_window_rate_mean <= 0.0:
            raise ValueError("v2020 arrival window has no positive intensity")
        v2020_rate_schedule = tuple(
            value / v2020_window_rate_mean for value in raw_schedule)
    scenario_names = _select_names(args.scenarios, SCENARIO_NAMES, "scenario")
    policy_names = _select_names(args.policies, POLICY_NAMES, "policy")
    scenarios_by_name = {item.name: item for item in build_scenarios()}
    required_drain = max(
        max(scenarios_by_name[name].deadline_budget) for name in scenario_names)
    if drain < required_drain:
        raise ValueError(
            f"drain_slots={drain} is shorter than the selected maximum "
            f"deadline budget {required_drain}")
    arrival_horizon = warmup + measurement
    closeout_horizon = arrival_horizon + drain
    dag = build_validation_dag()
    dags = (
        tuple(row.to_e4_dag(**v2018_catalog["mapping_controls"])
              for row in v2018_records)
        if v2018_catalog is not None else (dag,))
    rows: list[dict[str, Any]] = []
    results_manifest: list[dict[str, Any]] = []
    scenario_manifest: list[dict[str, Any]] = []
    formal_mode = heterogeneity_mode == "v2020-full-pool-v2018-v1"
    v2018_pairing_seed = _nonnegative_seed(
        "v2018_pairing_seed",
        getattr(args, "v2018_pairing_seed", DEFAULT_V2018_PAIRING_SEED))

    for scenario_name in scenario_names:
        scenario = scenarios_by_name[scenario_name]
        base_config = _build_config(scenario, warmup, measurement)
        bundle = _resolve_scenario_heterogeneity(
            base_config,
            mode=heterogeneity_mode,
            v2020_artifact=v2020_artifact,
            v2020_formal_artifact=(
                None if v2020_full_pool is None
                else v2020_full_pool.artifact),
            v2020_device_sampling=v2020_device_sampling,
            v2020_association_mode=v2020_association_mode,
            **configured_profile_seeds,
        )
        config = bundle.config
        heterogeneity = _persist_heterogeneity_artifacts(
            bundle, output, scenario.name)
        if v2020_rate_schedule is not None:
            heterogeneity["generation"].update({
                "slot_seconds": v2020_slot_seconds,
                "phase_offset_seconds": v2020_phase_offset_seconds,
                "window_raw_relative_rate_mean": v2020_window_rate_mean,
                "normalized_schedule_mean": (
                    math.fsum(v2020_rate_schedule)
                    / len(v2020_rate_schedule)),
                "normalized_schedule_sha256": _semantic_sha(
                    list(v2020_rate_schedule)),
            })
        problem = _reference_problem(
            scenario, config, dags if formal_mode else dag)
        reference = problem.solve()
        lambdas = reference.lambda_i(scenario.eta, scenario.origin_shares)
        lambda_total = sum(lambdas)
        if not math.isclose(
                lambda_total, scenario.eta * reference.lambda_ref,
                rel_tol=1e-10, abs_tol=1e-12):
            raise RuntimeError("scenario lambda_i values do not reconstruct eta * Lambda_ref")
        dag_reference = ({
            "dags": [row.to_dict() for row in dags],
            "dag_catalog_semantic_sha256": (
                None if v2018_catalog is None
                else v2018_catalog["catalog_semantic_sha256"]),
            "dag_distribution": "uniform-independent-sha256-v1",
        } if formal_mode else {
            "dag": dag.to_dict(),
            "dag_sha256": _semantic_sha(dag.to_dict()),
            "dag_distribution": "singleton",
        })
        reference_payload = {
            "format": "e4-reference-capacity-artifact-v3",
            "construction": {
                "scenario_name": scenario.name,
                "scenario_spec_sha256": _semantic_sha(scenario.payload()),
                **dag_reference,
                "payload_distribution": "uniform_discrete",
                "input_bits_choices": list(scenario.input_bits),
                "output_bits_choices": list(scenario.output_bits),
                "within_device_resource_rule": "min_busy_slots_then_resource_id",
                "memory_time_rule": "operation_memory_demand_times_selected_busy_slots",
                "heterogeneity": _heterogeneity_summary(heterogeneity),
                "job_profile_reference_rule": {
                    "lambda_ref_multiplier": 1.0,
                    "panel_normalization": (
                        "mean CPU work, GPU work, and memory multipliers equal 1"),
                    "approximation": (
                        "Lambda_ref applies the mean multiplier before integer "
                        "ceilings; ceil nonlinearity is not averaged exactly"),
                    "runtime": (
                        "each admitted Job uses its resolved immutable work and "
                        "memory multipliers exactly"),
                },
                "transfer_slots": (
                    "link_latency_slots + ceil(bits/rate); zero bits and "
                    "local routes use zero"),
                "solver": {
                    "library": "scipy.optimize.linprog",
                    "method": "highs",
                    "scipy_version": importlib.metadata.version("scipy"),
                },
            },
            "problem": problem.semantic_payload(),
            "result": {
                "lambda_ref": reference.lambda_ref,
                "flows": [list(row) for row in reference.flows],
                "semantic_sha256": reference.semantic_sha256,
                "solver_status": reference.solver_status,
                "solver_message": reference.solver_message,
            },
        }
        reference_sha = _semantic_sha(reference_payload)
        reference_path = output / "reference" / f"{scenario.name}.json"
        _atomic_json(reference_path, reference_payload)
        tape = E4ArrivalTape.generate(
            lambdas=lambdas,
            horizon=arrival_horizon,
            seed=int(args.seed),
            dag_ids=((dags[0].dag_id,) if formal_mode else (dag.dag_id,)),
            deadline_budget=scenario.deadline_budget,
            input_bits=scenario.input_bits,
            output_bits=scenario.output_bits,
            job_profile_seed=(
                bundle.job_profile_seed
                if bundle.mode == "causal-v1" else None),
            arrival_rate_multipliers=v2020_rate_schedule,
        )
        if bundle.mode == "v2020-aux-v1":
            if bundle.v2020_artifact is None or bundle.job_profile_seed is None:
                raise RuntimeError("v2020 Job profile tape inputs are incomplete")
            tape = apply_v2020_job_profiles_to_tape(
                tape, bundle.v2020_artifact, seed=bundle.job_profile_seed)
        elif formal_mode:
            if (v2020_full_pool is None or v2018_pool is None
                    or v2018_catalog is None or v2018_catalog_path is None
                    or source_group_audit is None
                    or source_group_audit_path is None
                    or bundle.job_profile_seed is None):
                raise RuntimeError("full-pool runtime inputs are incomplete")
            if not tape.offers:
                raise RuntimeError("full-pool validation produced an empty Job tape")
            tape = apply_v2020_formal_job_profiles_to_tape(
                tape, v2020_full_pool.artifact,
                seed=bundle.job_profile_seed)
            resolved_profiles = tuple(draw_v2020_formal_job_profile(
                v2020_full_pool.artifact, offer.job_id,
                seed=bundle.job_profile_seed) for offer in tape.offers)
            pairs = pair_tape_jobs_with_v2018_dags(
                v2018_records, resolved_profiles,
                seed=v2018_pairing_seed,
                job_ids=tuple(offer.job_id for offer in tape.offers),
            )
            if len({row.dag_id for row in pairs}) < 2:
                raise RuntimeError(
                    "bounded validation tape did not exercise multiple v2018 DAGs")
            tape = apply_pairing_to_tape(tape, pairs)
            pairing = V2018V2020PairingManifest(
                pairing_seed=v2018_pairing_seed,
                v2018_source_sha256=v2018_pool.source_sha256,
                v2018_manifest_sha256=v2018_pool.source_manifest_sha256,
                v2020_artifact_semantic_sha256=(
                    v2020_full_pool.artifact.semantic_sha256),
                pairs=pairs,
                job_tape=tuple(offer.to_dict(include_profile=True)
                               for offer in tape.offers),
                dag_selection_manifest=v2018_catalog,
            )
            pairing_path = (
                output / "profiles" /
                f"{scenario.name}.v2018-v2020-pairing.json")
            pairing.save(pairing_path)
            if V2018V2020PairingManifest.load(pairing_path) != pairing:
                raise RuntimeError("persisted v2018/v2020 pairing changed")
            heterogeneity["source_group_audit"] = {
                "format": source_group_audit["format"],
                "path": str(source_group_audit_path.relative_to(output)),
                "file_sha256": _sha256_file(source_group_audit_path),
                "semantic_sha256": source_group_audit["semantic_sha256"],
                "manifest_sha256": v2020_full_pool.manifest.manifest_sha256,
                "manifest_semantic_sha256": (
                    v2020_full_pool.manifest.semantic_sha256),
                "eligible_rows": v2020_full_pool.manifest.eligible_rows,
                "split_counts": dict(
                    v2020_full_pool.manifest.split_counts),
                "split_group_counts": dict(
                    v2020_full_pool.manifest.split_group_counts),
                "source_group_disjoint": True,
                "full_pool_manifest_path": str(
                    v2020_full_pool_manifest_snapshot_path.relative_to(output)),
                "profile_provenance_path": str(
                    v2020_profile_provenance_snapshot_path.relative_to(output)),
                "profile_provenance_file_sha256": (
                    v2020_full_pool.manifest.provenance_sha256),
                "profile_index_path": str(
                    v2020_profile_index_snapshot_path.relative_to(output)),
                "profile_index_file_sha256": (
                    v2020_full_pool.manifest.profile_index_sha256),
            }
            heterogeneity["multi_dag"] = {
                "format": v2018_catalog["format"],
                "path": str(v2018_catalog_path.relative_to(output)),
                "file_sha256": _sha256_file(v2018_catalog_path),
                "semantic_sha256": (
                    v2018_catalog["catalog_semantic_sha256"]),
                "selected_count": len(dags),
                "assignment": "independent-deterministic-hash-v1",
                "source_manifest_path": str(
                    v2018_source_manifest_snapshot_path.relative_to(output)),
                "source_manifest_file_sha256": (
                    v2018_pool.source_manifest_sha256),
                "source_library_path": str(
                    v2018_source_library_snapshot_path.relative_to(output)),
                "source_library_file_sha256": v2018_pool.source_sha256,
            }
            heterogeneity["pairing"] = {
                "format": pairing.to_dict()["format"],
                "seed": v2018_pairing_seed,
                "path": str(pairing_path.relative_to(output)),
                "file_sha256": _sha256_file(pairing_path),
                "semantic_sha256": pairing.semantic_sha256,
                "row_level_trace_join": False,
            }
        heterogeneity_sha = _semantic_sha(heterogeneity)
        scenario_payload = {
            **scenario.payload(),
            **({
                "dags": [row.to_dict() for row in dags],
                "dag_catalog_semantic_sha256": (
                    v2018_catalog["catalog_semantic_sha256"]),
            } if formal_mode else {"dag": dag.to_dict()}),
            "environment_config": config.fingerprint_payload(),
            "environment_config_sha256": _semantic_sha(config.fingerprint_payload()),
            "heterogeneity": heterogeneity,
            "heterogeneity_sha256": heterogeneity_sha,
            "lambda_ref": reference.lambda_ref,
            "lambda_i": list(lambdas),
            "lambda_total": lambda_total,
            "reference_sha256": reference_sha,
            "arrival_horizon": arrival_horizon,
            "closeout_horizon": closeout_horizon,
            "outcome_cohort": f"offers in [0,{arrival_horizon})",
            "environment_seed": int(args.seed),
        }
        scenario_sha = _semantic_sha(scenario_payload)
        tape_path = output / "tapes" / f"{scenario.name}.npz"
        tape.save(tape_path)
        reloaded = E4ArrivalTape.load(tape_path)
        if reloaded.semantic_sha256 != tape.semantic_sha256:
            raise RuntimeError("persisted E4 tape semantic hash changed on reload")
        if bundle.mode in {
                "causal-v1", "v2020-aux-v1",
                "v2020-full-pool-v2018-v1"}:
            tape_profile = reloaded.semantic_payload().get("job_profile")
            expected_profile = heterogeneity["job_profile"]["payload"]
            if tape_profile != expected_profile:
                raise RuntimeError(
                    "persisted Job profile metadata changed on tape reload")
            _assert_profiled_offers_have_feasible_paths(
                config, dags if formal_mode else dag, reloaded.offers)
        elif reloaded.has_job_profiles:
            raise RuntimeError("heterogeneity-off tape unexpectedly has Job profiles")
        tape_file_sha = _sha256_file(tape_path)
        scenario_manifest.append({
            "name": scenario.name,
            "scenario_sha256": scenario_sha,
            **({
                "dags": [row.to_dict() for row in dags],
                "dag_catalog_semantic_sha256": (
                    v2018_catalog["catalog_semantic_sha256"]),
            } if formal_mode else {}),
            "eta": scenario.eta,
            "lambda_ref": reference.lambda_ref,
            "lambda_i": list(lambdas),
            "lambda_total": lambda_total,
            "reference_path": str(reference_path.relative_to(output)),
            "reference_sha256": reference_sha,
            "heterogeneity": heterogeneity,
            "heterogeneity_sha256": heterogeneity_sha,
            "tape_path": str(tape_path.relative_to(output)),
            "tape_semantic_sha256": tape.semantic_sha256,
            "tape_file_sha256": tape_file_sha,
            "offered_jobs_on_tape": len(tape.offers),
        })

        scenario_policy_seed = _policy_seed(
            args.policy_seed, SCENARIO_NAMES.index(scenario.name))
        for policy_name in policy_names:
            policy = make_policy(policy_name, policy_seed=scenario_policy_seed)
            env = E4Environment(config, dags if formal_mode else (dag,), tape=reloaded)
            result = run_episode(
                env, policy, closeout_horizon,
                max_decisions_per_boundary=int(args.max_decisions_per_boundary))
            if reloaded.semantic_sha256 != tape.semantic_sha256:
                raise RuntimeError("a policy mutated the shared scenario tape")
            result_payload = {
                "format": RESULT_FORMAT,
                "contract_version": CONTRACT_VERSION,
                "scenario": scenario_payload,
                "scenario_sha256": scenario_sha,
                "policy": policy_name,
                "policy_description": POLICY_DESCRIPTIONS[policy_name],
                "coordinator": policy.coordinator,
                "policy_seed": scenario_policy_seed,
                "tape_semantic_sha256": tape.semantic_sha256,
                "tape_file_sha256": tape_file_sha,
                "reference_sha256": reference_sha,
                "result": result,
            }
            deterministic_result = dict(result)
            deterministic_result.pop("runtime_seconds", None)
            result_semantic_sha = _semantic_sha({
                "format": RESULT_FORMAT,
                "contract_version": CONTRACT_VERSION,
                "scenario_sha256": scenario_sha,
                "policy": policy_name,
                "policy_seed": scenario_policy_seed,
                "tape_semantic_sha256": tape.semantic_sha256,
                "reference_sha256": reference_sha,
                "result": deterministic_result,
            })
            result_payload["result_semantic_sha256"] = result_semantic_sha
            result_path = output / "results" / f"{scenario.name}__{policy_name}.json"
            _atomic_json(result_path, result_payload)
            result_sha = _sha256_file(result_path)
            results_manifest.append({
                "scenario": scenario.name,
                "policy": policy_name,
                "path": str(result_path.relative_to(output)),
                "sha256": result_sha,
                "result_semantic_sha256": result_semantic_sha,
                "tape_semantic_sha256": tape.semantic_sha256,
                "tape_file_sha256": tape_file_sha,
                "heterogeneity_sha256": heterogeneity_sha,
                "profile_sha256": {
                    name: (
                        None if heterogeneity[name] is None
                        else heterogeneity[name]["semantic_sha256"])
                    for name in (
                        "job_profile", "device_profile", "network_profile")
                },
                "action_trace_sha256": result["action_trace_sha256"],
            })
            rows.append(_result_row(
                scenario, policy_name, policy.coordinator,
                int(args.seed), scenario_policy_seed, warmup, measurement, drain,
                lambdas, reference.lambda_ref, tape.semantic_sha256, tape_file_sha,
                reference_sha, scenario_sha, heterogeneity, result,
                n_operations=max(row.n_operations for row in dags)))

    for scenario_name in scenario_names:
        hashes = {
            item["tape_semantic_sha256"] for item in results_manifest
            if item["scenario"] == scenario_name}
        if len(hashes) != 1:
            raise RuntimeError("policies in one scenario did not share exactly one tape hash")
        heterogeneity_hashes = {
            item["heterogeneity_sha256"] for item in results_manifest
            if item["scenario"] == scenario_name}
        if len(heterogeneity_hashes) != 1:
            raise RuntimeError(
                "policies in one scenario did not share one heterogeneity profile")

    summary_json = output / "results.json"
    results_csv = output / "results.csv"
    _atomic_json(summary_json, {"format": SUITE_FORMAT, "rows": rows})
    _atomic_csv(results_csv, rows)
    artifact_hashes = {
        "results.json": _sha256_file(summary_json),
        "results.csv": _sha256_file(results_csv),
    }
    for launcher_artifact in (
            "command.sh", "preflight.log", "source-files.sha256",
            "source-snapshot.tar", "source-snapshot.sha256"):
        launcher_path = output / launcher_artifact
        if launcher_path.is_file():
            artifact_hashes[launcher_artifact] = _sha256_file(launcher_path)
    for row in (*scenario_manifest, *results_manifest):
        relative = row.get("path") or row.get("reference_path")
        if relative:
            artifact_hashes[str(relative)] = _sha256_file(output / relative)
        tape_relative = row.get("tape_path")
        if tape_relative:
            artifact_hashes[str(tape_relative)] = _sha256_file(output / tape_relative)
        heterogeneity_value = row.get("heterogeneity")
        if isinstance(heterogeneity_value, Mapping):
            for profile_name in (
                    "job_profile", "device_profile", "network_profile",
                    "multi_dag", "pairing"):
                profile = heterogeneity_value.get(profile_name)
                if isinstance(profile, Mapping) and profile.get("path"):
                    profile_path = str(profile["path"])
                    artifact_hashes[profile_path] = _sha256_file(
                        output / profile_path)
            audit_record = heterogeneity_value.get("source_group_audit")
            if isinstance(audit_record, Mapping) and audit_record.get("path"):
                audit_path = str(audit_record["path"])
                artifact_hashes[audit_path] = _sha256_file(output / audit_path)
    if v2018_source_manifest_snapshot_path is not None:
        source_manifest_relative = str(
            v2018_source_manifest_snapshot_path.relative_to(output))
        artifact_hashes[source_manifest_relative] = _sha256_file(
            v2018_source_manifest_snapshot_path)
    if v2020_full_pool_manifest_snapshot_path is not None:
        full_pool_manifest_relative = str(
            v2020_full_pool_manifest_snapshot_path.relative_to(output))
        artifact_hashes[full_pool_manifest_relative] = _sha256_file(
            v2020_full_pool_manifest_snapshot_path)
    if v2020_profile_provenance_snapshot_path is not None:
        profile_provenance_relative = str(
            v2020_profile_provenance_snapshot_path.relative_to(output))
        artifact_hashes[profile_provenance_relative] = _sha256_file(
            v2020_profile_provenance_snapshot_path)
    if v2020_profile_index_snapshot_path is not None:
        profile_index_relative = str(
            v2020_profile_index_snapshot_path.relative_to(output))
        artifact_hashes[profile_index_relative] = _sha256_file(
            v2020_profile_index_snapshot_path)
    if v2018_source_library_snapshot_path is not None:
        source_library_relative = str(
            v2018_source_library_snapshot_path.relative_to(output))
        artifact_hashes[source_library_relative] = _sha256_file(
            v2018_source_library_snapshot_path)

    active_profile_seeds = (
        configured_profile_seeds
        if heterogeneity_mode != "off" else {
            "job_profile_seed": None,
            "device_profile_seed": None,
            "network_profile_seed": None,
        })
    energy_evidence = (
        {
            "regime": "non_binding_static_battery",
            "initial_energy_per_device": 1000000.0,
            "energy_arrival_per_slot": 0.0,
            "claim": (
                "this matrix stresses arrival, topology, rate, and deadlines; "
                "energy behavior is contract-tested, not scenario-stressed"),
        }
        if heterogeneity_mode == "off" else {
            "regime": "frozen_causal_v1_device_profile",
            "claim": (
                "device energy values are generated once from the explicit "
                "profile seed and reused by every policy in the scenario"),
        })

    manifest = {
        "format": SUITE_FORMAT,
        "contract_version": CONTRACT_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
        "git": _git_metadata(),
        "runtime": _runtime_metadata(),
        "source_sha256": _source_hashes(),
        "dag": (v2018_catalog if formal_mode else dag.to_dict()),
        "dag_sha256": (
            v2018_catalog["catalog_semantic_sha256"] if formal_mode
            else _semantic_sha(dag.to_dict())),
        "configuration": {
            "environment_seed": int(args.seed),
            "policy_seed_base": int(args.policy_seed),
            "heterogeneity": {
                "format": HETEROGENEITY_FORMAT,
                "mode": heterogeneity_mode,
                "seeds": active_profile_seeds,
                **({} if v2020_artifact is None else {
                    "v2020": {
                        "format": E4_V2020_CALIBRATION_FORMAT,
                        "profile_source": PROFILE_SOURCE_V2020,
                        "weighting": v2020_artifact.weighting,
                        "semantic_sha256": v2020_artifact.semantic_sha256,
                        "source_manifest_sha256": (
                            v2020_artifact.source_manifest_sha256),
                        "device_sampling": v2020_device_sampling,
                        "device_association_mode": v2020_association_mode,
                        "slot_seconds": v2020_slot_seconds,
                        "phase_offset_seconds": v2020_phase_offset_seconds,
                        "normalized_schedule_sha256": _semantic_sha(
                            list(v2020_rate_schedule or ())),
                    }}),
                **({} if v2020_full_pool is None else {
                    "v2020": {
                        "format": E4_V2020_FORMAL_FORMAT,
                        "profile_source": PROFILE_SOURCE_V2020_FORMAL,
                        "profile_split": (
                            v2020_full_pool.artifact.profile_split),
                        "weighting": v2020_full_pool.artifact.weighting,
                        "semantic_sha256": (
                            v2020_full_pool.artifact.semantic_sha256),
                        "source_manifest_sha256": (
                            v2020_full_pool.artifact.source_manifest_sha256),
                        "full_pool_manifest_sha256": (
                            v2020_full_pool.manifest.manifest_sha256),
                        "full_pool_semantic_sha256": (
                            v2020_full_pool.semantic_sha256),
                        "source_group_disjoint": True,
                        "device_sampling": v2020_device_sampling,
                        "device_association_mode": v2020_association_mode,
                        "slot_seconds": v2020_slot_seconds,
                        "phase_offset_seconds": v2020_phase_offset_seconds,
                        "normalized_schedule_sha256": _semantic_sha(
                            list(v2020_rate_schedule or ())),
                        "v2018_source_sha256": v2018_pool.source_sha256,
                        "v2018_manifest_sha256": (
                            v2018_pool.source_manifest_sha256),
                        "v2018_selection_seed": selection_seed,
                        "v2018_max_per_stratum": max_per_stratum,
                        "v2018_catalog_semantic_sha256": (
                            v2018_catalog["catalog_semantic_sha256"]),
                        "v2018_pairing_seed": v2018_pairing_seed,
                    }}),
            },
            "warmup_slots": warmup,
            "measurement_slots": measurement,
            "drain_slots": drain,
            "arrival_horizon": arrival_horizon,
            "closeout_horizon": closeout_horizon,
            "outcome_cohort": f"offers in [0,{arrival_horizon})",
            "occupancy_window": f"[{warmup},{arrival_horizon})",
            "scenarios": list(scenario_names),
            "policies": list(policy_names),
            "policy_descriptions": {
                name: POLICY_DESCRIPTIONS[name] for name in policy_names},
            "max_decisions_per_boundary": int(args.max_decisions_per_boundary),
            "energy_evidence_boundary": energy_evidence,
        },
        "scenarios": scenario_manifest,
        "results": results_manifest,
        "artifact_sha256": dict(sorted(artifact_hashes.items())),
    }
    stable_scenarios = [{
        "name": item["name"],
        "scenario_sha256": item["scenario_sha256"],
        "reference_sha256": item["reference_sha256"],
        "tape_semantic_sha256": item["tape_semantic_sha256"],
        "offered_jobs_on_tape": item["offered_jobs_on_tape"],
    } for item in manifest["scenarios"]]
    stable_results = [{
        "scenario": item["scenario"],
        "policy": item["policy"],
        "result_semantic_sha256": item["result_semantic_sha256"],
        "tape_semantic_sha256": item["tape_semantic_sha256"],
        "action_trace_sha256": item["action_trace_sha256"],
    } for item in manifest["results"]]
    manifest["suite_semantic_sha256"] = _semantic_sha({
        "contract_version": manifest["contract_version"],
        "source_sha256": manifest["source_sha256"],
        "dag_sha256": manifest["dag_sha256"],
        "configuration": manifest["configuration"],
        "scenarios": stable_scenarios,
        "results": stable_results,
    })
    manifest_path = output / "manifest.json"
    _atomic_json(manifest_path, manifest)
    manifest_file_sha = _sha256_file(manifest_path)
    (output / "manifest.sha256").write_text(
        f"{manifest_file_sha}  manifest.json\n", encoding="ascii")
    print(json.dumps({
        "manifest": str(manifest_path),
        "manifest_sha256": manifest_file_sha,
        "suite_semantic_sha256": manifest["suite_semantic_sha256"],
        "rows": len(rows),
    }, sort_keys=True))
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run matched E4 whole-job placement validation scenarios")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=570000)
    parser.add_argument("--policy-seed", type=int, default=610000)
    parser.add_argument(
        "--heterogeneity-mode", choices=HETEROGENEITY_MODES, default="off")
    parser.add_argument(
        "--job-profile-seed", type=int, default=DEFAULT_JOB_PROFILE_SEED)
    parser.add_argument(
        "--device-profile-seed", type=int, default=DEFAULT_DEVICE_PROFILE_SEED)
    parser.add_argument(
        "--network-profile-seed", type=int,
        default=DEFAULT_NETWORK_PROFILE_SEED)
    parser.add_argument(
        "--v2020-data-dir", default=str(DEFAULT_V2020_DATA_DIR),
        help="frozen curated v2020 directory used by v2020-aux-v1")
    parser.add_argument(
        "--v2020-weighting",
        choices=tuple(dict.fromkeys((*TASK_WEIGHTINGS, *V2020_FORMAL_WEIGHTINGS))),
        default="trace")
    parser.add_argument(
        "--v2020-full-pool-dir",
        help="uncapped source-group-disjoint v2020 full-pool directory")
    parser.add_argument(
        "--v2020-profile-split", choices=V2020_PROFILE_SPLITS,
        default="validation")
    parser.add_argument(
        "--v2020-device-sampling", choices=DEVICE_SAMPLINGS,
        default="coverage")
    parser.add_argument(
        "--v2020-association-mode", choices=ASSOCIATION_MODES,
        default="correlated")
    parser.add_argument(
        "--v2020-slot-seconds", type=float, default=300.0)
    parser.add_argument(
        "--v2020-phase-offset-seconds", type=float, default=0.0)
    parser.add_argument("--v2018-dag-lib")
    parser.add_argument("--v2018-manifest")
    parser.add_argument(
        "--v2018-selection-seed", type=int,
        default=DEFAULT_V2018_SELECTION_SEED)
    parser.add_argument(
        "--v2018-pairing-seed", type=int,
        default=DEFAULT_V2018_PAIRING_SEED)
    parser.add_argument("--v2018-max-per-stratum", type=int, default=2)
    parser.add_argument("--v2018-base-cpu-slots", type=float, default=4.0)
    parser.add_argument("--v2018-base-gpu-slots", type=float, default=4.0)
    parser.add_argument("--v2018-base-memory", type=float, default=0.25)
    parser.add_argument("--v2018-global-cpu-scale", type=float, default=1.0)
    parser.add_argument("--v2018-global-gpu-scale", type=float, default=1.0)
    parser.add_argument("--v2018-memory-scale", type=float, default=1.0)
    parser.add_argument("--warmup-slots", type=int, default=50)
    parser.add_argument("--measurement-slots", type=int, default=200)
    parser.add_argument(
        "--drain-slots", type=int, default=64,
        help="deadline-bounded drain excluded from occupancy (must cover max deadline)")
    parser.add_argument("--scenarios", default=",".join(SCENARIO_NAMES))
    parser.add_argument("--policies", default=",".join(POLICY_NAMES))
    parser.add_argument("--max-decisions-per-boundary", type=int, default=100000)
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_suite(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
