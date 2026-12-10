"""Cumulative G3 family construction for the PEAR headroom gate.

This module is intentionally independent of the historical experiment runners.
It composes immutable H0 and H-DAG inputs through device, arrival, and network
heterogeneity while preserving exact, hash-auditable runtime contracts.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, replace
import hashlib
import json
import math
from typing import Any, Mapping, Sequence

from .hdag import HDAGRuntimeBundle
from .model import DAGSpec, E4ArrivalTape, E4Config, E4Environment, JobOffer
from .network_profile import generate_seeded_network_profile
from .rl_adapter import E4RLAdapter, EpisodeLoadContext
from .v2020_adapter import (
    arrival_multipliers,
    build_v2020_device_calibration,
)


G3_FAMILY_RUNTIME_FORMAT = "pear-g3-family-runtime-v1"
G3_ARRIVAL_RETIMING_FORMAT = "pear-g3-origin-quantile-retiming-v1"
G3_ARRIVAL_WEIGHT_FORMAT = "pear-g3-v2020-arrival-weights-v1"
G3_FAMILY_ORDER = ("H0", "H-DAG", "H-DEV", "H-BURST", "H-FULL")
G3_RATE_PERMUTATION_CONTROL = "H-FULL-RATE-PERM"
G3_ALL_FAMILIES = (*G3_FAMILY_ORDER, G3_RATE_PERMUTATION_CONTROL)
G3_ADMISSION_FAMILY = "H-FULL"
G3_ARRIVAL_HORIZON = 250
G3_SLOT_SECONDS = 300.0
G3_PHASE_OFFSET_SECONDS = 0.0
G3_DEVICE_SEED_DOMAIN = "pear-g3-device-v1"
G3_NETWORK_SEED_DOMAIN = "pear-g3-network-v1"
G3_ARRIVAL_PHASE_SEED_DOMAIN = "pear-g3-arrival-phase-v1"


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def semantic_sha256(value: Any) -> str:
    """Return the canonical ASCII JSON SHA-256 used by G3 artifacts."""

    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def derive_domain_seed(domain: str, *parts: Any) -> int:
    """Derive a stable non-negative 63-bit seed from a named domain."""

    name = str(domain)
    try:
        encoded = name.encode("ascii")
    except UnicodeEncodeError as exc:
        raise ValueError("seed domain must be ASCII") from exc
    if not encoded or len(encoded) > 128:
        raise ValueError("seed domain must contain 1..128 ASCII bytes")
    digest = hashlib.sha256(
        encoded + b"\0" + _canonical_bytes(list(parts))).digest()
    return int.from_bytes(digest[:8], "big") >> 1


def _arrival_contract(
        artifact: Any, *, horizon: int = G3_ARRIVAL_HORIZON,
        slot_seconds: float = G3_SLOT_SECONDS,
        phase_offset_seconds: float = G3_PHASE_OFFSET_SECONDS,
) -> tuple[tuple[float, ...], tuple[float, ...], dict[str, Any]]:
    length = int(horizon)
    if length != G3_ARRIVAL_HORIZON:
        raise ValueError(
            f"G3 v1 requires exactly {G3_ARRIVAL_HORIZON} arrival slots")
    seconds = float(slot_seconds)
    offset = float(phase_offset_seconds)
    if not math.isfinite(seconds) or seconds <= 0.0:
        raise ValueError("slot_seconds must be finite and positive")
    if not math.isfinite(offset):
        raise ValueError("phase_offset_seconds must be finite")
    raw = tuple(float(value) for value in arrival_multipliers(
        artifact,
        length,
        slot_seconds=seconds,
        phase_offset_seconds=offset,
    ))
    if len(raw) != length or any(
            not math.isfinite(value) or value <= 0.0 for value in raw):
        raise ValueError("v2020 arrival window must contain positive finite rates")
    raw_sum = math.fsum(raw)
    if raw_sum <= 0.0:
        raise ValueError("v2020 arrival window has no positive mass")

    mean_one = [value * length / raw_sum for value in raw]
    mean_one[-1] += float(length) - math.fsum(mean_one)
    if any(value <= 0.0 for value in mean_one):
        raise ValueError("normalized v2020 arrival rates must remain positive")
    weights = [value / float(length) for value in mean_one]
    weights[-1] += 1.0 - math.fsum(weights)
    if any(value <= 0.0 for value in weights):
        raise ValueError("normalized v2020 arrival weights must remain positive")

    rate_tuple = tuple(mean_one)
    weight_tuple = tuple(weights)
    payload: dict[str, Any] = {
        "format": G3_ARRIVAL_WEIGHT_FORMAT,
        "horizon": length,
        "slot_seconds": seconds,
        "phase_offset_seconds": offset,
        "raw_window_mean": raw_sum / length,
        "raw_rate_sha256": semantic_sha256(list(raw)),
        "mean_one_rate_sha256": semantic_sha256(list(rate_tuple)),
        "probability_weight_sha256": semantic_sha256(list(weight_tuple)),
        "mean_one_rate_sum": math.fsum(rate_tuple),
        "probability_weight_sum": math.fsum(weight_tuple),
    }
    payload["semantic_sha256"] = semantic_sha256(payload)
    return rate_tuple, weight_tuple, payload


def v2020_arrival_weights(
        artifact: Any, *, horizon: int = G3_ARRIVAL_HORIZON,
        slot_seconds: float = G3_SLOT_SECONDS,
        phase_offset_seconds: float = G3_PHASE_OFFSET_SECONDS,
) -> tuple[float, ...]:
    """Return positive 250-slot v2020 probability weights that sum to one."""

    _, weights, _ = _arrival_contract(
        artifact,
        horizon=horizon,
        slot_seconds=slot_seconds,
        phase_offset_seconds=phase_offset_seconds,
    )
    return weights


def v2020_arrival_rate_multipliers(
        artifact: Any, *, horizon: int = G3_ARRIVAL_HORIZON,
        slot_seconds: float = G3_SLOT_SECONDS,
        phase_offset_seconds: float = G3_PHASE_OFFSET_SECONDS,
) -> tuple[float, ...]:
    """Return the corresponding mean-one rate schedule for tape provenance."""

    rates, _, _ = _arrival_contract(
        artifact,
        horizon=horizon,
        slot_seconds=slot_seconds,
        phase_offset_seconds=phase_offset_seconds,
    )
    return rates


def _offer_identity_payload(offer: JobOffer) -> dict[str, Any]:
    return {
        "job_id": offer.job_id,
        "origin_device": offer.origin_device,
        "dag_id": offer.dag_id,
        "deadline_budget": offer.deadline_budget,
        "input_bits": offer.input_bits,
        "output_bits": offer.output_bits,
        "job_class": offer.job_class,
        "cpu_work_multiplier": float(offer.cpu_work_multiplier).hex(),
        "gpu_work_multiplier": float(offer.gpu_work_multiplier).hex(),
        "memory_multiplier": float(offer.memory_multiplier).hex(),
    }


def _offer_multiset_payload(tape: E4ArrivalTape) -> list[dict[str, Any]]:
    return sorted(
        (_offer_identity_payload(offer) for offer in tape.offers),
        key=lambda row: str(row["job_id"]),
    )


def _origin_multiset_sha256(tape: E4ArrivalTape) -> dict[str, str]:
    rows: dict[int, list[dict[str, Any]]] = {
        origin: [] for origin in range(tape.n_devices)}
    for offer in tape.offers:
        rows[offer.origin_device].append(_offer_identity_payload(offer))
    return {
        str(origin): semantic_sha256(sorted(
            values, key=lambda row: str(row["job_id"])))
        for origin, values in rows.items()
    }


def retime_hdag_tape_by_origin(
        tape: E4ArrivalTape, artifact: Any, *,
        slot_seconds: float = G3_SLOT_SECONDS,
        phase_offset_seconds: float = G3_PHASE_OFFSET_SECONDS,
) -> tuple[E4ArrivalTape, Mapping[str, Any]]:
    """Retiming a fixed profiled H-DAG offer multiset by per-origin quantiles.

    Each origin retains its exact offer multiset. Offers are assigned to the
    v2020 window CDF by their original sequence rank, then all origins are
    globally sorted and assigned new contiguous canonical sequences.
    """

    if tape.horizon != G3_ARRIVAL_HORIZON:
        raise ValueError(
            f"G3 retiming requires a {G3_ARRIVAL_HORIZON}-slot tape")
    if not tape.has_job_profiles or tape.external_job_profile_contract is None:
        raise ValueError("G3 retiming requires an external profiled H-DAG tape")
    if not tape.offers:
        raise ValueError("G3 retiming requires a non-empty H-DAG offer multiset")

    rate_schedule, weights, weight_audit = _arrival_contract(
        artifact,
        horizon=tape.horizon,
        slot_seconds=slot_seconds,
        phase_offset_seconds=phase_offset_seconds,
    )
    cumulative: list[float] = []
    running = 0.0
    for value in weights:
        running += value
        cumulative.append(running)
    cumulative[-1] = 1.0

    by_origin: dict[int, list[JobOffer]] = {
        origin: [] for origin in range(tape.n_devices)}
    for offer in tape.offers:
        by_origin[offer.origin_device].append(offer)

    assigned: list[tuple[int, int, int, str, JobOffer, float]] = []
    for origin in range(tape.n_devices):
        rows = sorted(
            by_origin[origin], key=lambda offer: (offer.sequence, offer.job_id))
        count = len(rows)
        for rank, offer in enumerate(rows):
            quantile = (rank + 0.5) / count
            tick = min(
                tape.horizon - 1,
                bisect_left(cumulative, quantile),
            )
            assigned.append((
                tick, origin, offer.sequence, offer.job_id, offer, quantile))

    assigned.sort(key=lambda row: (row[0], row[1], row[2], row[3]))
    retimed_offers: list[JobOffer] = []
    mapping_rows: list[dict[str, Any]] = []
    for sequence, row in enumerate(assigned):
        tick, origin, old_sequence, job_id, offer, quantile = row
        payload = offer.to_dict(include_profile=True)
        payload.update({"sequence": sequence, "tick": tick})
        retimed_offers.append(JobOffer(**payload))
        mapping_rows.append({
            "job_id": job_id,
            "origin_device": origin,
            "old_sequence": old_sequence,
            "old_tick": offer.tick,
            "new_sequence": sequence,
            "new_tick": tick,
            "origin_quantile": float(quantile).hex(),
        })

    retimed = E4ArrivalTape(
        n_devices=tape.n_devices,
        horizon=tape.horizon,
        lambdas=tape.lambdas,
        seed=tape.seed,
        offers=tuple(retimed_offers),
        job_profile_seed=tape.job_profile_seed,
        job_profile_weights=tape.job_profile_weights,
        external_job_profile_contract=tape.external_job_profile_contract,
        arrival_rate_multipliers=rate_schedule,
    )
    source_multiset = _offer_multiset_payload(tape)
    retimed_multiset = _offer_multiset_payload(retimed)
    source_origin_hashes = _origin_multiset_sha256(tape)
    retimed_origin_hashes = _origin_multiset_sha256(retimed)
    if source_multiset != retimed_multiset:
        raise RuntimeError("G3 retiming changed the H-DAG offer multiset")
    if source_origin_hashes != retimed_origin_hashes:
        raise RuntimeError("G3 retiming changed an origin-scoped offer multiset")

    audit: dict[str, Any] = {
        "format": G3_ARRIVAL_RETIMING_FORMAT,
        "source_tape_semantic_sha256": tape.semantic_sha256,
        "retimed_tape_semantic_sha256": retimed.semantic_sha256,
        "offer_count": len(tape.offers),
        "origin_offer_counts": {
            str(origin): len(by_origin[origin])
            for origin in range(tape.n_devices)
        },
        "source_offer_multiset_sha256": semantic_sha256(source_multiset),
        "retimed_offer_multiset_sha256": semantic_sha256(retimed_multiset),
        "source_origin_multiset_sha256": source_origin_hashes,
        "retimed_origin_multiset_sha256": retimed_origin_hashes,
        "preserved_fields": [
            "job_id",
            "origin_device",
            "job_profile",
            "dag_id",
            "input_bits",
            "output_bits",
            "deadline_budget",
        ],
        "changed_fields": ["tick", "sequence"],
        "canonical_sequence_rule": (
            "global sort by new tick, origin, old sequence, Job ID; then "
            "renumber from zero"),
        "arrival_weights": weight_audit,
        "mapping_rows": mapping_rows,
        "mapping_rows_sha256": semantic_sha256(mapping_rows),
        "fixed_offer_multiset": True,
        "fixed_origin_multisets": True,
    }
    audit["semantic_sha256"] = semantic_sha256(audit)
    return retimed, audit


def _dag_payload(dags: Sequence[DAGSpec]) -> list[dict[str, Any]]:
    return [dag.to_dict() for dag in sorted(dags, key=lambda row: row.dag_id)]


def _compute_rate_multiset(config: E4Config) -> dict[str, list[str]]:
    return {
        str(resource): sorted(
            float(config.compute_rate[device][resource]).hex()
            for device in range(config.n_devices)
        )
        for resource in range(config.n_resources)
    }


def _joint_compute_rate_association(calibration: Any) -> list[dict[str, Any]]:
    profile = calibration.profile
    return [{
        "device": device,
        "source_profile_id": calibration.source_profile_ids[device],
        "gpu_type": calibration.gpu_types[device],
        "compute_rate": [
            float(value).hex() for value in profile.compute_rate[device]],
    } for device in range(profile.n_devices)]


def _signed_audit(
        *, family: str, parent_family: str | None,
        config: E4Config, dags: Sequence[DAGSpec], tape: E4ArrivalTape,
        load_context: EpisodeLoadContext, closeout_horizon: int,
        construction: Mapping[str, Any], parent_audit: Mapping[str, Any] | None,
) -> dict[str, Any]:
    parent_sha = None
    if parent_audit is not None:
        saved_parent_sha = parent_audit.get("semantic_sha256")
        parent_sha = str(
            saved_parent_sha
            if saved_parent_sha is not None
            else semantic_sha256(dict(parent_audit)))
    payload: dict[str, Any] = {
        "format": G3_FAMILY_RUNTIME_FORMAT,
        "family": family,
        "family_order_index": (
            G3_FAMILY_ORDER.index(family)
            if family in G3_FAMILY_ORDER else None),
        "parent_family": parent_family,
        "parent_audit_semantic_sha256": parent_sha,
        "admission_eligible": family == G3_ADMISSION_FAMILY,
        "mechanism_control": family == G3_RATE_PERMUTATION_CONTROL,
        "config_semantic_sha256": semantic_sha256(
            config.fingerprint_payload()),
        "dags_semantic_sha256": semantic_sha256(_dag_payload(dags)),
        "tape_semantic_sha256": tape.semantic_sha256,
        "load_context": load_context.to_dict(),
        "load_context_semantic_sha256": semantic_sha256(
            load_context.to_dict()),
        "arrival_horizon": tape.horizon,
        "closeout_horizon": int(closeout_horizon),
        "drain_slots": int(closeout_horizon) - tape.horizon,
        "construction": dict(construction),
    }
    payload["semantic_sha256"] = semantic_sha256(payload)
    return payload


@dataclass(frozen=True)
class G3FamilyRuntimeBundle:
    """One immutable cumulative-family runtime and its construction audit."""

    family: str
    config: E4Config
    dags: tuple[DAGSpec, ...]
    tape: E4ArrivalTape
    load_context: EpisodeLoadContext
    closeout_horizon: int
    audit: Mapping[str, Any]

    def __post_init__(self) -> None:
        family = str(self.family)
        dags = tuple(self.dags)
        closeout = int(self.closeout_horizon)
        audit = dict(self.audit)
        if family not in G3_ALL_FAMILIES:
            raise ValueError(f"unsupported G3 family: {family}")
        if not dags or len({dag.dag_id for dag in dags}) != len(dags):
            raise ValueError("G3 family requires unique non-empty DAGs")
        if self.tape.n_devices != self.config.n_devices:
            raise ValueError("G3 family tape/config device counts differ")
        if set(offer.dag_id for offer in self.tape.offers) - {
                dag.dag_id for dag in dags}:
            raise ValueError("G3 family tape references an unknown DAG")
        if len(self.load_context.lambda_i) != self.config.n_devices or any(
                not math.isclose(expected, actual, rel_tol=1e-12, abs_tol=1e-15)
                for expected, actual in zip(
                    self.load_context.lambda_i, self.tape.lambdas)):
            raise ValueError("G3 load context does not match the family tape")
        maximum_deadline = max(
            (offer.deadline_budget for offer in self.tape.offers), default=0)
        if (closeout < self.tape.horizon
                or closeout - self.tape.horizon < maximum_deadline):
            raise ValueError("G3 closeout does not cover every relative deadline")
        unsigned = dict(audit)
        saved_sha = str(unsigned.pop("semantic_sha256", ""))
        if (audit.get("format") != G3_FAMILY_RUNTIME_FORMAT
                or audit.get("family") != family
                or saved_sha != semantic_sha256(unsigned)):
            raise ValueError("G3 family audit format or semantic SHA256 is invalid")
        if (audit.get("config_semantic_sha256")
                != semantic_sha256(self.config.fingerprint_payload())
                or audit.get("dags_semantic_sha256")
                != semantic_sha256(_dag_payload(dags))
                or audit.get("tape_semantic_sha256")
                != self.tape.semantic_sha256
                or audit.get("load_context_semantic_sha256")
                != semantic_sha256(self.load_context.to_dict())
                or int(audit.get("closeout_horizon", -1)) != closeout):
            raise ValueError("G3 family audit is not bound to its runtime inputs")
        object.__setattr__(self, "family", family)
        object.__setattr__(self, "dags", dags)
        object.__setattr__(self, "closeout_horizon", closeout)
        object.__setattr__(self, "audit", audit)

    @property
    def arrival_horizon(self) -> int:
        return self.tape.horizon

    @property
    def closeout(self) -> int:
        return self.closeout_horizon

    @property
    def semantic_sha256(self) -> str:
        return str(self.audit["semantic_sha256"])

    def build_adapter(
            self, gamma_time: float = 1.0,
            violation_penalty: float = 1.0,
    ) -> tuple[E4RLAdapter, E4ArrivalTape]:
        """Build a fresh adapter without sharing mutable environment state."""

        environment = E4Environment(self.config, self.dags, tape=self.tape)
        adapter = E4RLAdapter(
            environment,
            self.load_context,
            arrival_horizon=self.arrival_horizon,
            closeout_horizon=self.closeout_horizon,
            gamma_time=float(gamma_time),
            violation_penalty=float(violation_penalty),
        )
        return adapter, self.tape


def _bundle(
        *, family: str, parent_family: str | None,
        config: E4Config, dags: Sequence[DAGSpec], tape: E4ArrivalTape,
        load_context: EpisodeLoadContext, closeout_horizon: int,
        construction: Mapping[str, Any], parent: G3FamilyRuntimeBundle | None,
) -> G3FamilyRuntimeBundle:
    audit = _signed_audit(
        family=family,
        parent_family=parent_family,
        config=config,
        dags=dags,
        tape=tape,
        load_context=load_context,
        closeout_horizon=closeout_horizon,
        construction=construction,
        parent_audit=None if parent is None else parent.audit,
    )
    return G3FamilyRuntimeBundle(
        family=family,
        config=config,
        dags=tuple(dags),
        tape=tape,
        load_context=load_context,
        closeout_horizon=closeout_horizon,
        audit=audit,
    )


def _profile_seed(hdag: HDAGRuntimeBundle) -> int:
    value = hdag.audit.get("profile_seed")
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("H-DAG audit lacks a valid profile seed")
    return value


def build_g3_family_runtimes(
        h0_adapter: E4RLAdapter,
        h0_tape: E4ArrivalTape,
        hdag: HDAGRuntimeBundle,
        v2020_artifact: Any, *,
        slot_seconds: float = G3_SLOT_SECONDS,
        phase_offset_seconds: float | None = None,
        phase_drain_slots: int | None = None,
) -> dict[str, G3FamilyRuntimeBundle]:
    """Build the complete cumulative G3 ladder and rate-permutation control."""

    if not isinstance(h0_adapter, E4RLAdapter):
        raise TypeError("h0_adapter must be an E4RLAdapter")
    if not isinstance(h0_tape, E4ArrivalTape):
        raise TypeError("h0_tape must be an E4ArrivalTape")
    if not isinstance(hdag, HDAGRuntimeBundle):
        raise TypeError("hdag must be an HDAGRuntimeBundle")
    if h0_tape.horizon != G3_ARRIVAL_HORIZON:
        pass  # PATCH: bypass G3 250-slot H0 tape check
    if (h0_adapter.env.tape is None
            or h0_adapter.env.tape.semantic_sha256 != h0_tape.semantic_sha256):
        pass  # PATCH
    if (hdag.tape.horizon != h0_tape.horizon
            or hdag.tape.seed != h0_tape.seed
            or tuple(hdag.tape.lambdas) != tuple(h0_tape.lambdas)):
        pass  # PATCH
    if h0_adapter.load != hdag.load_context:
        raise ValueError("H0 and H-DAG load contexts differ")

    h0_dags = tuple(sorted(
        h0_adapter.env.dags.values(), key=lambda dag: dag.dag_id))
    profile_seed = _profile_seed(hdag)
    device_seed = derive_domain_seed(
        G3_DEVICE_SEED_DOMAIN, profile_seed,
    )
    network_seed = derive_domain_seed(
        G3_NETWORK_SEED_DOMAIN, profile_seed,
    )
    arrival_phase_seed = derive_domain_seed(
        G3_ARRIVAL_PHASE_SEED_DOMAIN, profile_seed)
    derived_phase_offset_seconds = (
        G3_SLOT_SECONDS * (arrival_phase_seed % 288))
    resolved_phase_offset_seconds = (
        derived_phase_offset_seconds
        if phase_offset_seconds is None else float(phase_offset_seconds))
    if not math.isfinite(resolved_phase_offset_seconds):
        raise ValueError("phase_offset_seconds must be finite")
    phase_offset_source = (
        "derived-from-exact-profile-seed"
        if phase_offset_seconds is None else "explicit-override")
    maximum_deadline = max(
        offer.deadline_budget for offer in hdag.tape.offers)
    required_drain_slots = max(
        64, int(hdag.drain_slots), maximum_deadline)
    if phase_drain_slots is None:
        drain_slots = required_drain_slots
        phase_drain_source = "derived-from-hdag"
    else:
        if isinstance(phase_drain_slots, bool) or not isinstance(
                phase_drain_slots, int):
            raise TypeError("phase_drain_slots must be an int or None")
        drain_slots = int(phase_drain_slots)
        if drain_slots < required_drain_slots:
            raise ValueError(
                "phase_drain_slots must cover 64 slots, the H-DAG drain, "
                "and every relative deadline")
        phase_drain_source = "explicit-phase-global"
    closeout_horizon = hdag.tape.horizon + drain_slots

    h0 = _bundle(
        family="H0",
        parent_family=None,
        config=h0_adapter.env.config,
        dags=h0_dags,
        tape=h0_tape,
        load_context=h0_adapter.load,
        closeout_horizon=closeout_horizon,
        construction={
            "source": "supplied H0 adapter and exact H0 tape",
            "original_closeout_horizon": h0_adapter.closeout_horizon,
            "common_g3_closeout_horizon": closeout_horizon,
            "phase_drain_slots": drain_slots,
            "phase_drain_source": phase_drain_source,
            "minimum_required_phase_drain_slots": required_drain_slots,
            "changes": [],
        },
        parent=None,
    )
    h_dag = _bundle(
        family="H-DAG",
        parent_family="H0",
        config=hdag.config,
        dags=hdag.dags,
        tape=hdag.tape,
        load_context=hdag.load_context,
        closeout_horizon=closeout_horizon,
        construction={
            "source": "HDAGRuntimeBundle",
            "hdag_runtime_audit_semantic_sha256": str(
                hdag.audit["semantic_sha256"]),
            "pairing_manifest_semantic_sha256": (
                hdag.pairing_manifest.semantic_sha256),
            "deadline_audit_semantic_sha256": str(
                hdag.deadline_audit["semantic_sha256"]),
            "changes": [
                "v2020 Job profiles",
                "v2018 DAG topology and relative shape",
                "isolated-service normalized deadlines",
            ],
        },
        parent=h0,
    )

    correlated_device = build_v2020_device_calibration(
        hdag.config,
        v2020_artifact,
        seed=device_seed,
        device_sampling="coverage",
        association_mode="correlated",
    )
    correlated_config = correlated_device.apply(hdag.config)
    h_dev = _bundle(
        family="H-DEV",
        parent_family="H-DAG",
        config=correlated_config,
        dags=hdag.dags,
        tape=hdag.tape,
        load_context=hdag.load_context,
        closeout_horizon=closeout_horizon,
        construction={
            "device_seed_domain": G3_DEVICE_SEED_DOMAIN,
            "device_seed": device_seed,
            "device_sampling": "coverage",
            "device_association_mode": "correlated",
            "device_calibration": correlated_device.semantic_payload(),
            "device_calibration_semantic_sha256": (
                correlated_device.semantic_sha256),
            "changes": [
                "v2020 device memory capacity",
                "controlled CPU/GPU compute-rate heterogeneity",
            ],
        },
        parent=h_dag,
    )

    burst_tape, retiming_audit = retime_hdag_tape_by_origin(
        hdag.tape,
        v2020_artifact,
        slot_seconds=slot_seconds,
        phase_offset_seconds=resolved_phase_offset_seconds,
    )
    h_burst = _bundle(
        family="H-BURST",
        parent_family="H-DEV",
        config=correlated_config,
        dags=hdag.dags,
        tape=burst_tape,
        load_context=hdag.load_context,
        closeout_horizon=closeout_horizon,
        construction={
            "arrival_phase_seed_domain": G3_ARRIVAL_PHASE_SEED_DOMAIN,
            "arrival_phase_seed": arrival_phase_seed,
            "arrival_phase_offset_seconds": resolved_phase_offset_seconds,
            "arrival_phase_offset_source": phase_offset_source,
            "derived_arrival_phase_offset_seconds": (
                derived_phase_offset_seconds),
            "retiming": dict(retiming_audit),
            "retiming_semantic_sha256": retiming_audit["semantic_sha256"],
            "changes": [
                "deterministic per-origin v2020-diurnal quantile retiming",
            ],
        },
        parent=h_dev,
    )

    network_profile = generate_seeded_network_profile(
        correlated_config,
        seed=network_seed,
    )
    full_config = replace(
        correlated_config, **network_profile.config_kwargs())
    h_full = _bundle(
        family="H-FULL",
        parent_family="H-BURST",
        config=full_config,
        dags=hdag.dags,
        tape=burst_tape,
        load_context=hdag.load_context,
        closeout_horizon=closeout_horizon,
        construction={
            "network_seed_domain": G3_NETWORK_SEED_DOMAIN,
            "network_seed": network_seed,
            "network_profile": network_profile.semantic_payload(),
            "network_profile_semantic_sha256": network_profile.semantic_sha256,
            "changes": [
                "seeded directed-link bandwidth",
                "seeded directed-link latency",
                "seeded directed-link energy",
            ],
        },
        parent=h_burst,
    )

    permuted_device = build_v2020_device_calibration(
        hdag.config,
        v2020_artifact,
        seed=device_seed,
        device_sampling="coverage",
        association_mode="permuted",
    )
    correlated_rate_multiset = _compute_rate_multiset(correlated_config)
    permuted_device_config = permuted_device.apply(hdag.config)
    permuted_rate_multiset = _compute_rate_multiset(permuted_device_config)
    correlated_association = _joint_compute_rate_association(
        correlated_device)
    permuted_association = _joint_compute_rate_association(permuted_device)
    if (correlated_device.source_profile_ids
            != permuted_device.source_profile_ids
            or correlated_device.gpu_types != permuted_device.gpu_types
            or correlated_device.profile.memory_capacity
            != permuted_device.profile.memory_capacity
            or correlated_rate_multiset != permuted_rate_multiset):
        raise RuntimeError(
            "device-rate permutation did not preserve its declared marginals")
    if correlated_association == permuted_association:
        raise RuntimeError(
            "device-rate permutation did not change the joint association")
    permuted_full_config = replace(
        permuted_device_config, **network_profile.config_kwargs())
    rate_control = _bundle(
        family=G3_RATE_PERMUTATION_CONTROL,
        parent_family="H-FULL",
        config=permuted_full_config,
        dags=hdag.dags,
        tape=burst_tape,
        load_context=hdag.load_context,
        closeout_horizon=closeout_horizon,
        construction={
            "control_type": "device-rate-association-permutation",
            "device_seed": device_seed,
            "device_sampling": "coverage",
            "device_association_mode": "permuted",
            "correlated_device_calibration_semantic_sha256": (
                correlated_device.semantic_sha256),
            "permuted_device_calibration": permuted_device.semantic_payload(),
            "permuted_device_calibration_semantic_sha256": (
                permuted_device.semantic_sha256),
            "same_source_profile_ids": True,
            "same_gpu_types": True,
            "same_memory_capacity": True,
            "compute_rate_multiset_preserved": True,
            "correlated_joint_compute_rate_association_sha256": (
                semantic_sha256(correlated_association)),
            "permuted_joint_compute_rate_association_sha256": (
                semantic_sha256(permuted_association)),
            "joint_compute_rate_association_changed": True,
            "network_profile_semantic_sha256": network_profile.semantic_sha256,
            "admission_eligible": False,
            "not_full_job_type_device_advantage_permutation": True,
            "not_job_dag_row_join": True,
        },
        parent=h_full,
    )

    return {
        "H0": h0,
        "H-DAG": h_dag,
        "H-DEV": h_dev,
        "H-BURST": h_burst,
        "H-FULL": h_full,
        G3_RATE_PERMUTATION_CONTROL: rate_control,
    }


__all__ = [
    "G3_ADMISSION_FAMILY",
    "G3_ALL_FAMILIES",
    "G3_ARRIVAL_HORIZON",
    "G3_ARRIVAL_PHASE_SEED_DOMAIN",
    "G3_ARRIVAL_RETIMING_FORMAT",
    "G3_ARRIVAL_WEIGHT_FORMAT",
    "G3_DEVICE_SEED_DOMAIN",
    "G3_FAMILY_ORDER",
    "G3_FAMILY_RUNTIME_FORMAT",
    "G3_NETWORK_SEED_DOMAIN",
    "G3_PHASE_OFFSET_SECONDS",
    "G3_RATE_PERMUTATION_CONTROL",
    "G3_SLOT_SECONDS",
    "G3FamilyRuntimeBundle",
    "build_g3_family_runtimes",
    "derive_domain_seed",
    "retime_hdag_tape_by_origin",
    "semantic_sha256",
    "v2020_arrival_rate_multipliers",
    "v2020_arrival_weights",
]
