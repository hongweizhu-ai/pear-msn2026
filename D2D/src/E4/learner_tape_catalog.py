"""Frozen Alibaba-derived tapes shared by G4 learner runners.

This module consumes only the already-derived v2018 DAG library, the v2020
full pool, and committed G1 manifests.  It never opens or rebuilds raw Alibaba
trace inputs, and it deliberately refuses the sealed learner-test stage.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.alibaba_v2018.multi_dag import V2018DAGPool, V2018DAGRecord

from .g3_families import G3FamilyRuntimeBundle, build_g3_family_runtimes
from .hdag import (
    HDAGRuntimeBundle,
    build_hdag_runtime_inputs,
    build_v2020_learner_nested_source_group_split,
)
from .model import DAGSpec, E4ArrivalTape
from .parallel_evaluation import EvaluationTask
from .rl_adapter import E4RLAdapter
from .v2020_full_pool import (
    V2020FullPoolCalibration,
    load_v2020_full_pool,
    source_group_audit_payload,
)


LEARNER_TAPE_CATALOG_FORMAT = "pear-g4-learner-tape-catalog-v1"
LEARNER_HFULL_RUNTIME_FORMAT = "pear-g4-learner-hfull-runtime-v1"
EXACT_TAPE_SPEC_FORMAT = "pear-job-residual-ppo-exact-tape-spec-v1"
G1_DATA_AUDIT_FORMAT = "pear-job-residual-ppo-g1-data-audit-v1"
SEED_TAPE_MANIFEST_FORMAT = "pear-job-residual-ppo-seed-tape-domain-v2"
LEARNER_TRAINING_STAGE = "learner-training"
LEARNER_TRAIN_ENVIRONMENT_SEED_RANGE = (58100000, 58199999)
LEARNER_TRAIN_PAIRING_SEEDS = (
    58010001,
    58010002,
    58010003,
    58010004,
    58010005,
)
LEARNER_VALIDATION_STAGES = (
    "g5_development_validation",
    "g7_formal_validation",
)
LEARNER_VALIDATION_STAGE_COUNTS = {
    "g5_development_validation": 50,
    "g7_formal_validation": 100,
}
FORMAL_SCENARIOS = (
    "uniform-light",
    "uniform-heavy",
    "hotspot",
    "tight-deadline",
    "sparse-ring-rate-stress",
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_G1_ROOT = (
    _REPO_ROOT / "docs" / "workstreams" /
    "pear-job-residual-ppo-final-v1" / "data")
DEFAULT_EXACT_TAPE_SPEC_PATH = (
    _G1_ROOT / "g1-closeout" / "exact-tape-spec.json")
DEFAULT_SEED_TAPE_MANIFEST_PATH = _G1_ROOT / "seed-tape-manifest.json"
DEFAULT_G1_DATA_AUDIT_PATH = _G1_ROOT / "g1" / "g1-audit.json"
DEFAULT_V2018_OUTER_SPLIT_PATH = _G1_ROOT / "g1" / "v2018-outer-split.json"
DEFAULT_V2018_NESTED_SPLIT_PATH = (
    _G1_ROOT / "g1" / "v2018-learner-nested-split.json")
DEFAULT_V2020_NESTED_SPLIT_PATH = (
    _G1_ROOT / "g1" / "v2020-learner-nested-split.json")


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


def _object_pairs(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def _read_json(path: str | Path) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    with source.open("r", encoding="ascii") as handle:
        value = json.load(
            handle,
            object_pairs_hook=_object_pairs,
            parse_constant=_reject_constant,
        )
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {source}")
    return value


def _validate_sha(name: str, value: str) -> str:
    result = str(value)
    if len(result) != 64 or result.lower() != result:
        raise ValueError(f"{name} must be a lowercase SHA256")
    int(result, 16)
    return result


def _verified_semantic_payload(
        name: str, value: Mapping[str, Any], *, expected_format: str,
        expected_sha256: str,
) -> dict[str, Any]:
    payload = dict(value)
    saved = str(payload.pop("semantic_sha256", ""))
    expected = _validate_sha(f"{name} expected semantic SHA256", expected_sha256)
    if (value.get("format") != expected_format
            or saved != expected
            or saved != _semantic_sha256(payload)):
        raise ValueError(f"{name} format or semantic SHA256 is invalid")
    return dict(value)


@dataclass(frozen=True)
class LearnerDataContract:
    exact_tape_spec_semantic_sha256: str
    seed_tape_manifest_file_sha256: str
    g1_data_audit_semantic_sha256: str
    v2018_dag_library_sha256: str
    v2018_source_manifest_sha256: str
    v2018_outer_split_semantic_sha256: str
    v2018_nested_split_semantic_sha256: str
    v2020_manifest_sha256: str
    v2020_task_profiles_sha256: str
    v2020_device_profiles_sha256: str
    v2020_arrival_profile_sha256: str
    v2020_nested_split_semantic_sha256: str

    def __post_init__(self) -> None:
        for name, value in self.to_dict().items():
            _validate_sha(name, value)

    def to_dict(self) -> dict[str, str]:
        return {
            name: str(getattr(self, name))
            for name in self.__dataclass_fields__
        }

    @property
    def semantic_sha256(self) -> str:
        return _semantic_sha256(self.to_dict())


G1_LEARNER_DATA_CONTRACT = LearnerDataContract(
    exact_tape_spec_semantic_sha256=(
        "450ef20c243368cdd6a3928ad0bc860489ef625c5eccbed587bbe402c96a8e77"),
    seed_tape_manifest_file_sha256=(
        "21ff17cc339fdf0ec2dd08c15a3a8074b434c58ead39a2c6d96e3802bee59432"),
    g1_data_audit_semantic_sha256=(
        "3a2fd6aa0e86a1d2a3ac50933eb701ec938e0791cd744db8a90622d23063dd82"),
    v2018_dag_library_sha256=(
        "cc64af99601df7bb6fc641168808ef7985c53e8d63489746fc632065dc99b8af"),
    v2018_source_manifest_sha256=(
        "73c578967a3596c9b52c6811fa84db83b808998344c990dba9eae1ee8ca9d082"),
    v2018_outer_split_semantic_sha256=(
        "26c43f34fbc1220327aa5eb1212f7554a34b62921160f6a10417cbf655915ddc"),
    v2018_nested_split_semantic_sha256=(
        "42233c1dd0709204c9df18b7d9ce846308736938f35929d42daff755b78a4311"),
    v2020_manifest_sha256=(
        "712918596c27451aa7c1fed1cd3d6ebc9fb85a0608350e5fa48c5516325eac1b"),
    v2020_task_profiles_sha256=(
        "d470fb11db15ed12ceac00ce518a2597f1d957cd4ef980168be3fde65e80f481"),
    v2020_device_profiles_sha256=(
        "ba2a3b0bb6b94753f71b748cab6fa16008acc610f2a95b6d193e06a32b058002"),
    v2020_arrival_profile_sha256=(
        "cae585784bcc1589b61ea828d79e887eea29ebdba8b49eb4218becdb6c5e8586"),
    v2020_nested_split_semantic_sha256=(
        "3be93ae644f4e4b949fc54e244d94e18b4ab154ff1f58e40272118c982906c08"),
)


@dataclass(frozen=True)
class LearnerTapeIdentity:
    stage: str
    scenario: str
    scenario_index: int
    tape_index: int
    environment_seed: int
    profile_seed: int
    pairing_seed: int
    tape_spec_id: str

    def __post_init__(self) -> None:
        stage = str(self.stage)
        scenario = str(self.scenario)
        tape_spec_id = str(self.tape_spec_id)
        if stage not in LEARNER_VALIDATION_STAGES:
            raise ValueError(f"unsupported learner-validation stage: {stage}")
        if scenario not in FORMAL_SCENARIOS:
            raise ValueError(f"unsupported formal scenario: {scenario}")
        values = {
            "scenario_index": self.scenario_index,
            "tape_index": self.tape_index,
            "environment_seed": self.environment_seed,
            "profile_seed": self.profile_seed,
            "pairing_seed": self.pairing_seed,
        }
        if any(
                isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in values.values()):
            raise ValueError("exact tape indices and seeds must be non-negative ints")
        if self.scenario_index != FORMAL_SCENARIOS.index(scenario):
            raise ValueError("exact tape scenario index and name disagree")
        expected_id = (
            f"{stage}/s{self.scenario_index:02d}-{scenario}/"
            f"t{self.tape_index:04d}/p{self.pairing_seed}")
        if tape_spec_id != expected_id:
            raise ValueError("exact tape spec ID does not match its identity fields")
        if self.profile_seed != self.environment_seed:
            raise ValueError("frozen exact tape profile/environment seeds differ")
        object.__setattr__(self, "stage", stage)
        object.__setattr__(self, "scenario", scenario)
        object.__setattr__(self, "tape_spec_id", tape_spec_id)

    @classmethod
    def from_spec(cls, value: Mapping[str, Any]) -> "LearnerTapeIdentity":
        if (value.get("dataset_scope") != "learner-validation"
                or value.get("materialization_status") != "planned"
                or value.get("tape_file_sha256") is not None
                or value.get("tape_semantic_sha256") is not None):
            raise ValueError("learner-validation tape materialization contract drifted")
        integer_fields = (
            "scenario_index", "tape_index", "environment_seed",
            "profile_seed", "pairing_seed",
        )
        if any(
                isinstance(value.get(name), bool)
                or not isinstance(value.get(name), int)
                for name in integer_fields):
            raise ValueError("exact tape spec indices and seeds must be integers")
        return cls(
            stage=str(value["stage"]),
            scenario=str(value["scenario"]),
            scenario_index=int(value["scenario_index"]),
            tape_index=int(value["tape_index"]),
            environment_seed=int(value["environment_seed"]),
            profile_seed=int(value["profile_seed"]),
            pairing_seed=int(value["pairing_seed"]),
            tape_spec_id=str(value["tape_spec_id"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "dataset_scope": "learner-validation",
            "scenario": self.scenario,
            "scenario_index": self.scenario_index,
            "tape_index": self.tape_index,
            "environment_seed": self.environment_seed,
            "profile_seed": self.profile_seed,
            "pairing_seed": self.pairing_seed,
            "tape_spec_id": self.tape_spec_id,
        }

    @property
    def semantic_sha256(self) -> str:
        return _semantic_sha256(self.to_dict())

    def evaluation_task(
            self, task_index: int, *, deployment: str,
            policy_replicate: int | None = None,
            policy_seed: int | None = None,
    ) -> EvaluationTask:
        return EvaluationTask(
            task_index=int(task_index),
            scenario_index=self.scenario_index,
            environment_seed=self.environment_seed,
            deployment=deployment,
            policy_replicate=policy_replicate,
            policy_seed=policy_seed,
            pairing_seed=self.pairing_seed,
            tape_spec_id=self.tape_spec_id,
        )


@dataclass(frozen=True)
class LearnerTrainingIdentity:
    scenario: str
    scenario_index: int
    episode_index: int
    environment_seed: int
    profile_seed: int
    pairing_seed: int
    tape_id: str

    def __post_init__(self) -> None:
        scenario = str(self.scenario)
        tape_id = str(self.tape_id)
        values = {
            "scenario_index": self.scenario_index,
            "episode_index": self.episode_index,
            "environment_seed": self.environment_seed,
            "profile_seed": self.profile_seed,
            "pairing_seed": self.pairing_seed,
        }
        if scenario not in FORMAL_SCENARIOS:
            raise ValueError(f"unsupported learner-training scenario: {scenario}")
        if any(
                isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in values.values()):
            raise ValueError(
                "learner-training indices and seeds must be non-negative ints")
        if self.scenario_index != FORMAL_SCENARIOS.index(scenario):
            raise ValueError("learner-training scenario index and name disagree")
        minimum, maximum = LEARNER_TRAIN_ENVIRONMENT_SEED_RANGE
        if not minimum <= self.environment_seed <= maximum:
            raise ValueError("learner-training environment seed is outside G1")
        if self.profile_seed != self.environment_seed:
            raise ValueError("learner-training profile/environment seeds differ")
        if self.pairing_seed not in LEARNER_TRAIN_PAIRING_SEEDS:
            raise ValueError("learner-training pairing seed is outside G1")
        expected_id = (
            f"{LEARNER_TRAINING_STAGE}/s{self.scenario_index:02d}-{scenario}/"
            f"e{self.episode_index:08d}/p{self.pairing_seed}")
        if tape_id != expected_id:
            raise ValueError("learner-training tape ID does not match its fields")
        object.__setattr__(self, "scenario", scenario)
        object.__setattr__(self, "tape_id", tape_id)

    @classmethod
    def from_episode(
            cls, *, scenario: str, scenario_index: int, episode_index: int,
            environment_seed: int, pairing_seed: int,
    ) -> "LearnerTrainingIdentity":
        raw_integers = (
            scenario_index, episode_index, environment_seed, pairing_seed)
        if any(isinstance(value, bool) or not isinstance(value, int)
               for value in raw_integers):
            raise ValueError("learner-training identity fields must be integers")
        tape_id = (
            f"{LEARNER_TRAINING_STAGE}/s{scenario_index:02d}-{scenario}/"
            f"e{episode_index:08d}/p{pairing_seed}")
        return cls(
            scenario=str(scenario),
            scenario_index=scenario_index,
            episode_index=episode_index,
            environment_seed=environment_seed,
            profile_seed=environment_seed,
            pairing_seed=pairing_seed,
            tape_id=tape_id,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": LEARNER_TRAINING_STAGE,
            "dataset_scope": "learner-train",
            "scenario": self.scenario,
            "scenario_index": self.scenario_index,
            "episode_index": self.episode_index,
            "environment_seed": self.environment_seed,
            "profile_seed": self.profile_seed,
            "pairing_seed": self.pairing_seed,
            "tape_id": self.tape_id,
        }

    @property
    def semantic_sha256(self) -> str:
        return _semantic_sha256(self.to_dict())


@dataclass(frozen=True)
class LearnerHFullRuntime:
    identity: LearnerTapeIdentity | LearnerTrainingIdentity
    runtime: G3FamilyRuntimeBundle
    hdag: HDAGRuntimeBundle
    audit: Mapping[str, Any]

    def __post_init__(self) -> None:
        audit = dict(self.audit)
        unsigned = dict(audit)
        saved = str(unsigned.pop("semantic_sha256", ""))
        if (self.runtime.family != "H-FULL"
                or audit.get("format") != LEARNER_HFULL_RUNTIME_FORMAT
                or audit.get("exact_identity") != self.identity.to_dict()
                or saved != _semantic_sha256(unsigned)):
            raise ValueError("learner H-FULL runtime audit is invalid")
        object.__setattr__(self, "audit", audit)


@dataclass(frozen=True)
class LearnerTapeCatalog:
    identities: tuple[LearnerTapeIdentity, ...]
    data_contract: LearnerDataContract
    exact_tape_spec: Mapping[str, Any]
    seed_tape_manifest: Mapping[str, Any]
    g1_data_audit: Mapping[str, Any]
    v2018_pool: V2018DAGPool
    selected_dags: tuple[V2018DAGRecord, ...]
    training_dags: tuple[V2018DAGRecord, ...]
    v2018_outer_split_manifest: Mapping[str, Any]
    v2018_nested_split_manifest: Mapping[str, Any]
    v2018_selection_manifest: Mapping[str, Any]
    v2018_training_selection_manifest: Mapping[str, Any]
    v2020_pool: V2020FullPoolCalibration
    v2020_nested_split_manifest: Mapping[str, Any]
    v2020_full_pool_data_dir: str
    audit: Mapping[str, Any]

    def __post_init__(self) -> None:
        identities = tuple(self.identities)
        selected_dags = tuple(self.selected_dags)
        training_dags = tuple(self.training_dags)
        if (len({row.tape_spec_id for row in identities}) != len(identities)
                or len(identities) != sum(LEARNER_VALIDATION_STAGE_COUNTS.values())):
            raise ValueError("learner exact tape catalog is incomplete or duplicated")
        if (not selected_dags or not training_dags
                or self.seed_tape_manifest.get("test", {}).get("opened")
                is not False):
            raise ValueError("learner train/validation catalog or test seal is invalid")
        audit = dict(self.audit)
        unsigned = dict(audit)
        saved = str(unsigned.pop("semantic_sha256", ""))
        if (audit.get("format") != LEARNER_TAPE_CATALOG_FORMAT
                or audit.get("learner_test_opened") is not False
                or saved != _semantic_sha256(unsigned)):
            raise ValueError("learner tape catalog audit is invalid")
        object.__setattr__(self, "identities", identities)
        object.__setattr__(self, "selected_dags", selected_dags)
        object.__setattr__(self, "training_dags", training_dags)
        object.__setattr__(self, "audit", audit)

    def stage(self, name: str) -> tuple[LearnerTapeIdentity, ...]:
        stage = str(name)
        if stage not in LEARNER_VALIDATION_STAGES:
            raise ValueError(
                "only G5/G7 learner-validation tapes are available; "
                "learner-test remains sealed")
        return tuple(row for row in self.identities if row.stage == stage)

    def get(self, tape_spec_id: str) -> LearnerTapeIdentity:
        identity = str(tape_spec_id)
        for row in self.identities:
            if row.tape_spec_id == identity:
                return row
        raise KeyError(
            f"unknown learner-validation exact tape identity: {identity}")

    def build_hfull_runtime(
            self, identity: LearnerTapeIdentity | str, *,
            h0_adapter: E4RLAdapter,
            h0_tape: E4ArrivalTape,
            h0_dag: DAGSpec,
            h0_control_payload: Mapping[str, Any],
            h0_reference_sha256: str,
            h0_control_payload_sha256: str | None = None,
            phase_drain_slots: int | None = None,
    ) -> LearnerHFullRuntime:
        exact = self.get(identity) if isinstance(identity, str) else identity
        if self.get(exact.tape_spec_id) != exact:
            raise ValueError("exact tape identity is not from this catalog")
        return self._build_hfull_runtime(
            exact,
            selected_dags=self.selected_dags,
            selection_manifest=self.v2018_selection_manifest,
            learner_nested_split="validation",
            pairing_phase=exact.stage,
            tape_id=exact.tape_spec_id,
            h0_adapter=h0_adapter,
            h0_tape=h0_tape,
            h0_dag=h0_dag,
            h0_control_payload=h0_control_payload,
            h0_reference_sha256=h0_reference_sha256,
            h0_control_payload_sha256=h0_control_payload_sha256,
            phase_drain_slots=phase_drain_slots,
        )

    def build_training_hfull_runtime(
            self, identity: LearnerTrainingIdentity, *,
            h0_adapter: E4RLAdapter,
            h0_tape: E4ArrivalTape,
            h0_dag: DAGSpec,
            h0_control_payload: Mapping[str, Any],
            h0_reference_sha256: str,
            h0_control_payload_sha256: str | None = None,
            phase_drain_slots: int | None = None,
    ) -> LearnerHFullRuntime:
        if not isinstance(identity, LearnerTrainingIdentity):
            raise TypeError("training runtime requires LearnerTrainingIdentity")
        return self._build_hfull_runtime(
            identity,
            selected_dags=self.training_dags,
            selection_manifest=self.v2018_training_selection_manifest,
            learner_nested_split="train",
            pairing_phase=LEARNER_TRAINING_STAGE,
            tape_id=identity.tape_id,
            h0_adapter=h0_adapter,
            h0_tape=h0_tape,
            h0_dag=h0_dag,
            h0_control_payload=h0_control_payload,
            h0_reference_sha256=h0_reference_sha256,
            h0_control_payload_sha256=h0_control_payload_sha256,
            phase_drain_slots=phase_drain_slots,
        )

    def _build_hfull_runtime(
            self,
            identity: LearnerTapeIdentity | LearnerTrainingIdentity, *,
            selected_dags: Sequence[V2018DAGRecord],
            selection_manifest: Mapping[str, Any],
            learner_nested_split: str,
            pairing_phase: str,
            tape_id: str,
            h0_adapter: E4RLAdapter,
            h0_tape: E4ArrivalTape,
            h0_dag: DAGSpec,
            h0_control_payload: Mapping[str, Any],
            h0_reference_sha256: str,
            h0_control_payload_sha256: str | None,
            phase_drain_slots: int | None,
    ) -> LearnerHFullRuntime:
        if (h0_tape.seed != identity.environment_seed
                or h0_adapter.env.tape is None
                or h0_adapter.env.tape.semantic_sha256 != h0_tape.semantic_sha256):
            raise ValueError("H0 runtime is not bound to the exact environment seed")
        hdag = build_hdag_runtime_inputs(
            h0_adapter.env.config,
            h0_tape,
            h0_dag,
            self.v2018_pool,
            selected_dags,
            self.v2020_pool.artifact,
            profile_seed=identity.profile_seed,
            pairing_seed=identity.pairing_seed,
            load_context=h0_adapter.load,
            phase="canary",
            learner_nested_split=learner_nested_split,
            pairing_phase=pairing_phase,
            scenario=identity.scenario,
            tape_id=tape_id,
            h0_control_payload=h0_control_payload,
            h0_control_payload_sha256=h0_control_payload_sha256,
            h0_reference_sha256=h0_reference_sha256,
            v2018_split_manifest=self.v2018_outer_split_manifest,
            v2018_selection_manifest=selection_manifest,
            v2018_nested_split_manifest=self.v2018_nested_split_manifest,
            v2020_nested_source_group_manifest=(
                self.v2020_nested_split_manifest),
            v2020_full_pool_data_dir=self.v2020_full_pool_data_dir,
        )
        runtime = build_g3_family_runtimes(
            h0_adapter,
            h0_tape,
            hdag,
            self.v2020_pool.artifact,
            phase_drain_slots=phase_drain_slots,
        )["H-FULL"]
        if (hdag.audit.get("profile_seed") != identity.profile_seed
                or hdag.audit.get("pairing_seed") != identity.pairing_seed
                or hdag.pairing_manifest.pairing_scope.get("phase")
                != pairing_phase
                or hdag.pairing_manifest.pairing_scope.get("tape_id")
                != tape_id):
            raise RuntimeError("H-FULL construction lost exact tape identity")
        audit: dict[str, Any] = {
            "format": LEARNER_HFULL_RUNTIME_FORMAT,
            "exact_identity": identity.to_dict(),
            "exact_identity_semantic_sha256": identity.semantic_sha256,
            "catalog_semantic_sha256": str(self.audit["semantic_sha256"]),
            "hdag_runtime_semantic_sha256": str(
                hdag.audit["semantic_sha256"]),
            "hfull_runtime_semantic_sha256": runtime.semantic_sha256,
            "hfull_tape_semantic_sha256": runtime.tape.semantic_sha256,
            "learner_nested_split": learner_nested_split,
            "learner_test_opened": False,
        }
        audit["semantic_sha256"] = _semantic_sha256(audit)
        return LearnerHFullRuntime(identity, runtime, hdag, audit)


def _load_exact_identities(
        payload: Mapping[str, Any],
) -> tuple[LearnerTapeIdentity, ...]:
    if (payload.get("learner_test_opened") is not False
            or payload.get("learner_test_materialized") is not False
            or tuple(payload.get("formal_scenarios", ())) != FORMAL_SCENARIOS):
        raise ValueError("exact tape spec opened learner-test or drifted scenarios")
    counts = payload.get("stage_counts")
    if not isinstance(counts, Mapping) or any(
            int(counts.get(stage, -1)) != expected
            for stage, expected in LEARNER_VALIDATION_STAGE_COUNTS.items()):
        raise ValueError("learner-validation exact tape counts drifted")
    tapes = payload.get("tapes")
    if not isinstance(tapes, list):
        raise ValueError("exact tape spec lacks tape rows")
    rows = tuple(
        LearnerTapeIdentity.from_spec(row)
        for row in tapes
        if isinstance(row, Mapping)
        and row.get("stage") in LEARNER_VALIDATION_STAGES
    )
    if len(rows) != sum(LEARNER_VALIDATION_STAGE_COUNTS.values()):
        raise ValueError("learner-validation exact tape matrix is incomplete")
    return rows


def load_learner_tape_catalog(
        *, v2018_dag_library: str | Path,
        v2018_source_manifest: str | Path,
        v2020_full_pool_data_dir: str | Path,
        exact_tape_spec_path: str | Path = DEFAULT_EXACT_TAPE_SPEC_PATH,
        seed_tape_manifest_path: str | Path = (
            DEFAULT_SEED_TAPE_MANIFEST_PATH),
        g1_data_audit_path: str | Path = DEFAULT_G1_DATA_AUDIT_PATH,
        v2018_outer_split_path: str | Path = DEFAULT_V2018_OUTER_SPLIT_PATH,
        v2018_nested_split_path: str | Path = DEFAULT_V2018_NESTED_SPLIT_PATH,
        v2020_nested_split_path: str | Path = DEFAULT_V2020_NESTED_SPLIT_PATH,
        contract: LearnerDataContract = G1_LEARNER_DATA_CONTRACT,
) -> LearnerTapeCatalog:
    """Load the frozen G5/G7 catalog without materializing learner-test."""

    exact = _verified_semantic_payload(
        "exact tape spec", _read_json(exact_tape_spec_path),
        expected_format=EXACT_TAPE_SPEC_FORMAT,
        expected_sha256=contract.exact_tape_spec_semantic_sha256,
    )
    identities = _load_exact_identities(exact)
    seed_manifest_path = Path(seed_tape_manifest_path).expanduser().resolve()
    if (_sha256_file(seed_manifest_path)
            != contract.seed_tape_manifest_file_sha256):
        raise ValueError("seed-tape manifest file binding drifted")
    seed_manifest = _read_json(seed_manifest_path)
    if (seed_manifest.get("format") != SEED_TAPE_MANIFEST_FORMAT
            or seed_manifest.get("train") != {
                "learner_split": "train",
                "environment_seed_range": list(
                    LEARNER_TRAIN_ENVIRONMENT_SEED_RANGE),
                "pairing_seeds": list(LEARNER_TRAIN_PAIRING_SEEDS),
            }
            or seed_manifest.get("test", {}).get("opened") is not False
            or seed_manifest.get("test", {}).get("materialization_status")
            != "sealed"):
        raise ValueError("seed-tape manifest training or test seal drifted")
    g1_audit = _verified_semantic_payload(
        "G1 data audit", _read_json(g1_data_audit_path),
        expected_format=G1_DATA_AUDIT_FORMAT,
        expected_sha256=contract.g1_data_audit_semantic_sha256,
    )
    if (g1_audit.get("status") != "G1_PASS"
            or g1_audit.get("learner_test_opened") is not False
            or g1_audit.get("source_group_leakage_zero") is not True
            or g1_audit.get("topology_group_leakage_zero") is not True):
        raise ValueError("G1 data audit is not an admissible sealed PASS")

    outer_manifest = _verified_semantic_payload(
        "v2018 outer split", _read_json(v2018_outer_split_path),
        expected_format="e4-v2018-topology-group-split-v1",
        expected_sha256=contract.v2018_outer_split_semantic_sha256,
    )
    nested_v2018 = _verified_semantic_payload(
        "v2018 learner nested split", _read_json(v2018_nested_split_path),
        expected_format=(
            "e5-hdag-learner-v2018-topology-split-manifest-v1"),
        expected_sha256=contract.v2018_nested_split_semantic_sha256,
    )
    nested_v2020 = _verified_semantic_payload(
        "v2020 learner nested split", _read_json(v2020_nested_split_path),
        expected_format=(
            "e5-hdag-learner-v2020-source-group-split-manifest-v1"),
        expected_sha256=contract.v2020_nested_split_semantic_sha256,
    )
    if (nested_v2018.get("learner_test_opened") is not False
            or nested_v2020.get("learner_test_opened") is not False):
        raise ValueError("a learner nested split opened learner-test")

    dag_path = Path(v2018_dag_library).expanduser().resolve()
    dag_manifest_path = Path(v2018_source_manifest).expanduser().resolve()
    if (_sha256_file(dag_path) != contract.v2018_dag_library_sha256
            or _sha256_file(dag_manifest_path)
            != contract.v2018_source_manifest_sha256):
        raise ValueError("v2018 derived DAG library binding drifted")
    v2018_pool = V2018DAGPool.from_pickle(
        dag_path, manifest_path=dag_manifest_path)
    _, computed_outer = v2018_pool.topology_group_split()
    _, computed_nested = v2018_pool.learner_nested_topology_split()
    training_dags, training_selection_manifest = (
        v2018_pool.select_hdag_learner_nested_split("train"))
    selected_dags, selection_manifest = (
        v2018_pool.select_hdag_learner_nested_split("validation"))
    if (computed_outer != outer_manifest
            or computed_nested != nested_v2018):
        raise ValueError("v2018 G1 split manifests do not replay")

    v2020_root = Path(v2020_full_pool_data_dir).expanduser().resolve()
    expected_files = {
        "manifest.json": contract.v2020_manifest_sha256,
        "task_profiles.csv": contract.v2020_task_profiles_sha256,
        "device_profiles.csv": contract.v2020_device_profiles_sha256,
        "arrival_profile_5min.csv": contract.v2020_arrival_profile_sha256,
    }
    if any(
            not (v2020_root / name).is_file()
            or _sha256_file(v2020_root / name) != expected
            for name, expected in expected_files.items()):
        raise ValueError("v2020 full-pool file binding drifted")
    source_audit = source_group_audit_payload(v2020_root)
    groups = tuple(source_audit.get(
        "split_group_sha256", {}).get("train", ()))
    computed_v2020_nested = build_v2020_learner_nested_source_group_split(
        groups,
        parent_source_group_audit_semantic_sha256=str(
            source_audit["semantic_sha256"]),
    )
    if computed_v2020_nested != nested_v2020:
        raise ValueError("v2020 G1 learner nested split does not replay")
    v2020_pool = load_v2020_full_pool(
        v2020_root, profile_split="train", weighting="group-balanced")

    audit: dict[str, Any] = {
        "format": LEARNER_TAPE_CATALOG_FORMAT,
        "stages": list(LEARNER_VALIDATION_STAGES),
        "stage_counts": dict(LEARNER_VALIDATION_STAGE_COUNTS),
        "identity_count": len(identities),
        "identity_matrix_semantic_sha256": _semantic_sha256(
            [row.to_dict() for row in identities]),
        "data_contract": contract.to_dict(),
        "data_contract_semantic_sha256": contract.semantic_sha256,
        "exact_tape_spec_semantic_sha256": str(exact["semantic_sha256"]),
        "seed_tape_manifest_file_sha256": (
            contract.seed_tape_manifest_file_sha256),
        "v2018_outer_split_semantic_sha256": str(
            outer_manifest["semantic_sha256"]),
        "v2018_nested_split_semantic_sha256": str(
            nested_v2018["semantic_sha256"]),
        "v2018_selection_manifest_semantic_sha256": str(
            selection_manifest["semantic_sha256"]),
        "v2018_training_selection_manifest_semantic_sha256": str(
            training_selection_manifest["semantic_sha256"]),
        "v2020_nested_split_semantic_sha256": str(
            nested_v2020["semantic_sha256"]),
        "v2020_full_pool_semantic_sha256": v2020_pool.semantic_sha256,
        "learner_nested_splits": ["train", "validation"],
        "learner_test_opened": False,
        "raw_alibaba_trace_opened": False,
        "raw_alibaba_trace_rebuilt": False,
    }
    audit["semantic_sha256"] = _semantic_sha256(audit)
    return LearnerTapeCatalog(
        identities=identities,
        data_contract=contract,
        exact_tape_spec=exact,
        seed_tape_manifest=seed_manifest,
        g1_data_audit=g1_audit,
        v2018_pool=v2018_pool,
        selected_dags=selected_dags,
        training_dags=training_dags,
        v2018_outer_split_manifest=outer_manifest,
        v2018_nested_split_manifest=nested_v2018,
        v2018_selection_manifest=selection_manifest,
        v2018_training_selection_manifest=training_selection_manifest,
        v2020_pool=v2020_pool,
        v2020_nested_split_manifest=nested_v2020,
        v2020_full_pool_data_dir=str(v2020_root),
        audit=audit,
    )


__all__ = [
    "DEFAULT_EXACT_TAPE_SPEC_PATH",
    "DEFAULT_G1_DATA_AUDIT_PATH",
    "DEFAULT_SEED_TAPE_MANIFEST_PATH",
    "DEFAULT_V2018_NESTED_SPLIT_PATH",
    "DEFAULT_V2018_OUTER_SPLIT_PATH",
    "DEFAULT_V2020_NESTED_SPLIT_PATH",
    "EXACT_TAPE_SPEC_FORMAT",
    "FORMAL_SCENARIOS",
    "G1_LEARNER_DATA_CONTRACT",
    "LEARNER_TRAINING_STAGE",
    "LEARNER_TRAIN_ENVIRONMENT_SEED_RANGE",
    "LEARNER_TRAIN_PAIRING_SEEDS",
    "LEARNER_HFULL_RUNTIME_FORMAT",
    "LEARNER_TAPE_CATALOG_FORMAT",
    "LEARNER_VALIDATION_STAGE_COUNTS",
    "LEARNER_VALIDATION_STAGES",
    "LearnerDataContract",
    "LearnerHFullRuntime",
    "LearnerTapeCatalog",
    "LearnerTapeIdentity",
    "LearnerTrainingIdentity",
    "SEED_TAPE_MANIFEST_FORMAT",
    "load_learner_tape_catalog",
]
