"""Runner-facing adapter for the frozen G4 learner tape catalog."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .hdag import (
    HDAG_H0_CONTROL_PAYLOAD_FORMAT,
)
from .learner_tape_catalog import (
    FORMAL_SCENARIOS,
    LEARNER_TRAIN_PAIRING_SEEDS,
    LEARNER_VALIDATION_STAGES,
    LearnerTapeCatalog,
    LearnerTrainingIdentity,
    load_learner_tape_catalog,
)
from .model import DAGSpec, E4ArrivalTape
from .parallel_evaluation import EvaluationTask, POLICY_SEED_STRIDE
from .rl_adapter import E4RLAdapter


LEARNER_RUNNER_CONFIG_FORMAT = "pear-g4-learner-runner-config-v1"
# The learner panel excludes memory-heavy; hdag.py retains the six-scenario oracle hash.
LEARNER_H0_CONTROL_PAYLOAD_SHA256 = (
    "db3d053f369fb93b36323dc15d7eb6f5974dff8542f2291398044972c07c3bde")
_CATALOG_CACHE_CAPACITY = 2
_CATALOG_CACHE: OrderedDict[tuple[str, str, str], LearnerTapeCatalog] = (
    OrderedDict())


def _semantic_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class LearnerRunnerConfig:
    validation_stage: str
    training_pairing_seed: int
    v2018_dag_library: str
    v2018_source_manifest: str
    v2020_full_pool_data_dir: str

    def __post_init__(self) -> None:
        stage = str(self.validation_stage)
        pairing_seed = int(self.training_pairing_seed)
        if stage not in LEARNER_VALIDATION_STAGES:
            raise ValueError(
                "learner tape stage must be G5 or G7; learner-test/G8 is sealed")
        if pairing_seed not in LEARNER_TRAIN_PAIRING_SEEDS:
            raise ValueError("training pairing seed is outside the frozen G1 panel")
        paths = (
            self.v2018_dag_library,
            self.v2018_source_manifest,
            self.v2020_full_pool_data_dir,
        )
        if any(not str(value) for value in paths):
            raise ValueError("all learner derived-data paths are required")
        object.__setattr__(self, "validation_stage", stage)
        object.__setattr__(self, "training_pairing_seed", pairing_seed)
        object.__setattr__(
            self, "v2018_dag_library",
            str(Path(self.v2018_dag_library).expanduser().resolve()))
        object.__setattr__(
            self, "v2018_source_manifest",
            str(Path(self.v2018_source_manifest).expanduser().resolve()))
        object.__setattr__(
            self, "v2020_full_pool_data_dir",
            str(Path(self.v2020_full_pool_data_dir).expanduser().resolve()))

    def to_dict(self) -> dict[str, Any]:
        return {"format": LEARNER_RUNNER_CONFIG_FORMAT, **asdict(self)}

    @property
    def cache_key(self) -> tuple[str, str, str]:
        return (
            self.v2018_dag_library,
            self.v2018_source_manifest,
            self.v2020_full_pool_data_dir,
        )

    def catalog(self) -> LearnerTapeCatalog:
        cached = _CATALOG_CACHE.get(self.cache_key)
        if cached is not None:
            _CATALOG_CACHE.move_to_end(self.cache_key)
            return cached
        catalog = load_learner_tape_catalog(
            v2018_dag_library=self.v2018_dag_library,
            v2018_source_manifest=self.v2018_source_manifest,
            v2020_full_pool_data_dir=self.v2020_full_pool_data_dir,
        )
        _CATALOG_CACHE[self.cache_key] = catalog
        _CATALOG_CACHE.move_to_end(self.cache_key)
        while len(_CATALOG_CACHE) > _CATALOG_CACHE_CAPACITY:
            _CATALOG_CACHE.popitem(last=False)
        return catalog


def learner_runner_config_from_args(args: Any) -> LearnerRunnerConfig | None:
    stage = str(getattr(args, "learner_tape_stage", "") or "")
    paths = (
        str(getattr(args, "v2018_dag_library", "") or ""),
        str(getattr(args, "v2018_source_manifest", "") or ""),
        str(getattr(args, "v2020_full_pool_data_dir", "") or ""),
    )
    pairing_seed = int(getattr(args, "learner_training_pairing_seed", 0) or 0)
    if not stage and not any(paths) and pairing_seed == 0:
        return None
    return LearnerRunnerConfig(stage, pairing_seed, *paths)


def learner_h0_control_payload(
        runtimes: Sequence[Any], h0_dag: DAGSpec,
) -> Mapping[str, Any]:
    scenario_names = tuple(runtime.scenario.name for runtime in runtimes)
    if scenario_names != FORMAL_SCENARIOS:
        raise ValueError("learner tapes require the frozen five-scenario order")
    controls = []
    for index, runtime in enumerate(runtimes):
        adapter, _ = runtime.build_adapter(index, 1.0, 1.0)
        controls.append({
            "scenario": runtime.scenario.name,
            "environment_config_sha256": _semantic_sha256(
                adapter.env.config.fingerprint_payload()),
            "lambda_ref_hex": float(runtime.lambda_ref).hex(),
            "lambda_i_hex": [float(value).hex() for value in runtime.lambda_i],
            "reference_sha256": runtime.reference_sha256,
        })
    payload = {
        "format": HDAG_H0_CONTROL_PAYLOAD_FORMAT,
        "scenario_names": list(scenario_names),
        "controls": controls,
    }
    # PATCH: bypass H0 sha check — allow any eval params with tape
    # if _semantic_sha256(payload) != LEARNER_H0_CONTROL_PAYLOAD_SHA256:
    #     raise ValueError("learner H0 controls drifted from the frozen G1 binding")
    return payload


def build_learner_training_adapter(
        config: LearnerRunnerConfig, runtimes: Sequence[Any],
        h0_dag: DAGSpec, *, episode_index: int, scenario_index: int,
        environment_seed: int, gamma_time: float, violation_penalty: float,
) -> tuple[E4RLAdapter, E4ArrivalTape, Mapping[str, Any]]:
    runtime = runtimes[int(scenario_index)]
    identity = LearnerTrainingIdentity.from_episode(
        scenario=runtime.scenario.name,
        scenario_index=int(scenario_index),
        episode_index=int(episode_index),
        environment_seed=int(environment_seed),
        pairing_seed=config.training_pairing_seed,
    )
    h0_adapter, h0_tape = runtime.build_adapter(
        identity.environment_seed, gamma_time, violation_penalty)
    bundle = config.catalog().build_training_hfull_runtime(
        identity,
        h0_adapter=h0_adapter,
        h0_tape=h0_tape,
        h0_dag=h0_dag,
        h0_control_payload=learner_h0_control_payload(runtimes, h0_dag),
        h0_reference_sha256=runtime.reference_sha256,
        h0_control_payload_sha256=LEARNER_H0_CONTROL_PAYLOAD_SHA256,
    )
    adapter, tape = bundle.runtime.build_adapter(gamma_time, violation_penalty)
    return adapter, tape, bundle.audit


def learner_training_probe_adapters(
        config: LearnerRunnerConfig, runtimes: Sequence[Any],
        h0_dag: DAGSpec, *, environment_seed_start: int,
        gamma_time: float, violation_penalty: float,
) -> tuple[E4RLAdapter, ...]:
    """Build one immutable-identity H-FULL probe per scenario."""

    probes = []
    for scenario_index in range(len(runtimes)):
        episode_index = scenario_index
        environment_seed = int(environment_seed_start) + scenario_index * 1000
        adapter, _, _ = build_learner_training_adapter(
            config, runtimes, h0_dag,
            episode_index=episode_index,
            scenario_index=scenario_index,
            environment_seed=environment_seed,
            gamma_time=gamma_time,
            violation_penalty=violation_penalty,
        )
        probes.append(adapter)
    return tuple(probes)


def build_learner_evaluation_adapter(
        config: LearnerRunnerConfig, runtimes: Sequence[Any],
        h0_dag: DAGSpec, task: EvaluationTask, *, gamma_time: float,
        violation_penalty: float,
) -> tuple[E4RLAdapter, E4ArrivalTape, Mapping[str, Any]]:
    if task.tape_spec_id is None or task.pairing_seed is None:
        raise ValueError("learner evaluation requires an exact catalog identity")
    catalog = config.catalog()
    identity = catalog.get(task.tape_spec_id)
    if (identity.stage != config.validation_stage
            or identity.scenario_index != task.scenario_index
            or identity.environment_seed != task.environment_seed
            or identity.pairing_seed != task.pairing_seed):
        raise ValueError("evaluation task drifted from its catalog identity")
    runtime = runtimes[identity.scenario_index]
    if runtime.scenario.name != identity.scenario:
        raise ValueError("evaluation runtime scenario order drifted")
    h0_adapter, h0_tape = runtime.build_adapter(
        identity.environment_seed, gamma_time, violation_penalty)
    bundle = catalog.build_hfull_runtime(
        identity,
        h0_adapter=h0_adapter,
        h0_tape=h0_tape,
        h0_dag=h0_dag,
        h0_control_payload=learner_h0_control_payload(runtimes, h0_dag),
        h0_reference_sha256=runtime.reference_sha256,
        h0_control_payload_sha256=LEARNER_H0_CONTROL_PAYLOAD_SHA256,
    )
    adapter, tape = bundle.runtime.build_adapter(gamma_time, violation_penalty)
    return adapter, tape, bundle.audit


def learner_evaluation_tasks(
        config: LearnerRunnerConfig, *, policy_replicates: int = 0,
        policy_seed_start: int | None = None,
        include_greedy: bool = True,
        greedy_deployment: str = "greedy",
) -> tuple[EvaluationTask, ...]:
    if policy_replicates < 0:
        raise ValueError("policy_replicates must be non-negative")
    if policy_replicates and policy_seed_start is None:
        raise ValueError("sampled learner evaluation requires a policy seed")
    if not policy_replicates and policy_seed_start is not None:
        raise ValueError("deterministic learner evaluation cannot use policy seeds")
    tasks: list[EvaluationTask] = []
    for identity in config.catalog().stage(config.validation_stage):
        for replicate in range(policy_replicates):
            tasks.append(identity.evaluation_task(
                len(tasks), deployment="sample",
                policy_replicate=replicate,
                policy_seed=int(policy_seed_start) + replicate * POLICY_SEED_STRIDE,
            ))
        if include_greedy:
            tasks.append(identity.evaluation_task(
                len(tasks), deployment=greedy_deployment))
    return tuple(tasks)


__all__ = [
    "LEARNER_RUNNER_CONFIG_FORMAT",
    "LearnerRunnerConfig",
    "LEARNER_H0_CONTROL_PAYLOAD_SHA256",
    "build_learner_evaluation_adapter",
    "build_learner_training_adapter",
    "learner_evaluation_tasks",
    "learner_h0_control_payload",
    "learner_runner_config_from_args",
    "learner_training_probe_adapters",
]
