#!/usr/bin/env python3
"""Train and evaluate exact-action E4 DQN-family baselines."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Iterable, Mapping, Optional

import numpy as np
import torch


D2D_ROOT = Path(__file__).resolve().parent
if str(D2D_ROOT) not in sys.path:
    sys.path.insert(0, str(D2D_ROOT))

from run_e4_validation import (  # noqa: E402
    SCENARIO_NAMES,
    ScenarioSpec,
    _build_config,
    _reference_problem,
    build_scenarios,
    build_validation_dag,
)
from src.E4.dqn import (  # noqa: E402
    E4CandidateQNetwork,
    E4PNCandidateQNetwork,
    E4DQNConfig,
    E4DQNTrainer,
    E4_DQN_ALGORITHMS,
    make_candidate_q_network,
)
from src.E4.decision_bearing import (  # noqa: E402
    DECISION_BEARING_ACTION_SPACES,
    DecisionBearingAdapter,
)
from src.E4.decision_budget import (  # noqa: E402
    EnvironmentBudgetExceeded,
    EnvironmentDecisionBudget,
)
from src.E4.model import E4ArrivalTape, E4Environment  # noqa: E402
from src.E4.learner_runner import (  # noqa: E402
    LearnerRunnerConfig,
    build_learner_evaluation_adapter,
    build_learner_training_adapter,
    learner_evaluation_tasks,
    learner_runner_config_from_args,
    learner_training_probe_adapters,
)
from src.E4.parallel_evaluation import (  # noqa: E402
    DEFAULT_EVALUATION_WORKERS,
    EVALUATION_DEVICE,
    EVALUATION_START_METHOD,
    THREAD_LIMITS,
    EvaluationTask,
    ParallelEvaluationResult,
    configure_worker_runtime,
    deterministic_tasks,
    run_parallel_evaluation,
    worker_payload,
)
from src.E4.rl_adapter import (  # noqa: E402
    E4RLAdapter,
    EpisodeLoadContext,
    RLObservation,
    RLStage,
)
from src.E4.rl_experiment import run_rl_episode  # noqa: E402
from src.E4.rl_features import (  # noqa: E402
    E4FeatureContext,
    batch_packed_states,
    pack_observation,
)
from src.E4.pn_graph import PNGraphProjector  # noqa: E402
from src.E4.pn_rl import (  # noqa: E402
    E4_DEFAULT_FORMAL_ENCODER,
    E4_LEARNED_ENCODERS,
    batch_learned_states,
    project_observation,
)


RUN_FORMAT = "e4-dqn-baseline-run-v7"
CHECKPOINT_FORMAT = "e4-dqn-baseline-run-checkpoint-v7"
TRAINING_STATE_FORMAT = "e4-dqn-baseline-training-state-v1"
TRAINING_POLICY_CONTRACT = "hierarchical-epsilon-greedy-exact-candidates-v1"
EVALUATION_POLICY_CONTRACT = "deterministic-greedy-exact-candidate-argmax-v1"
ENVIRONMENT_BUDGET_TERMINAL_FORMAT = "e4-environment-budget-terminal-v1"


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("ascii")


def _semantic_sha(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _chunk_environment_decisions(chunk: Mapping[str, Any]) -> int:
    terminal = chunk.get("environment_budget_terminal")
    if terminal is not None:
        if (not isinstance(terminal, Mapping)
                or terminal.get("format") != ENVIRONMENT_BUDGET_TERMINAL_FORMAT):
            raise ValueError("environment-budget terminal audit is malformed")
        return int(terminal["accepted_environment_decisions"])
    return int(chunk["audit"]["metrics"]
               ["decision_bearing_action_accounting"]
               ["environment_decisions"])


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="ascii") as handle:
        json.dump(value, handle, sort_keys=True, indent=2, ensure_ascii=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _atomic_torch_save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(value, temporary)
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _git_metadata() -> dict[str, Any]:
    injected = os.environ.get("E4_GIT_METADATA_JSON")
    if injected is not None:
        try:
            value = json.loads(injected)
        except json.JSONDecodeError as exc:
            raise ValueError("E4_GIT_METADATA_JSON is not valid JSON") from exc
        required = {"sha", "branch", "status_short", "diff_sha256"}
        if (not isinstance(value, dict) or set(value) != required
                or any(not isinstance(value[name], str) for name in required)
                or len(value["sha"]) not in {40, 64}
                or len(value["diff_sha256"]) != 64):
            raise ValueError("E4_GIT_METADATA_JSON has an invalid contract")
        return {name: value[name] for name in sorted(required)}

    def run(*arguments: str) -> str:
        result = subprocess.run(
            ["git", *arguments], cwd=D2D_ROOT.parent,
            check=True, capture_output=True, text=True)
        return result.stdout.strip()

    return {
        "sha": run("rev-parse", "HEAD"),
        "branch": run("branch", "--show-current"),
        "status_short": run("status", "--short"),
        "diff_sha256": hashlib.sha256(
            run("diff", "--binary", "HEAD").encode("utf-8")).hexdigest(),
    }


def _source_hashes() -> dict[str, str]:
    relative_paths = (
        "D2D/run_e4_dqn_baseline.py",
        "D2D/run_e4_validation.py",
        "D2D/src/E4/model.py",
        "D2D/src/E4/parallel_evaluation.py",
        "D2D/src/E4/learner_runner.py",
        "D2D/src/E4/learner_tape_catalog.py",
        "D2D/src/E4/hdag.py",
        "D2D/src/E4/g3_families.py",
        "D2D/src/E4/v2020_full_pool.py",
        "D2D/src/alibaba_v2018/multi_dag.py",
        "D2D/src/E4/reference_load.py",
        "D2D/src/E4/rl_adapter.py",
        "D2D/src/E4/decision_bearing.py",
        "D2D/src/E4/decision_budget.py",
        "D2D/src/E4/rl_experiment.py",
        "D2D/src/E4/rl_features.py",
        "D2D/src/E4/pn_graph.py",
        "D2D/src/E4/pn_gat.py",
        "D2D/src/E4/pn_rl.py",
        "D2D/src/E4/dqn.py",
        "D2D/src/DQN/rainbow_components.py",
    )
    root = D2D_ROOT.parent
    return {
        relative: _sha256_file(root / relative)
        for relative in relative_paths
    }


@dataclass(frozen=True)
class ScenarioRuntime:
    scenario: ScenarioSpec
    warmup_slots: int
    measurement_slots: int
    drain_slots: int
    lambda_ref: float
    lambda_i: tuple[float, ...]
    reference_sha256: str

    @property
    def arrival_horizon(self) -> int:
        return self.warmup_slots + self.measurement_slots

    @property
    def closeout_horizon(self) -> int:
        return self.arrival_horizon + self.drain_slots

    def build_adapter(
            self, environment_seed: int, gamma_time: float,
            violation_penalty: float) -> tuple[E4RLAdapter, E4ArrivalTape]:
        dag = build_validation_dag()
        config = _build_config(
            self.scenario, self.warmup_slots, self.measurement_slots)
        tape = E4ArrivalTape.generate(
            lambdas=self.lambda_i,
            horizon=self.arrival_horizon,
            seed=int(environment_seed),
            dag_ids=(dag.dag_id,),
            deadline_budget=self.scenario.deadline_budget,
            input_bits=self.scenario.input_bits,
            output_bits=self.scenario.output_bits,
        )
        env = E4Environment(config, (dag,), tape=tape)
        load = EpisodeLoadContext(
            lambda_i=self.lambda_i,
            lambda_ref=self.lambda_ref,
            eta=self.scenario.eta,
        )
        return E4RLAdapter(
            env, load,
            arrival_horizon=self.arrival_horizon,
            closeout_horizon=self.closeout_horizon,
            gamma_time=gamma_time,
            violation_penalty=violation_penalty,
        ), tape

    def payload(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario.payload(),
            "warmup_slots": self.warmup_slots,
            "measurement_slots": self.measurement_slots,
            "drain_slots": self.drain_slots,
            "arrival_horizon": self.arrival_horizon,
            "closeout_horizon": self.closeout_horizon,
            "lambda_ref": self.lambda_ref,
            "lambda_i": list(self.lambda_i),
            "lambda_total": sum(self.lambda_i),
            "reference_sha256": self.reference_sha256,
        }


_DQN_EVALUATION_NETWORK: Optional[
    E4CandidateQNetwork | E4PNCandidateQNetwork] = None
_DQN_EVALUATION_FEATURE_CONTEXT: Optional[E4FeatureContext] = None
_DQN_EVALUATION_ENCODER = ""
_DQN_EVALUATION_RUNTIMES: tuple[ScenarioRuntime, ...] = ()
_DQN_EVALUATION_GAMMA_TIME = 0.0
_DQN_EVALUATION_VIOLATION_PENALTY = 0.0
_DQN_EVALUATION_DECISION_BEARING_ACTION_SPACE = "off"
_DQN_EVALUATION_LEARNER_CONFIG: LearnerRunnerConfig | None = None

DECISION_BEARING_MODES = ("off", *DECISION_BEARING_ACTION_SPACES)


@dataclass
class ActiveTrainingEpisode:
    episode_index: int
    scenario_index: int
    environment_seed: int
    tape_semantic_sha256: str
    adapter: E4RLAdapter
    observation: Optional[RLObservation] = None
    learner_tape_runtime: Optional[Mapping[str, Any]] = None


@dataclass(frozen=True)
class CollectedTrainingChunk:
    decisions: int
    updates: tuple[dict[str, Any], ...]
    active_episode: Optional[ActiveTrainingEpisode]
    next_episode_index: int
    chunk_audits: tuple[dict[str, Any], ...]
    environment_budget_stopped: bool = False


def _build_runtimes(
        scenario_names: tuple[str, ...], warmup: int,
        measurement: int, drain: int) -> tuple[ScenarioRuntime, ...]:
    scenarios = {row.name: row for row in build_scenarios()}
    dag = build_validation_dag()
    result = []
    for name in scenario_names:
        scenario = scenarios[name]
        if drain < max(scenario.deadline_budget):
            raise ValueError(
                f"drain_slots={drain} is shorter than {name}'s maximum "
                f"deadline {max(scenario.deadline_budget)}")
        config = _build_config(scenario, warmup, measurement)
        reference = _reference_problem(scenario, config, dag).solve()
        rates = tuple(reference.lambda_i(scenario.eta, scenario.origin_shares))
        if not math.isclose(
                sum(rates), scenario.eta * reference.lambda_ref,
                rel_tol=1e-10, abs_tol=1e-12):
            raise RuntimeError("lambda_i does not reconstruct eta * lambda_ref")
        result.append(ScenarioRuntime(
            scenario=scenario,
            warmup_slots=warmup,
            measurement_slots=measurement,
            drain_slots=drain,
            lambda_ref=reference.lambda_ref,
            lambda_i=rates,
            reference_sha256=reference.semantic_sha256,
        ))
    return tuple(result)


def _pn_topology_sha256(
        runtimes: tuple[ScenarioRuntime, ...], *, encoder: str,
        gamma_time: float, violation_penalty: float) -> tuple[str, ...]:
    if encoder == "mlp":
        return ()
    values = set()
    for index, runtime in enumerate(runtimes):
        adapter, _ = runtime.build_adapter(
            index, float(gamma_time), float(violation_penalty))
        values.add(PNGraphProjector.from_environment(
            adapter.env).topology.topology_sha256)
    return tuple(sorted(values))


def _parse_scenarios(value: str) -> tuple[str, ...]:
    names = tuple(item.strip() for item in value.split(",") if item.strip())
    if not names:
        raise ValueError("at least one scenario is required")
    if len(set(names)) != len(names):
        raise ValueError("scenario names must not repeat")
    unknown = set(names) - set(SCENARIO_NAMES)
    if unknown:
        raise ValueError(f"unknown scenarios: {sorted(unknown)}")
    return names


def _experiment_config(
        args: argparse.Namespace, scenario_names: tuple[str, ...],
        dqn_config: E4DQNConfig,
        runtimes: tuple[ScenarioRuntime, ...],
        learner_config: LearnerRunnerConfig | None = None) -> dict[str, Any]:
    environment_ceiling = int(args.environment_decision_ceiling)
    return {
        "format": RUN_FORMAT,
        "algorithm": args.algorithm,
        "algorithm_id": f"{args.encoder}-{args.algorithm}",
        "encoder": args.encoder,
        "device": args.device,
        "max_decisions": int(args.max_decisions),
        "training_budget_ceiling_decisions": int(args.max_decisions),
        "training_budget_unit": "policy-invocations",
        "environment_decision_budget_enforced": environment_ceiling > 0,
        "environment_decision_budget_ceiling": (
            environment_ceiling if environment_ceiling > 0 else None),
        "environment_decision_budget_unit": "exact-environment-actions",
        "training_target_control": "session-scoped-v1",
        "training_workers": 1,
        "training_collection": "inline-v1",
        "decision_bearing_action_space": (
            args.decision_bearing_action_space),
        "replay_memory_limit_gib": float(args.replay_memory_limit_gib),
        "checkpoint_decisions": int(args.checkpoint_decisions),
        "episodes_limit": int(args.episodes_limit),
        "training_seed": int(args.training_seed),
        "environment_seed_start": int(args.environment_seed_start),
        "evaluation_seed_start": int(args.evaluation_seed_start),
        "evaluation_episodes_per_scenario": int(
            args.evaluation_episodes_per_scenario),
        "evaluation_workers": int(args.evaluation_workers),
        "evaluation_device": EVALUATION_DEVICE,
        "evaluation_start_method": EVALUATION_START_METHOD,
        "evaluation_thread_limits": dict(THREAD_LIMITS),
        "scenario_names": list(scenario_names),
        "gamma_time": float(args.gamma_time),
        "violation_penalty": float(args.violation_penalty),
        "primary_deployment": "greedy",
        "training_policy_contract": TRAINING_POLICY_CONTRACT,
        "evaluation_policy_contract": EVALUATION_POLICY_CONTRACT,
        "dqn": asdict(dqn_config),
        "scenarios": [runtime.payload() for runtime in runtimes],
        **({} if learner_config is None else {
            "learner_tape": learner_config.to_dict()}),
    }


def _wrap_adapter(
        base_adapter: E4RLAdapter, decision_bearing_action_space: str,
        environment_budget: EnvironmentDecisionBudget | None = None,
        ) -> E4RLAdapter:
    mode = str(decision_bearing_action_space)
    if mode not in DECISION_BEARING_MODES:
        raise ValueError("unknown decision-bearing action space")
    if mode == "off":
        if environment_budget is not None:
            raise ValueError(
                "environment-decision budget requires a decision-bearing adapter")
        return base_adapter
    return DecisionBearingAdapter(
        base_adapter, action_space=mode,
        environment_budget=environment_budget)


def _new_active_episode(
        episode_index: int, runtimes: tuple[ScenarioRuntime, ...],
        environment_seed_start: int, gamma_time: float,
        violation_penalty: float,
        decision_bearing_action_space: str = "off",
        environment_budget: EnvironmentDecisionBudget | None = None,
        learner_config: LearnerRunnerConfig | None = None,
        ) -> ActiveTrainingEpisode:
    scenario_index = int(episode_index) % len(runtimes)
    scenario_round = int(episode_index) // len(runtimes)
    environment_seed = (
        int(environment_seed_start)
        + scenario_index * 1000 + scenario_round)
    learner_audit = None
    if learner_config is None:
        base_adapter, tape = runtimes[scenario_index].build_adapter(
            environment_seed, gamma_time, violation_penalty)
    else:
        base_adapter, tape, learner_audit = build_learner_training_adapter(
            learner_config, runtimes, build_validation_dag(),
            episode_index=int(episode_index), scenario_index=scenario_index,
            environment_seed=environment_seed, gamma_time=gamma_time,
            violation_penalty=violation_penalty)
    adapter = _wrap_adapter(
        base_adapter, decision_bearing_action_space, environment_budget)
    return ActiveTrainingEpisode(
        episode_index=int(episode_index),
        scenario_index=scenario_index,
        environment_seed=environment_seed,
        tape_semantic_sha256=tape.semantic_sha256,
        adapter=adapter,
        learner_tape_runtime=learner_audit,
    )


def _active_episode_payload(
        active: Optional[ActiveTrainingEpisode], *,
        decision_bearing_action_space: str = "off",
        ) -> Optional[dict[str, Any]]:
    if active is None:
        return None
    observation = active.observation or active.adapter.observe()
    if active.adapter.env.closed or not observation.controllable:
        raise RuntimeError("active checkpoint must be an open decision state")
    adapter_state = active.adapter.state_dict()
    if observation.candidate_digest != adapter_state["candidate_digest"]:
        raise RuntimeError("active observation candidate digest drifted")
    if observation.state_digest != adapter_state["state_digest"]:
        raise RuntimeError("active observation state digest drifted")
    return {
        "episode_index": active.episode_index,
        "scenario_index": active.scenario_index,
        "environment_seed": active.environment_seed,
        "tape_semantic_sha256": active.tape_semantic_sha256,
        "decision_bearing_action_space": decision_bearing_action_space,
        "candidate_digest": observation.candidate_digest,
        "state_digest": observation.state_digest,
        "adapter": adapter_state,
        **({} if active.learner_tape_runtime is None else {
            "learner_tape_runtime": dict(active.learner_tape_runtime)}),
    }


def _restore_active_episode(
        payload: Optional[Mapping[str, Any]],
        runtimes: tuple[ScenarioRuntime, ...], *,
        gamma_time: float,
        violation_penalty: float,
        decision_bearing_action_space: str = "off",
        environment_budget: EnvironmentDecisionBudget | None = None,
        learner_config: LearnerRunnerConfig | None = None,
        ) -> Optional[ActiveTrainingEpisode]:
    if payload is None:
        return None
    scenario_index = int(payload["scenario_index"])
    if not 0 <= scenario_index < len(runtimes):
        raise ValueError("active checkpoint scenario index is out of range")
    environment_seed = int(payload["environment_seed"])
    learner_audit = None
    if learner_config is None:
        base_adapter, tape = runtimes[scenario_index].build_adapter(
            environment_seed, gamma_time, violation_penalty)
    else:
        base_adapter, tape, learner_audit = build_learner_training_adapter(
            learner_config, runtimes, build_validation_dag(),
            episode_index=int(payload["episode_index"]),
            scenario_index=scenario_index,
            environment_seed=environment_seed, gamma_time=gamma_time,
            violation_penalty=violation_penalty)
    if payload.get("decision_bearing_action_space", "off") != (
            decision_bearing_action_space):
        raise ValueError("restored decision-bearing action space changed")
    adapter = _wrap_adapter(
        base_adapter, decision_bearing_action_space, environment_budget)
    if tape.semantic_sha256 != payload["tape_semantic_sha256"]:
        raise ValueError("active checkpoint tape digest mismatch")
    if payload.get("learner_tape_runtime") != learner_audit:
        raise ValueError("active checkpoint learner tape identity mismatch")
    observation = adapter.load_state_dict(payload["adapter"])
    if observation.candidate_digest != payload["candidate_digest"]:
        raise ValueError("restored active candidate digest mismatch")
    if observation.state_digest != payload["state_digest"]:
        raise ValueError("restored active state digest mismatch")
    if adapter.env.closed or not observation.controllable:
        raise ValueError("restored active checkpoint is not an open decision state")
    return ActiveTrainingEpisode(
        episode_index=int(payload["episode_index"]),
        scenario_index=scenario_index,
        environment_seed=environment_seed,
        tape_semantic_sha256=tape.semantic_sha256,
        adapter=adapter,
        observation=observation,
        learner_tape_runtime=learner_audit,
    )


def _collect_training_chunk(
        trainer: E4DQNTrainer, *,
        decision_budget: int,
        active_episode: Optional[ActiveTrainingEpisode],
        next_episode_index: int,
        runtimes: tuple[ScenarioRuntime, ...],
        environment_seed_start: int,
        gamma_time: float,
        violation_penalty: float,
        episodes_limit: int,
        decision_bearing_action_space: str = "off",
        environment_budget: EnvironmentDecisionBudget | None = None,
        learner_config: LearnerRunnerConfig | None = None,
        ) -> CollectedTrainingChunk:
    target = int(decision_budget)
    if target <= 0:
        raise ValueError("training chunk decision budget must be positive")
    decision_start = trainer.transitions_seen
    decision_stop = decision_start + target
    updates: list[dict[str, Any]] = []
    chunk_audits: list[dict[str, Any]] = []
    active = active_episode
    episode_index = int(next_episode_index)
    environment_budget_stopped = False

    if environment_budget is not None:
        if decision_bearing_action_space == "off":
            raise ValueError(
                "environment-decision budget requires decision-bearing collection")
        if active is not None:
            attached = getattr(active.adapter, "environment_budget", None)
            if attached is not environment_budget:
                raise ValueError(
                    "active episode is not bound to the shared environment budget")

    while trainer.transitions_seen < decision_stop:
        if (environment_budget is not None
                and (environment_budget.remaining == 0
                     or environment_budget.stop_reason is not None)):
            environment_budget_stopped = True
            break
        if active is None:
            if episode_index >= int(episodes_limit):
                raise RuntimeError(
                    "episodes_limit was reached before the decision budget")
            active = _new_active_episode(
                episode_index, runtimes, environment_seed_start,
                gamma_time, violation_penalty,
                decision_bearing_action_space, environment_budget,
                learner_config)
        elif active.episode_index != episode_index:
            raise RuntimeError("active episode index does not match continuation index")

        pn_projector = (
            PNGraphProjector.from_environment(active.adapter.env)
            if trainer.config.encoder == "pn-gat" else None)

        def learn_transition(transition) -> None:
            if trainer.transitions_seen >= decision_stop:
                raise RuntimeError("training exceeded its exact decision budget")
            trainer.add_transition(
                transition, pn_projector=pn_projector)
            update = trainer.learn()
            if update is not None:
                updates.append(asdict(update))

        remaining = decision_stop - trainer.transitions_seen
        before_call = trainer.transitions_seen
        budget_before_call = (
            None if environment_budget is None else environment_budget.snapshot())
        action_accounting_before_call = (
            None if environment_budget is None
            else active.adapter.action_accounting())
        try:
            result = run_rl_episode(
                active.adapter,
                lambda observation: trainer.select_action(
                    observation, explore=True, pn_projector=pn_projector),
                on_transition=learn_transition,
                max_decisions=(1 if environment_budget is not None else remaining),
                initial_observation=active.observation,
            )
        except EnvironmentBudgetExceeded as exc:
            if environment_budget is None:
                raise
            environment_budget_stopped = True
            action_accounting_after_call = active.adapter.action_accounting()
            action_delta = {
                name: int(action_accounting_after_call[name]) - int(value)
                for name, value in action_accounting_before_call.items()
            }
            accepted_environment_decisions = (
                environment_budget.consumed
                - int(budget_before_call["consumed"]))
            if (min(action_delta.values(), default=0) < 0
                    or action_delta["environment_decisions"]
                    != accepted_environment_decisions):
                raise RuntimeError(
                    "DQN environment-budget terminal accounting is inconsistent")
            chunk_audits.append({
                "episode_index": active.episode_index,
                "scenario_index": active.scenario_index,
                "scenario": runtimes[active.scenario_index].scenario.name,
                "environment_seed": active.environment_seed,
                "tape_semantic_sha256": active.tape_semantic_sha256,
                "environment_budget_terminal": {
                    "format": ENVIRONMENT_BUDGET_TERMINAL_FORMAT,
                    "accepted_environment_decisions": (
                        accepted_environment_decisions),
                    "attempted_environment_decisions": int(exc.cost),
                    "action_accounting": action_delta,
                    "budget_start": budget_before_call,
                    "budget_stop": environment_budget.snapshot(),
                    "stop_reason": environment_budget.stop_reason,
                },
                "decision_bearing_coverage": (
                    active.adapter.coverage_snapshot()),
                "environment_decision_budget": (
                    active.adapter.environment_budget_snapshot()),
                **({} if active.learner_tape_runtime is None else {
                    "learner_tape_runtime": dict(
                        active.learner_tape_runtime)}),
            })
            if active.observation is None:
                current_base = active.adapter.base.observe()
                if current_base.stage != RLStage.ADVANCE:
                    active.observation = active.adapter.observe()
                else:
                    active = None
            break
        progressed = trainer.transitions_seen - before_call
        if progressed != result.audit.controllable_decisions:
            raise RuntimeError("replay progress disagrees with episode audit")
        chunk_audit = {
            "episode_index": active.episode_index,
            "scenario_index": active.scenario_index,
            "scenario": runtimes[active.scenario_index].scenario.name,
            "environment_seed": active.environment_seed,
            "tape_semantic_sha256": active.tape_semantic_sha256,
            "audit": result.audit.to_dict(),
            **({} if active.learner_tape_runtime is None else {
                "learner_tape_runtime": dict(active.learner_tape_runtime)}),
        }
        if decision_bearing_action_space != "off":
            chunk_audit["decision_bearing_coverage"] = (
                active.adapter.coverage_snapshot())
            chunk_audit["environment_decision_budget"] = (
                active.adapter.environment_budget_snapshot())
        chunk_audits.append(chunk_audit)
        active.observation = result.observation
        if result.audit.closed:
            active = None
            episode_index += 1
        elif progressed <= 0:
            raise RuntimeError("open E4 training chunk made no decision progress")

    accepted = trainer.transitions_seen - decision_start
    if trainer.transitions_seen != decision_stop and environment_budget is None:
        raise RuntimeError("training chunk missed its exact decision budget")
    return CollectedTrainingChunk(
        decisions=accepted,
        updates=tuple(updates),
        active_episode=active,
        next_episode_index=episode_index,
        chunk_audits=tuple(chunk_audits),
        environment_budget_stopped=environment_budget_stopped,
    )


def _training_row(
        chunk: CollectedTrainingChunk, *,
        chunk_index: int,
        decision_start: int,
        update_start: int,
        trainer: E4DQNTrainer,
        runtime_seconds: float,
        environment_decision_start: int | None = None,
        environment_decision_stop: int | None = None,
        row_kind: str = "learner-update",
        ) -> dict[str, Any]:
    if row_kind not in {"learner-update", "environment-only"}:
        raise ValueError("unknown DQN training row kind")
    environment_decisions = (
        None if environment_decision_start is None
        else int(environment_decision_stop) - int(environment_decision_start))
    payload = {
        "chunk_index": int(chunk_index),
        "decision_start": int(decision_start),
        "decision_stop": trainer.transitions_seen,
        "decisions": int(chunk.decisions),
        "decision_unit": "policy-invocations",
        "environment_decision_start": environment_decision_start,
        "environment_decision_stop": environment_decision_stop,
        "environment_decisions": environment_decisions,
        "update_start": int(update_start),
        "update_stop": trainer.updates,
        "update_count": len(chunk.updates),
        "next_episode_index": chunk.next_episode_index,
        "active_episode": chunk.active_episode is not None,
        "runtime_seconds": float(runtime_seconds),
        "epsilon": trainer.epsilon,
        "loss_mean": _mean(row["loss"] for row in chunk.updates),
        "absolute_td_mean": _mean(
            row["absolute_td_mean"] for row in chunk.updates),
        "chunks": list(chunk.chunk_audits),
    }
    if row_kind == "environment-only":
        payload["row_kind"] = row_kind
    return payload


def _validate_training_history(
        rows: list[dict[str, Any]], *,
        transitions_seen: int,
        updates: int) -> None:
    decision_cursor = 0
    update_cursor = 0
    environment_only_seen = False
    for index, row in enumerate(rows):
        if int(row["chunk_index"]) != index:
            raise ValueError("training history chunk index is inconsistent")
        row_kind = row.get("row_kind", "learner-update")
        if row_kind not in {"learner-update", "environment-only"}:
            raise ValueError("training history row kind is invalid")
        if environment_only_seen:
            raise ValueError(
                "environment-only DQN training history row must be terminal")
        if row_kind == "environment-only":
            environment_only_seen = True
        decision_start = int(row["decision_start"])
        decision_stop = int(row["decision_stop"])
        update_start = int(row["update_start"])
        update_stop = int(row["update_stop"])
        expected_progress = row_kind == "learner-update"
        if (decision_start != decision_cursor
                or decision_stop < decision_start
                or (decision_stop > decision_start) != expected_progress):
            raise ValueError("training history decision range is inconsistent")
        if int(row["decisions"]) != decision_stop - decision_start:
            raise ValueError("training history decision count is inconsistent")
        if update_start != update_cursor or update_stop < update_start:
            raise ValueError("training history update range is inconsistent")
        if int(row["update_count"]) != update_stop - update_start:
            raise ValueError("training history update count is inconsistent")
        if update_stop - update_start > decision_stop - decision_start:
            raise ValueError("training history has multiple updates per transition")
        decision_cursor = decision_stop
        update_cursor = update_stop
    if decision_cursor != int(transitions_seen) or update_cursor != int(updates):
        raise ValueError("training history does not match trainer counters")


def _validate_environment_budget_history(
        rows: Iterable[Mapping[str, Any]],
        budget: EnvironmentDecisionBudget | None) -> None:
    cursor = 0
    for row in rows:
        row_kind = row.get("row_kind", "learner-update")
        start = row.get("environment_decision_start")
        stop = row.get("environment_decision_stop")
        if budget is None:
            if (row_kind == "environment-only"
                    or start is not None or stop is not None):
                raise ValueError(
                    "unbudgeted DQN history contains an environment cursor")
            continue
        if start is None or stop is None:
            raise ValueError("budgeted DQN history lacks an environment cursor")
        start_value = int(start)
        stop_value = int(stop)
        if start_value != cursor or stop_value < start_value:
            raise ValueError("DQN environment budget cursor is inconsistent")
        if int(row.get("environment_decisions", -1)) != (
                stop_value - start_value):
            raise ValueError("DQN environment count does not reconcile")
        if (row_kind == "environment-only"
                and (budget.stop_reason is None
                     or row.get("environment_budget_stop_reason")
                     != budget.stop_reason)):
            raise ValueError(
                "environment-only DQN row lacks the terminal budget reason")
        cursor = stop_value
    if budget is not None and cursor != budget.consumed:
        raise ValueError("DQN history does not match environment budget progress")


def _cumulative_training_runtime(rows: Iterable[Mapping[str, Any]]) -> float:
    values = tuple(float(row["runtime_seconds"]) for row in rows)
    if any(not math.isfinite(value) or value < 0.0 for value in values):
        raise ValueError("training row runtimes must be finite and non-negative")
    return math.fsum(values)


def _checkpoint_payload(
        trainer: E4DQNTrainer, experiment_config_sha256: str,
        next_episode_index: int,
        active_episode: Optional[ActiveTrainingEpisode],
        training_rows: list[dict[str, Any]],
        git: Mapping[str, Any], source_sha256: Mapping[str, str], *,
        decision_bearing_action_space: str = "off",
        environment_budget: EnvironmentDecisionBudget | None = None,
        ) -> dict[str, Any]:
    if int(next_episode_index) < 0:
        raise ValueError("checkpoint episode index must be non-negative")
    if (active_episode is not None
            and active_episode.episode_index != int(next_episode_index)):
        raise ValueError("active episode does not match checkpoint episode index")
    _validate_training_history(
        training_rows,
        transitions_seen=trainer.transitions_seen,
        updates=trainer.updates)
    _validate_environment_budget_history(training_rows, environment_budget)
    if active_episode is not None:
        attached_budget = getattr(
            active_episode.adapter, "environment_budget", None)
        if attached_budget is not environment_budget:
            raise ValueError("active DQN environment budget binding changed")
    if training_rows:
        final = training_rows[-1]
        if int(final["next_episode_index"]) != int(next_episode_index):
            raise ValueError("training history episode index is inconsistent")
        if bool(final["active_episode"]) != (active_episode is not None):
            raise ValueError("training history active episode flag is inconsistent")
    runtime_seconds = _cumulative_training_runtime(training_rows)
    return {
        "format": CHECKPOINT_FORMAT,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_config_sha256": experiment_config_sha256,
        "environment_decision_budget": (
            None if environment_budget is None
            else environment_budget.snapshot()),
        "next_episode_index": int(next_episode_index),
        "active_episode": _active_episode_payload(
            active_episode,
            decision_bearing_action_space=decision_bearing_action_space),
        "trainer": trainer.state_dict(),
        "training_rows": training_rows,
        "cumulative_training_runtime_seconds": runtime_seconds,
        "git": dict(git),
        "source_sha256": dict(source_sha256),
    }


def _load_checkpoint(
        path: Path, trainer: E4DQNTrainer,
        experiment_config_sha256: str,
        runtimes: tuple[ScenarioRuntime, ...], *,
        gamma_time: float,
        violation_penalty: float,
        source_sha256: Mapping[str, str],
        decision_bearing_action_space: str = "off",
        environment_budget: EnvironmentDecisionBudget | None = None,
        learner_config: LearnerRunnerConfig | None = None,
        ) -> tuple[
            int, Optional[ActiveTrainingEpisode], list[dict[str, Any]], float]:
    payload = torch.load(path, map_location=trainer.device, weights_only=False)
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError("unsupported E4 DQN run checkpoint")
    if payload.get("experiment_config_sha256") != experiment_config_sha256:
        raise ValueError("resume checkpoint experiment configuration mismatch")
    if dict(payload.get("source_sha256", {})) != dict(source_sha256):
        raise ValueError("resume checkpoint source hash mismatch")
    rows = list(payload.get("training_rows", ()))
    runtime_seconds = float(payload["cumulative_training_runtime_seconds"])
    if not math.isfinite(runtime_seconds) or runtime_seconds < 0.0:
        raise ValueError("resume checkpoint training runtime is invalid")
    if runtime_seconds != _cumulative_training_runtime(rows):
        raise ValueError("resume checkpoint cumulative training runtime mismatch")
    episode_index = int(payload["next_episode_index"])
    if episode_index < 0:
        raise ValueError("resume checkpoint episode index is negative")
    saved_environment_budget = payload.get("environment_decision_budget")
    if environment_budget is None:
        if saved_environment_budget is not None:
            raise ValueError(
                "resume DQN checkpoint unexpectedly contains an environment budget")
    else:
        if not isinstance(saved_environment_budget, Mapping):
            raise ValueError(
                "resume DQN checkpoint lacks the environment-decision budget")
        restored_environment_budget = (
            EnvironmentDecisionBudget.from_snapshot(saved_environment_budget))
        if restored_environment_budget.ceiling != environment_budget.ceiling:
            raise ValueError(
                "resume DQN environment-decision ceiling changed")
        environment_budget.restore(restored_environment_budget.snapshot())
    active = _restore_active_episode(
        payload.get("active_episode"), runtimes,
        gamma_time=gamma_time,
        violation_penalty=violation_penalty,
        decision_bearing_action_space=decision_bearing_action_space,
        environment_budget=environment_budget,
        learner_config=learner_config)
    # Reconstruct the adapter before restoring every trainer-owned RNG stream.
    trainer.load_state_dict(payload["trainer"])
    _validate_training_history(
        rows,
        transitions_seen=trainer.transitions_seen,
        updates=trainer.updates)
    _validate_environment_budget_history(rows, environment_budget)
    if active is not None and active.episode_index != episode_index:
        raise ValueError("resume active episode does not match episode index")
    if rows:
        final = rows[-1]
        if int(final["next_episode_index"]) != episode_index:
            raise ValueError("resume training history episode index is inconsistent")
        if bool(final["active_episode"]) != (active is not None):
            raise ValueError("resume training history active flag is inconsistent")
    return episode_index, active, rows, runtime_seconds


def _mean(rows: Iterable[float]) -> float:
    values = tuple(float(value) for value in rows)
    return sum(values) / len(values) if values else 0.0


def _frozen_cpu_state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().to(device="cpu").clone()
        for name, value in module.state_dict().items()
    }


def _initialize_dqn_evaluation_worker(
        online_state: Mapping[str, torch.Tensor], hidden_dim: int,
        dueling: bool, encoder: str, feature_context: E4FeatureContext,
        runtimes: tuple[ScenarioRuntime, ...], gamma_time: float,
        violation_penalty: float,
        decision_bearing_action_space: str = "off",
        learner_config: LearnerRunnerConfig | None = None) -> None:
    configure_worker_runtime()
    network = make_candidate_q_network(
        encoder, hidden_dim=int(hidden_dim), dueling=bool(dueling))
    network.load_state_dict(dict(online_state), strict=True)
    network.eval().requires_grad_(False)

    global _DQN_EVALUATION_NETWORK
    global _DQN_EVALUATION_FEATURE_CONTEXT
    global _DQN_EVALUATION_ENCODER
    global _DQN_EVALUATION_RUNTIMES
    global _DQN_EVALUATION_GAMMA_TIME
    global _DQN_EVALUATION_VIOLATION_PENALTY
    global _DQN_EVALUATION_DECISION_BEARING_ACTION_SPACE
    global _DQN_EVALUATION_LEARNER_CONFIG
    _DQN_EVALUATION_NETWORK = network
    _DQN_EVALUATION_FEATURE_CONTEXT = feature_context
    _DQN_EVALUATION_ENCODER = encoder
    _DQN_EVALUATION_RUNTIMES = tuple(runtimes)
    _DQN_EVALUATION_GAMMA_TIME = float(gamma_time)
    _DQN_EVALUATION_VIOLATION_PENALTY = float(violation_penalty)
    _DQN_EVALUATION_DECISION_BEARING_ACTION_SPACE = str(
        decision_bearing_action_space)
    _DQN_EVALUATION_LEARNER_CONFIG = learner_config


def _dqn_evaluation_worker(task: EvaluationTask) -> dict[str, Any]:
    started = time.perf_counter()
    network = _DQN_EVALUATION_NETWORK
    feature_context = _DQN_EVALUATION_FEATURE_CONTEXT
    if network is None or feature_context is None:
        raise RuntimeError("DQN evaluation worker was not initialized")
    if not 0 <= task.scenario_index < len(_DQN_EVALUATION_RUNTIMES):
        raise RuntimeError("DQN evaluation task scenario is out of range")
    if task.deployment != "greedy":
        raise RuntimeError("DQN evaluation accepts only greedy tasks")

    runtime = _DQN_EVALUATION_RUNTIMES[task.scenario_index]
    learner_audit = None
    if _DQN_EVALUATION_LEARNER_CONFIG is None:
        base_adapter, tape = runtime.build_adapter(
            task.environment_seed,
            _DQN_EVALUATION_GAMMA_TIME,
            _DQN_EVALUATION_VIOLATION_PENALTY)
    else:
        base_adapter, tape, learner_audit = build_learner_evaluation_adapter(
            _DQN_EVALUATION_LEARNER_CONFIG, _DQN_EVALUATION_RUNTIMES,
            build_validation_dag(), task,
            gamma_time=_DQN_EVALUATION_GAMMA_TIME,
            violation_penalty=_DQN_EVALUATION_VIOLATION_PENALTY)
    adapter = _wrap_adapter(
        base_adapter, _DQN_EVALUATION_DECISION_BEARING_ACTION_SPACE)
    pn_projector = (
        PNGraphProjector.from_environment(adapter.env)
        if _DQN_EVALUATION_ENCODER == "pn-gat" else None)

    def select_action(observation: RLObservation) -> int:
        state = project_observation(
            observation, feature_context,
            encoder=_DQN_EVALUATION_ENCODER,
            pn_projector=pn_projector)
        batch = batch_learned_states((state,), EVALUATION_DEVICE)
        with torch.no_grad():
            values = network(batch).detach().cpu().numpy().copy()
        return int(np.argmax(values))

    episode = run_rl_episode(adapter, select_action, record_job_qos=True)
    payload = {
        "scenario": runtime.scenario.name,
        "environment_seed": task.environment_seed,
        "tape_semantic_sha256": tape.semantic_sha256,
        "deployment": "greedy",
        "audit": episode.audit.to_dict(),
    }
    if _DQN_EVALUATION_DECISION_BEARING_ACTION_SPACE != "off":
        payload["decision_bearing_coverage"] = adapter.coverage_snapshot()
    if learner_audit is not None:
        payload["learner_tape_runtime"] = dict(learner_audit)
    return worker_payload(task, payload, started)


def _evaluate(
        trainer: E4DQNTrainer, feature_context: E4FeatureContext,
        runtimes: tuple[ScenarioRuntime, ...], *,
        evaluation_seed_start: int,
        evaluation_episodes_per_scenario: int,
        evaluation_workers: int,
        gamma_time: float,
        violation_penalty: float,
        decision_bearing_action_space: str = "off",
        learner_config: LearnerRunnerConfig | None = None,
        ) -> ParallelEvaluationResult:
    tasks = (
        learner_evaluation_tasks(learner_config)
        if learner_config is not None else deterministic_tasks(
            len(runtimes), int(evaluation_episodes_per_scenario),
            int(evaluation_seed_start)))
    return run_parallel_evaluation(
        tasks, _dqn_evaluation_worker,
        initializer=_initialize_dqn_evaluation_worker,
        initargs=(
            _frozen_cpu_state(trainer.online),
            trainer.config.hidden_dim,
            trainer.config.dueling,
            trainer.config.encoder,
            feature_context,
            runtimes,
            float(gamma_time),
            float(violation_penalty),
            str(decision_bearing_action_space),
            learner_config,
        ),
        requested_workers=int(evaluation_workers))


def _ensure_fresh_output(output: Path) -> None:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("refusing to overwrite an existing E4 DQN run")


def _validate_resume_output(
        output: Path, *,
        experiment_config_sha256: str,
        source_sha256: Mapping[str, str]) -> None:
    config_path = output / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError("resume output is missing config.json")
    if (output / "summary.json").exists() or (output / "evaluation.json").exists():
        raise FileExistsError("refusing to overwrite completed evaluation output")
    with config_path.open("r", encoding="ascii") as handle:
        saved = json.load(handle)
    if saved.get("experiment_config_sha256") != experiment_config_sha256:
        raise ValueError("resume output experiment configuration mismatch")
    if dict(saved.get("source_sha256", {})) != dict(source_sha256):
        raise ValueError("resume output source hash mismatch")


def _resume_checkpoint_path(output: Path, value: str) -> Path:
    checkpoint = Path(value).expanduser().resolve()
    expected = (output / "checkpoints" / "latest.pt").resolve()
    if checkpoint != expected:
        raise ValueError(
            "resume must use this output directory's checkpoints/latest.pt")
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    return checkpoint


def _validate_resume_training_output(
        output: Path, checkpoint_rows: list[dict[str, Any]], *,
        experiment_config_sha256: str) -> None:
    path = output / "training.json"
    if not path.exists():
        return
    with path.open("r", encoding="ascii") as handle:
        saved = json.load(handle)
    if saved.get("format") != RUN_FORMAT:
        raise ValueError("resume training output format mismatch")
    if saved.get("experiment_config_sha256") != experiment_config_sha256:
        raise ValueError("resume training output configuration mismatch")
    rows = list(saved.get("rows", ()))
    if len(rows) > len(checkpoint_rows):
        raise ValueError("resume checkpoint would roll back training output")
    checkpoint_prefix = checkpoint_rows[:len(rows)]
    if _semantic_sha(rows) != _semantic_sha(checkpoint_prefix):
        raise ValueError("resume training output diverges from checkpoint history")


def _session_training_target(args: argparse.Namespace) -> int:
    maximum = int(args.max_decisions)
    stop_after = int(args.stop_after_decisions)
    if maximum <= 0:
        raise ValueError("max_decisions must be positive")
    if stop_after < 0 or stop_after > maximum:
        raise ValueError(
            "stop_after_decisions must be zero or within max_decisions")
    return stop_after if stop_after > 0 else maximum


def _validate_matched_budget_contract(args: argparse.Namespace) -> None:
    mode = str(args.decision_bearing_action_space)
    if mode not in DECISION_BEARING_MODES:
        raise ValueError("unknown decision-bearing action space")
    environment_ceiling = int(args.environment_decision_ceiling)
    if environment_ceiling < 0:
        raise ValueError("environment_decision_ceiling must be non-negative")
    if environment_ceiling > 0:
        if mode == "off":
            raise ValueError(
                "environment_decision_ceiling requires decision-bearing action space")
        if environment_ceiling > int(args.max_decisions):
            raise ValueError(
                "max_decisions must cover the environment-decision ceiling")


def run(args: argparse.Namespace) -> dict[str, Any]:
    _validate_matched_budget_contract(args)
    output = Path(args.output_dir).expanduser().resolve()
    max_decisions = int(args.max_decisions)
    training_target = _session_training_target(args)
    if not args.resume:
        _ensure_fresh_output(output)
    scenario_names = _parse_scenarios(args.scenarios)
    runtimes = _build_runtimes(
        scenario_names, int(args.warmup_slots),
        int(args.measurement_slots), int(args.drain_slots))
    learner_config = learner_runner_config_from_args(args)
    dqn_config = E4DQNConfig(
        algorithm=args.algorithm,
        encoder=args.encoder,
        hidden_dim=int(args.hidden_dim),
        replay_capacity=int(args.replay_capacity),
        replay_memory_limit_bytes=int(
            float(args.replay_memory_limit_gib) * 1024 ** 3),
        batch_size=int(args.batch_size),
        learning_starts=int(args.learning_starts),
        learning_rate=float(args.learning_rate),
        huber_beta=float(args.huber_beta),
        max_grad_norm=float(args.max_grad_norm),
        target_update_interval=int(args.target_update_interval),
        epsilon_start=float(args.epsilon_start),
        epsilon_end=float(args.epsilon_end),
        epsilon_decay_transitions=int(args.epsilon_decay_transitions),
        seed=int(args.training_seed),
    )
    learner_probes = (
        () if learner_config is None else learner_training_probe_adapters(
            learner_config, runtimes, build_validation_dag(),
            environment_seed_start=int(args.environment_seed_start),
            gamma_time=float(args.gamma_time),
            violation_penalty=float(args.violation_penalty)))
    feature_context = (
        E4FeatureContext.from_environment(learner_probes[0].env)
        if learner_probes else
        E4FeatureContext.from_dags((build_validation_dag(),)))
    topology_sha256 = (
        tuple(sorted({
            PNGraphProjector.from_environment(adapter.env).topology.topology_sha256
            for adapter in learner_probes
        })) if learner_probes and args.encoder != "mlp" else
        _pn_topology_sha256(
            runtimes, encoder=args.encoder,
            gamma_time=float(args.gamma_time),
            violation_penalty=float(args.violation_penalty)))
    del learner_probes
    trainer = E4DQNTrainer(
        dqn_config, feature_context, device=args.device,
        topology_sha256=topology_sha256)
    config = _experiment_config(
        args, scenario_names, dqn_config, runtimes, learner_config)
    config["pn_topology_sha256"] = list(topology_sha256)
    config_sha = _semantic_sha(config)
    git = _git_metadata()
    source_sha256 = _source_hashes()
    environment_budget = (
        EnvironmentDecisionBudget(int(args.environment_decision_ceiling))
        if int(args.environment_decision_ceiling) > 0 else None)

    if args.resume:
        checkpoint_path = _resume_checkpoint_path(output, args.resume)
        _validate_resume_output(
            output,
            experiment_config_sha256=config_sha,
            source_sha256=source_sha256)
        episode_index, active, training_rows, _ = _load_checkpoint(
            checkpoint_path, trainer, config_sha, runtimes,
            gamma_time=float(args.gamma_time),
            violation_penalty=float(args.violation_penalty),
            source_sha256=source_sha256,
            decision_bearing_action_space=(
                args.decision_bearing_action_space),
            environment_budget=environment_budget,
            learner_config=learner_config)
        _validate_resume_training_output(
            output, training_rows,
            experiment_config_sha256=config_sha)
        _atomic_json(output / "training.json", {
            "format": RUN_FORMAT,
            "experiment_config_sha256": config_sha,
            "rows": training_rows,
        })
    else:
        output.mkdir(parents=True, exist_ok=True)
        episode_index = 0
        active = None
        training_rows: list[dict[str, Any]] = []
        _atomic_json(output / "config.json", {
            **config,
            "experiment_config_sha256": config_sha,
            "git": git,
            "source_sha256": source_sha256,
        })

    if trainer.transitions_seen > training_target:
        raise ValueError(
            "stop_after_decisions cannot precede the resumed checkpoint")
    latest_path = output / "checkpoints" / "latest.pt"
    session_row_start = len(training_rows)
    while trainer.transitions_seen < training_target:
        if (environment_budget is not None
                and (environment_budget.remaining == 0
                     or environment_budget.stop_reason is not None)):
            break
        budget = min(
            int(args.checkpoint_decisions),
            training_target - trainer.transitions_seen)
        decision_start = trainer.transitions_seen
        update_start = trainer.updates
        environment_decision_start = (
            None if environment_budget is None
            else environment_budget.consumed)
        chunk_started = time.perf_counter()
        collected = _collect_training_chunk(
            trainer,
            decision_budget=budget,
            active_episode=active,
            next_episode_index=episode_index,
            runtimes=runtimes,
            environment_seed_start=int(args.environment_seed_start),
            gamma_time=float(args.gamma_time),
            violation_penalty=float(args.violation_penalty),
            episodes_limit=int(args.episodes_limit),
            decision_bearing_action_space=(
                args.decision_bearing_action_space),
            environment_budget=environment_budget,
            learner_config=learner_config)
        active = collected.active_episode
        episode_index = collected.next_episode_index
        environment_decision_stop = (
            None if environment_budget is None
            else environment_budget.consumed)
        if environment_budget is not None:
            audited_environment_decisions = sum(
                _chunk_environment_decisions(chunk)
                for chunk in collected.chunk_audits)
            if audited_environment_decisions != (
                    environment_decision_stop - environment_decision_start):
                raise RuntimeError(
                    "DQN environment budget cursor disagrees with rollout audit")
        if collected.decisions == 0:
            if not collected.environment_budget_stopped:
                raise RuntimeError("DQN collection made no policy progress")
            training_rows.append(_training_row(
                collected,
                chunk_index=len(training_rows),
                decision_start=decision_start,
                update_start=update_start,
                trainer=trainer,
                runtime_seconds=time.perf_counter() - chunk_started,
                environment_decision_start=environment_decision_start,
                environment_decision_stop=environment_decision_stop,
                row_kind="environment-only"))
            training_rows[-1]["environment_budget_stop_reason"] = (
                environment_budget.stop_reason)
            break
        training_rows.append(_training_row(
            collected,
            chunk_index=len(training_rows),
            decision_start=decision_start,
            update_start=update_start,
            trainer=trainer,
            runtime_seconds=time.perf_counter() - chunk_started,
            environment_decision_start=environment_decision_start,
            environment_decision_stop=environment_decision_stop))
        checkpoint = _checkpoint_payload(
            trainer, config_sha, episode_index, active, training_rows,
            git, source_sha256,
            decision_bearing_action_space=(
                args.decision_bearing_action_space),
            environment_budget=environment_budget)
        # PATCH: Strip chunks from old rows to prevent OOM during checkpoint write
        # Save current row's chunks separately before stripping
        if training_rows:
            import json as _json
            current_row_index = len(training_rows) - 1
            current_chunks = training_rows[-1].get("chunks", [])
            if current_chunks:
                chunk_path = output / f"chunks_row_{current_row_index}.json"
                with open(chunk_path, "w") as _cf:
                    _json.dump(current_chunks, _cf)
            # Strip chunks from ALL rows (including current) to reduce memory
            for _row in training_rows:
                _row["chunks"] = []
        # END PATCH
        # PATCH2: Strip replay buffer from checkpoint before torch.save to prevent OOM.
        # The replay buffer (up to 8192 * ~840KB = ~6.7GB) causes a 3x spike during
        # pickle serialization. We zero it out so torch.save only serializes weights
        # + optimizer (~400MB). The model resumes with a cold buffer (acceptable for screen).
        _trainer_state = checkpoint.get("trainer", {})
        if isinstance(_trainer_state, dict) and "replay" in _trainer_state:
            _full_replay = _trainer_state["replay"]
            _cold_replay = {
                k: v for k, v in _full_replay.items()
                if k not in ("online","online_priorities","warmup",
                             "warmup_priorities","demos","demo_priorities")
            }
            _cold_replay["online"] = ()
            _cold_replay["online_priorities"] = ()
            _cold_replay["online_next"] = 0
            _cold_replay["warmup"] = ()
            _cold_replay["warmup_priorities"] = ()
            _cold_replay["demos"] = ()
            _cold_replay["demo_priorities"] = ()
            _cold_replay["max_priority"] = 1.0
            _trainer_state["replay"] = _cold_replay
            _trainer_state["replay_tail_state"] = None
            _trainer_state["replay_tail_digest"] = None
            # NOTE: replay_memory_estimate_bytes must stay at its computed
            # value - load_state_dict validates it against
            # replay_memory_upper_bound() whenever transitions_seen > 0.
            del _full_replay, _cold_replay
        # END PATCH2
        _atomic_torch_save(latest_path, checkpoint)
        _atomic_json(output / "training.json", {
            "format": RUN_FORMAT,
            "experiment_config_sha256": config_sha,
            "rows": training_rows,
        })

    environment_budget_complete = (
        environment_budget is not None
        and (environment_budget.remaining == 0
             or environment_budget.stop_reason is not None))
    if (trainer.transitions_seen != training_target
            and not environment_budget_complete):
        raise RuntimeError("DQN training missed the exact session target")
    if environment_budget is not None or not latest_path.is_file():
        # PATCH3: final-save path needs the same chunk+replay strip as the
        # in-loop checkpoint, otherwise a full replay buffer (~6.7GB, 3x
        # pickle spike) OOM-kills the process right after training completes.
        _final_checkpoint = _checkpoint_payload(
            trainer, config_sha, episode_index, active, training_rows,
            git, source_sha256,
            decision_bearing_action_space=(
                args.decision_bearing_action_space),
            environment_budget=environment_budget)
        import json as _json3
        for _i3, _row3 in enumerate(training_rows):
            if _row3.get("chunks"):
                _cp3 = output / f"chunks_row_{_i3}.json"
                if not _cp3.exists():
                    with open(_cp3, "w") as _cf3:
                        _json3.dump(_row3["chunks"], _cf3)
                _row3["chunks"] = []
        _ts3 = _final_checkpoint.get("trainer", {})
        if isinstance(_ts3, dict) and "replay" in _ts3:
            _fr3 = _ts3["replay"]
            _cr3 = {k: v for k, v in _fr3.items()
                    if k not in ("online", "online_priorities", "warmup",
                                 "warmup_priorities", "demos", "demo_priorities")}
            _cr3.update({"online": (), "online_priorities": (), "online_next": 0,
                         "warmup": (), "warmup_priorities": (),
                         "demos": (), "demo_priorities": (), "max_priority": 1.0})
            _ts3["replay"] = _cr3
            _ts3["replay_tail_state"] = None
            _ts3["replay_tail_digest"] = None
            del _fr3, _cr3
        # END PATCH3
        _atomic_torch_save(latest_path, _final_checkpoint)
    if environment_budget is not None:
        _atomic_json(output / "training.json", {
            "format": RUN_FORMAT,
            "experiment_config_sha256": config_sha,
            "rows": training_rows,
        })
    cumulative_training_runtime_seconds = _cumulative_training_runtime(
        training_rows)
    training_session_runtime_seconds = _cumulative_training_runtime(
        training_rows[session_row_start:])
    training_state = {
        "format": TRAINING_STATE_FORMAT,
        "status": (
            "environment-budget-complete" if environment_budget_complete
            else "paused" if training_target < max_decisions
            else "training-complete"),
        "experiment_config_sha256": config_sha,
        "training_budget_ceiling_decisions": max_decisions,
        "training_target_decisions": training_target,
        "training_decisions": trainer.transitions_seen,
        "training_decision_unit": "policy-invocations",
        "training_environment_decisions": (
            None if environment_budget is None
            else environment_budget.consumed),
        "environment_decision_budget": (
            None if environment_budget is None else environment_budget.snapshot()),
        "decision_bearing_action_space": (
            args.decision_bearing_action_space),
        "training_updates": trainer.updates,
        "training_episodes_completed": episode_index,
        "training_active_episode": active is not None,
        "training_workers": 1,
        "evaluation_workers": int(args.evaluation_workers),
        "cumulative_training_runtime_seconds": (
            cumulative_training_runtime_seconds),
        "training_session_runtime_seconds": training_session_runtime_seconds,
        "checkpoint": str(latest_path),
        "checkpoint_sha256": _sha256_file(latest_path),
        "git": git,
        "source_sha256": source_sha256,
    }
    _atomic_json(output / "training-state.json", training_state)
    if training_target < max_decisions and not environment_budget_complete:
        print(json.dumps(training_state, sort_keys=True))
        return training_state

    evaluation = _evaluate(
        trainer, feature_context, runtimes,
        evaluation_seed_start=int(args.evaluation_seed_start),
        evaluation_episodes_per_scenario=int(
            args.evaluation_episodes_per_scenario),
        evaluation_workers=int(args.evaluation_workers),
        gamma_time=float(args.gamma_time),
        violation_penalty=float(args.violation_penalty),
        decision_bearing_action_space=(
            args.decision_bearing_action_space),
        learner_config=learner_config)
    evaluation_rows = list(evaluation.rows)
    _atomic_json(output / "evaluation.json", {
        "format": RUN_FORMAT,
        "algorithm": args.algorithm,
        "algorithm_id": f"{args.encoder}-{args.algorithm}",
        "encoder": args.encoder,
        "pn_topology_sha256": list(topology_sha256),
        "experiment_config_sha256": config_sha,
        "primary_deployment": "greedy",
        "training_policy_contract": TRAINING_POLICY_CONTRACT,
        "evaluation_policy_contract": EVALUATION_POLICY_CONTRACT,
        "decision_bearing_action_space": (
            args.decision_bearing_action_space),
        "evaluation_execution": evaluation.execution,
        "rows": evaluation_rows,
    })
    nets = [row["audit"]["event_net"] for row in evaluation_rows]
    completed = [row["audit"]["accounting"]["completed"]
                 for row in evaluation_rows]
    violated = [row["audit"]["accounting"]["violated"]
                for row in evaluation_rows]
    summary = {
        "format": RUN_FORMAT,
        "status": "complete",
        "algorithm": args.algorithm,
        "algorithm_id": f"{args.encoder}-{args.algorithm}",
        "encoder": args.encoder,
        "pn_topology_sha256": list(topology_sha256),
        "primary_deployment": "greedy",
        "training_policy_contract": TRAINING_POLICY_CONTRACT,
        "evaluation_policy_contract": EVALUATION_POLICY_CONTRACT,
        "evaluation_execution": evaluation.execution,
        "experiment_config_sha256": config_sha,
        "training_budget_ceiling_decisions": max_decisions,
        "training_target_decisions": training_target,
        "training_decisions": trainer.transitions_seen,
        "training_decision_unit": "policy-invocations",
        "training_environment_decisions": (
            None if environment_budget is None
            else environment_budget.consumed),
        "environment_decision_budget": (
            None if environment_budget is None else environment_budget.snapshot()),
        "decision_bearing_action_space": (
            args.decision_bearing_action_space),
        "training_updates": trainer.updates,
        "replay_memory_estimate_bytes": trainer.replay_memory_estimate_bytes,
        "replay_memory_reuse_estimate_bytes": (
            trainer.replay_memory_reuse_estimate_bytes),
        "replay_maximum_state_nbytes": trainer.maximum_state_nbytes,
        "training_episodes_completed": episode_index,
        "training_active_episode": active is not None,
        "training_workers": 1,
        "training_runtime_seconds": cumulative_training_runtime_seconds,
        "cumulative_training_runtime_seconds": (
            cumulative_training_runtime_seconds),
        "training_session_runtime_seconds": training_session_runtime_seconds,
        "evaluation_runtime_seconds": float(
            evaluation.execution["runtime_seconds"]),
        "evaluation_episodes": len(evaluation_rows),
        "evaluation_net_mean": _mean(nets),
        "evaluation_completed_mean": _mean(completed),
        "evaluation_violated_mean": _mean(violated),
        "checkpoint": str(latest_path),
        "checkpoint_sha256": _sha256_file(latest_path),
        "git": git,
        "source_sha256": source_sha256,
    }
    _atomic_json(output / "summary.json", summary)
    _atomic_json(output / "training-state.json", {
        **training_state,
        "status": "complete",
        "summary": "summary.json",
        "evaluation": "evaluation.json",
    })
    print(json.dumps(summary, sort_keys=True))
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train an exact-action E4 DQN-family baseline")
    parser.add_argument("--algorithm", choices=E4_DQN_ALGORITHMS, required=True)
    parser.add_argument(
        "--encoder", choices=E4_LEARNED_ENCODERS,
        default=E4_DEFAULT_FORMAL_ENCODER)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--scenarios", default=",".join(SCENARIO_NAMES),
        help="comma-separated fresh-training scenarios")
    parser.add_argument("--max-decisions", type=int, default=10_000)
    parser.add_argument(
        "--environment-decision-ceiling", type=int, default=0,
        help=(
            "optional hard ceiling over exact environment actions; a positive "
            "value requires Job/Leaf decision-bearing collection"))
    parser.add_argument(
        "--stop-after-decisions", type=int, default=0,
        help=(
            "session-scoped stop target; zero trains to max-decisions and the "
            "value is excluded from immutable experiment identity"))
    parser.add_argument("--checkpoint-decisions", type=int, default=256)
    parser.add_argument("--episodes-limit", type=int, default=1_000)
    parser.add_argument("--environment-seed-start", type=int, default=610_000)
    parser.add_argument("--evaluation-seed-start", type=int, default=710_000)
    parser.add_argument("--evaluation-episodes-per-scenario", type=int, default=8)
    parser.add_argument(
        "--evaluation-workers", type=int,
        default=DEFAULT_EVALUATION_WORKERS)
    parser.add_argument("--training-seed", type=int, default=11_001)
    parser.add_argument("--warmup-slots", type=int, default=50)
    parser.add_argument("--measurement-slots", type=int, default=200)
    parser.add_argument("--drain-slots", type=int, default=64)
    parser.add_argument("--gamma-time", type=float, default=0.999)
    parser.add_argument("--violation-penalty", type=float, default=1.0)
    parser.add_argument(
        "--learner-tape-stage", default="",
        choices=("", "g5_development_validation", "g7_formal_validation"))
    parser.add_argument("--learner-training-pairing-seed", type=int, default=0)
    parser.add_argument("--v2018-dag-library", default="")
    parser.add_argument("--v2018-source-manifest", default="")
    parser.add_argument("--v2020-full-pool-data-dir", default="")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--replay-capacity", type=int, default=100_000)
    parser.add_argument("--replay-memory-limit-gib", type=float, default=24.0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-starts", type=int, default=1_000)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--huber-beta", type=float, default=1.0)
    parser.add_argument("--max-grad-norm", type=float, default=10.0)
    parser.add_argument("--target-update-interval", type=int, default=1_000)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--epsilon-decay-transitions", type=int, default=100_000)
    parser.add_argument(
        "--decision-bearing-action-space",
        choices=DECISION_BEARING_MODES,
        default="off",
        help=(
            "off preserves the legacy native boundary; job exposes one "
            "PEAR-lower representative per Job; leaf preserves native leaves "
            "at the same support>=2 Job boundary"))
    parser.add_argument("--resume", default="")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for name in (
            "max_decisions", "checkpoint_decisions", "episodes_limit",
            "evaluation_episodes_per_scenario", "evaluation_workers"):
        if int(getattr(args, name)) <= 0:
            raise ValueError(f"{name} must be positive")
    if not math.isfinite(float(args.replay_memory_limit_gib)) or float(
            args.replay_memory_limit_gib) <= 0.0:
        raise ValueError("replay_memory_limit_gib must be finite and positive")
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
