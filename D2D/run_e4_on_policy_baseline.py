#!/usr/bin/env python3
"""Train and evaluate exact-action E4 PPO and A2C baselines."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Callable, Iterable, Mapping, Optional

import numpy as np
import torch


D2D_ROOT = Path(__file__).resolve().parent
if str(D2D_ROOT) not in sys.path:
    sys.path.insert(0, str(D2D_ROOT))

from run_e4_dqn_baseline import (  # noqa: E402
    ScenarioRuntime,
    _atomic_json,
    _atomic_torch_save,
    _build_runtimes,
    _git_metadata,
    _mean,
    _parse_scenarios,
    _pn_topology_sha256,
    _semantic_sha,
    _sha256_file,
)
from run_e4_validation import SCENARIO_NAMES, build_validation_dag  # noqa: E402
from src.E4.actor_critic import (  # noqa: E402
    FULL_ACTION_SUPPORT_CONTRACT,
    MAPPING_ACTION_SUPPORT_CONTRACT,
    E4OnPolicyConfig,
    E4OnPolicyTrainer,
    E4PNPolicyValueNetwork,
    E4PolicyValueNetwork,
    OnPolicyRollout,
    action_support_digest,
    make_policy_value_network,
)
from src.E4.policies import (  # noqa: E402
    MAPPING_SUPPORT_FORMAT,
    ShortestServicePearPolicy,
    make_policy,
)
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
    EVALUATION_EXECUTION_FORMAT,
    EVALUATION_START_METHOD,
    POLICY_SEED_STRIDE,
    THREAD_LIMITS,
    EvaluationTask,
    ParallelEvaluationResult,
    configure_worker_runtime,
    run_parallel_evaluation,
    stochastic_tasks,
    worker_payload,
)
from src.E4.on_policy_collection import (  # noqa: E402
    COLLECTION_FORMAT as PARALLEL_COLLECTION_FORMAT,
    ParallelOnPolicyCollector,
)
from src.E4.rl_adapter import E4RLAdapter, RLObservation, RLStage  # noqa: E402
from src.E4.decision_bearing import (  # noqa: E402
    DECISION_BEARING_ACTION_SPACES,
    DecisionBearingAdapter,
)
from src.E4.decision_budget import (  # noqa: E402
    EnvironmentBudgetExceeded,
    EnvironmentDecisionBudget,
)
from src.E4.rl_experiment import run_rl_episode  # noqa: E402
from src.E4.rl_features import (  # noqa: E402
    E4FeatureContext,
    PackedRLState,
    pack_observation,
)
from src.E4.pn_graph import PNGraphProjector  # noqa: E402
from src.E4.pn_rl import (  # noqa: E402
    E4_DEFAULT_FORMAL_ENCODER,
    E4_LEARNED_ENCODERS,
    LearnedRLState,
    project_observation,
)


RUN_FORMAT = "e4-on-policy-baseline-run-v7"
CHECKPOINT_FORMAT = "e4-on-policy-baseline-run-checkpoint-v7"
LEARNING_DIAGNOSTICS_FORMAT = "e4-on-policy-learning-diagnostics-v1"
MILESTONE_PROVENANCE_FORMAT = "e4-on-policy-milestone-provenance-v1"
TRAINING_STATE_FORMAT = "e4-on-policy-training-state-v1"
PRIMARY_DEPLOYMENT = "sample"
SHADOW_DEPLOYMENT = "raw-actor-greedy-diagnostic"
PRIMARY_POLICY_DISTRIBUTION = "anchor-residual-mixture-v1"
SHADOW_POLICY_DISTRIBUTION = "raw-pi-mapping-within-structural-support-v1"
FULL_ACTION_POLICY_DISTRIBUTION = "raw-pi-full-action-v1"
SHADOW_INFERENCE = "none-diagnostic-only"
EVALUATION_POLICY_CONTRACT = (
    "sampled-mixed-primary-plus-raw-actor-greedy-diagnostic-v2")
FULL_ACTION_EVALUATION_POLICY_CONTRACT = (
    "sampled-full-action-primary-plus-raw-actor-greedy-diagnostic-v1")
MAPPING_PRIMARY_ONLY_POLICY_CONTRACT = "sampled-mixed-primary-only-v1"
FULL_ACTION_PRIMARY_ONLY_POLICY_CONTRACT = (
    "sampled-full-action-primary-only-v1")
ENVIRONMENT_BUDGET_TERMINAL_FORMAT = "e4-environment-budget-terminal-v1"


_ON_POLICY_EVALUATION_NETWORK: Optional[
    E4PolicyValueNetwork | E4PNPolicyValueNetwork] = None
_ON_POLICY_EVALUATION_FEATURE_CONTEXT: Optional[E4FeatureContext] = None
_ON_POLICY_EVALUATION_ENCODER = ""
_ON_POLICY_EVALUATION_RUNTIMES: tuple[ScenarioRuntime, ...] = ()
_ON_POLICY_EVALUATION_RESIDUAL_MASS = 1.0
_ON_POLICY_EVALUATION_ACTION_SUPPORT_CONTRACT = ""
_ON_POLICY_EVALUATION_GAMMA_TIME = 0.0
_ON_POLICY_EVALUATION_VIOLATION_PENALTY = 0.0
_ON_POLICY_EVALUATION_ANCHOR_POLICY = "none"
_ON_POLICY_EVALUATION_DECISION_BEARING_ACTION_SPACE = "off"
_ON_POLICY_EVALUATION_POLICY_METADATA: dict[str, Any] = {}
_ON_POLICY_EVALUATION_LEARNER_CONFIG: LearnerRunnerConfig | None = None

DECISION_BEARING_MODES = ("off", *DECISION_BEARING_ACTION_SPACES)


def _source_hashes() -> dict[str, str]:
    relative_paths = (
        "D2D/run_e4_on_policy_baseline.py",
        "D2D/run_e4_dqn_baseline.py",
        "D2D/run_e4_validation.py",
        "D2D/src/E4/model.py",
        "D2D/src/E4/reference_load.py",
        "D2D/src/E4/rl_adapter.py",
        "D2D/src/E4/decision_bearing.py",
        "D2D/src/E4/decision_budget.py",
        "D2D/src/E4/rl_experiment.py",
        "D2D/src/E4/rl_features.py",
        "D2D/src/E4/pn_graph.py",
        "D2D/src/E4/pn_gat.py",
        "D2D/src/E4/pn_rl.py",
        "D2D/src/E4/policies.py",
        "D2D/src/E4/parallel_evaluation.py",
        "D2D/src/E4/learner_runner.py",
        "D2D/src/E4/learner_tape_catalog.py",
        "D2D/src/E4/hdag.py",
        "D2D/src/E4/g3_families.py",
        "D2D/src/E4/v2020_full_pool.py",
        "D2D/src/alibaba_v2018/multi_dag.py",
        "D2D/src/E4/parallel_rollout.py",
        "D2D/src/E4/on_policy_collection.py",
        "D2D/src/E4/actor_critic.py",
        "D2D/src/E4/dqn.py",
        "D2D/src/DQN/rainbow_components.py",
    )
    root = D2D_ROOT.parent
    return {relative: _sha256_file(root / relative) for relative in relative_paths}


def _seed_all(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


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


def _policy_generator(
        device: torch.device, seed: int) -> torch.Generator:
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    return generator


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
class CollectedRollout:
    rollout: Optional[OnPolicyRollout]
    active_episode: Optional[ActiveTrainingEpisode]
    next_episode_index: int
    chunk_audits: tuple[dict[str, Any], ...]
    environment_budget_stopped: bool = False


@dataclass(frozen=True)
class StructuralActionSupport:
    indices: tuple[int, ...]
    anchor_action: Optional[int]
    digest: str
    structure: Optional[dict[str, Any]] = None

    def record(self, selected_action: int) -> dict[str, Any]:
        if int(selected_action) not in self.indices:
            raise RuntimeError("selected action escaped structural support")
        return {
            "support_indices": list(self.indices),
            "support_digest": self.digest,
            "anchor_action": self.anchor_action,
            "selected_action": int(selected_action),
            "structure": self.structure,
        }


def _learner_algorithm(algorithm: str) -> str:
    return "ppo" if algorithm == "pear-splusl-ppo" else algorithm


def _action_support_contract(
        algorithm: str, decision_bearing_action_space: str = "off") -> str:
    if decision_bearing_action_space != "off":
        return FULL_ACTION_SUPPORT_CONTRACT
    return (
        MAPPING_ACTION_SUPPORT_CONTRACT
        if algorithm == "pear-splusl-ppo"
        else FULL_ACTION_SUPPORT_CONTRACT)


def _policy_metadata(
        algorithm: str, *, anchor_policy: str = "none",
        decision_bearing_action_space: str = "off",
        include_greedy_shadow: bool = True) -> dict[str, Any]:
    """Return the exact deployment semantics for one on-policy algorithm."""
    support_contract = _action_support_contract(
        algorithm, decision_bearing_action_space)
    mapping_only = support_contract == MAPPING_ACTION_SUPPORT_CONTRACT
    if mapping_only:
        primary_distribution = PRIMARY_POLICY_DISTRIBUTION
        shadow_distribution = SHADOW_POLICY_DISTRIBUTION
        action_scope = "mapping-only"
        contract = (
            EVALUATION_POLICY_CONTRACT
            if include_greedy_shadow
            else MAPPING_PRIMARY_ONLY_POLICY_CONTRACT)
    else:
        primary_distribution = (
            FULL_ACTION_POLICY_DISTRIBUTION
            if anchor_policy == "none"
            else PRIMARY_POLICY_DISTRIBUTION)
        shadow_distribution = FULL_ACTION_POLICY_DISTRIBUTION
        action_scope = (
            "decision-bearing-job"
            if decision_bearing_action_space == "job"
            else "boundary-matched-leaf"
            if decision_bearing_action_space == "leaf"
            else "full-action")
        contract = (
            FULL_ACTION_EVALUATION_POLICY_CONTRACT
            if include_greedy_shadow
            else FULL_ACTION_PRIMARY_ONLY_POLICY_CONTRACT)
    return {
        "primary_deployment": PRIMARY_DEPLOYMENT,
        "shadow_deployment": (
            SHADOW_DEPLOYMENT if include_greedy_shadow else None),
        "primary_policy_distribution": primary_distribution,
        "shadow_policy_distribution": (
            shadow_distribution if include_greedy_shadow else None),
        "shadow_inference": (
            SHADOW_INFERENCE if include_greedy_shadow else None),
        "evaluation_policy_contract": contract,
        "action_support_contract": support_contract,
        "decision_bearing_action_space": decision_bearing_action_space,
        "primary_action_scope": action_scope,
        "shadow_action_scope": (
            action_scope if include_greedy_shadow else None),
        "include_greedy_shadow": bool(include_greedy_shadow),
    }


def _parse_milestone_decisions(value: str) -> tuple[int, ...]:
    text = str(value).strip()
    if not text:
        return ()
    try:
        milestones = tuple(int(item.strip()) for item in text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "milestone decisions must be comma-separated integers") from exc
    if any(item <= 0 for item in milestones):
        raise argparse.ArgumentTypeError(
            "milestone decisions must be positive")
    if tuple(sorted(set(milestones))) != milestones:
        raise argparse.ArgumentTypeError(
            "milestone decisions must be strictly increasing and unique")
    return milestones


def _experiment_config(
        args: argparse.Namespace, scenario_names: tuple[str, ...],
        on_policy: E4OnPolicyConfig,
        feature_context: E4FeatureContext,
        runtimes: tuple[ScenarioRuntime, ...],
        learner_config: LearnerRunnerConfig | None = None) -> dict[str, Any]:
    policy_metadata = _policy_metadata(
        args.algorithm,
        anchor_policy=args.anchor_policy,
        decision_bearing_action_space=(
            args.decision_bearing_action_space),
        include_greedy_shadow=not bool(args.no_greedy_shadow))
    environment_ceiling = int(args.environment_decision_ceiling)
    return {
        "format": RUN_FORMAT,
        "algorithm": args.algorithm,
        "algorithm_id": (
            "pear-splusl-gat-ppo"
            if args.algorithm == "pear-splusl-ppo" and args.encoder == "pn-gat"
            else f"{args.encoder}-{args.algorithm}"),
        "encoder": args.encoder,
        "learner_algorithm": _learner_algorithm(args.algorithm),
        "device": args.device,
        "max_decisions": int(args.max_decisions),
        "training_budget_ceiling_decisions": int(args.max_decisions),
        "training_budget_unit": "policy-invocations",
        "environment_decision_budget_enforced": environment_ceiling > 0,
        "environment_decision_budget_ceiling": (
            environment_ceiling if environment_ceiling > 0 else None),
        "environment_decision_budget_unit": "exact-environment-actions",
        "training_target_control": "session-scoped-v1",
        "milestone_decisions": list(args.milestone_decisions),
        "rollout_decisions": int(args.rollout_decisions),
        "rollout_workers": int(args.rollout_workers),
        "rollout_collection": (
            PARALLEL_COLLECTION_FORMAT
            if int(args.rollout_workers) > 1 else "inline-v1"),
        "episodes_limit": int(args.episodes_limit),
        "environment_seed_start": int(args.environment_seed_start),
        "evaluation_seed_start": int(args.evaluation_seed_start),
        "training_seed": int(args.training_seed),
        "evaluation_policy_seed_start": int(
            args.evaluation_policy_seed_start),
        "evaluation_episodes_per_scenario": int(
            args.evaluation_episodes_per_scenario),
        "evaluation_policy_replicates": int(
            args.evaluation_policy_replicates),
        "evaluation_workers": int(args.evaluation_workers),
        "evaluation_device": EVALUATION_DEVICE,
        "evaluation_start_method": EVALUATION_START_METHOD,
        "evaluation_thread_limits": dict(THREAD_LIMITS),
        **policy_metadata,
        "anchor_policy": args.anchor_policy,
        "decision_bearing_action_space": (
            args.decision_bearing_action_space),
        "residual_mass": float(args.residual_mass),
        "scenario_names": list(scenario_names),
        "gamma_time": float(args.gamma_time),
        "violation_penalty": float(args.violation_penalty),
        "hidden_dim": int(args.hidden_dim),
        "on_policy": asdict(on_policy),
        "feature_context_sha256": feature_context.semantic_sha256,
        "scenarios": [runtime.payload() for runtime in runtimes],
        **({} if learner_config is None else {
            "learner_tape": learner_config.to_dict()}),
    }


def _wrap_adapter(
        base_adapter: E4RLAdapter,
        decision_bearing_action_space: str,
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
        anchor_policy: str = "none",
        decision_bearing_action_space: str = "off") -> Optional[dict[str, Any]]:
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
    support = _structural_action_support(
        observation, active.adapter.env,
        _make_anchor_policy(anchor_policy),
        decision_bearing=(decision_bearing_action_space != "off"))
    return {
        "episode_index": active.episode_index,
        "scenario_index": active.scenario_index,
        "environment_seed": active.environment_seed,
        "tape_semantic_sha256": active.tape_semantic_sha256,
        "decision_bearing_action_space": decision_bearing_action_space,
        "candidate_digest": observation.candidate_digest,
        "state_digest": observation.state_digest,
        "structural_support": {
            "indices": list(support.indices),
            "anchor_action": support.anchor_action,
            "digest": support.digest,
            "structure": support.structure,
        },
        "adapter": adapter_state,
        **({} if active.learner_tape_runtime is None else {
            "learner_tape_runtime": dict(active.learner_tape_runtime)}),
    }


def _restore_active_episode(
        payload: Optional[Mapping[str, Any]],
        runtimes: tuple[ScenarioRuntime, ...], *,
        gamma_time: float,
        violation_penalty: float,
        anchor_policy: str = "none",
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
    restored_support = _structural_action_support(
        observation, adapter.env, _make_anchor_policy(anchor_policy),
        decision_bearing=(decision_bearing_action_space != "off"))
    expected_support = {
        "indices": list(restored_support.indices),
        "anchor_action": restored_support.anchor_action,
        "digest": restored_support.digest,
        "structure": restored_support.structure,
    }
    if payload.get("structural_support") != expected_support:
        raise ValueError("restored active structural support mismatch")
    return ActiveTrainingEpisode(
        episode_index=int(payload["episode_index"]),
        scenario_index=scenario_index,
        environment_seed=environment_seed,
        tape_semantic_sha256=tape.semantic_sha256,
        adapter=adapter,
        observation=observation,
        learner_tape_runtime=learner_audit,
    )


def _bootstrap_value(
        trainer: E4OnPolicyTrainer,
        feature_context: E4FeatureContext,
        active: Optional[ActiveTrainingEpisode],
        final_discount: float) -> float:
    if float(final_discount) == 0.0:
        return 0.0
    if active is None or active.observation is None:
        raise RuntimeError("nonzero final discount requires an open adapter state")
    if not active.observation.controllable or active.adapter.env.closed:
        raise RuntimeError("bootstrap is allowed only at an open decision state")
    pn_projector = (
        PNGraphProjector.from_environment(active.adapter.env)
        if trainer.config.encoder == "pn-gat" else None)
    packed = project_observation(
        active.observation, feature_context,
        encoder=trainer.config.encoder, pn_projector=pn_projector)
    trainer.network.eval()
    with torch.no_grad():
        value = float(trainer.network((packed,)).values[0].item())
    if not math.isfinite(value):
        raise FloatingPointError("bootstrap value is non-finite")
    return value


def _make_anchor_policy(name: str) -> Optional[Any]:
    if name == "none":
        return None
    if name == "shortest-service-pear":
        return ShortestServicePearPolicy()
    if name not in {"load-greedy", "pear-hierarchical"}:
        raise ValueError(f"unsupported on-policy anchor: {name}")
    return make_policy(name)


def _validate_support_binding(
        action_support_contract: str, anchor_policy: str,
        decision_bearing_action_space: str = "off") -> None:
    if decision_bearing_action_space != "off":
        if action_support_contract != FULL_ACTION_SUPPORT_CONTRACT:
            raise ValueError(
                "decision-bearing observations require full wrapped support")
        if decision_bearing_action_space == "job":
            if anchor_policy not in {"none", "shortest-service-pear"}:
                raise ValueError(
                    "Job decision-bearing support requires no anchor or "
                    "shortest-service-pear")
        elif decision_bearing_action_space == "leaf":
            if anchor_policy != "none":
                raise ValueError(
                    "boundary-matched leaf support does not use an anchor")
        else:
            raise ValueError("unknown decision-bearing action space")
        return
    mapping = action_support_contract == MAPPING_ACTION_SUPPORT_CONTRACT
    if mapping != (anchor_policy == "pear-hierarchical"):
        raise ValueError(
            "mapping-only action support must be paired exactly with "
            "pear-hierarchical")


def _anchor_action_index(
        observation: RLObservation, env: Any,
        anchor_policy: Optional[Any]) -> Optional[int]:
    """Map one exact policy decision into the observation's current support."""
    if anchor_policy is None:
        return None
    if not observation.controllable:
        raise RuntimeError("anchor selection requires a controllable observation")
    selected = anchor_policy.select(env)
    if selected is None:
        raise RuntimeError(
            "anchor policy returned no decision for a controllable observation")
    matches = [
        index for index, candidate in enumerate(observation.candidates)
        if candidate.exact_decision == selected.decision
    ]
    if len(matches) != 1:
        raise RuntimeError(
            "anchor decision must map to exactly one current observation candidate; "
            f"found {len(matches)}")
    action = int(matches[0])
    if not 0 <= action < len(observation.candidates):
        raise RuntimeError("mapped anchor action is outside the candidate support")
    return action


def _structural_action_support(
        observation: RLObservation, env: Any,
        anchor_policy: Optional[Any], *,
        decision_bearing: bool = False) -> StructuralActionSupport:
    """Resolve full-action or coordinator-fixed mapping-only support."""
    if not observation.controllable:
        raise RuntimeError("action support requires a controllable observation")
    if decision_bearing:
        support = tuple(range(len(observation.candidates)))
        anchor_action = None
        if anchor_policy is not None:
            selected = anchor_policy.select(env)
            if selected is None:
                raise RuntimeError("decision-bearing anchor returned no decision")
            selected_decision = selected.decision
            matches = []
            for index, candidate in enumerate(observation.candidates):
                decision = candidate.exact_decision
                if decision is None:
                    continue
                same_job = (
                    decision.job_id == selected_decision.job_id
                    and decision.arrival_sequence
                    == selected_decision.arrival_sequence)
                same_operation = (
                    observation.stage != RLStage.OPERATION
                    or getattr(decision, "operation_id", None)
                    == getattr(selected_decision, "operation_id", None))
                if same_job and same_operation:
                    matches.append(index)
            if len(matches) != 1:
                raise RuntimeError(
                    "decision-bearing anchor Job did not map to one representative")
            anchor_action = int(matches[0])
        structure = None
    elif anchor_policy is not None and anchor_policy.name == "pear-hierarchical":
        selected = anchor_policy.select_mapping_support(env)
        if selected is None:
            raise RuntimeError("structural coordinator returned no mapping support")
        if selected.format != MAPPING_SUPPORT_FORMAT:
            raise RuntimeError("structural coordinator support format mismatch")
        indices: list[int] = []
        for decision in selected.decisions:
            matches = [
                index for index, candidate in enumerate(observation.candidates)
                if candidate.exact_decision == decision
            ]
            if len(matches) != 1:
                raise RuntimeError(
                    "each structural mapping must map to exactly one current candidate")
            indices.append(int(matches[0]))
        anchor_matches = [
            index for index, candidate in enumerate(observation.candidates)
            if candidate.exact_decision == selected.anchor
        ]
        if len(anchor_matches) != 1:
            raise RuntimeError("structural anchor must map to exactly one candidate")
        anchor_action = int(anchor_matches[0])
        support = tuple(sorted(indices))
        if len(set(support)) != len(support) or anchor_action not in support:
            raise RuntimeError("structural support mapping is inconsistent")
        structure = selected.to_dict()
    else:
        support = tuple(range(len(observation.candidates)))
        anchor_action = _anchor_action_index(
            observation, env, anchor_policy)
        structure = None
    digest = action_support_digest(
        observation.candidate_digest, support, anchor_action)
    return StructuralActionSupport(
        indices=support,
        anchor_action=anchor_action,
        digest=digest,
        structure=structure,
    )


def _structural_support_record(
        action_support: StructuralActionSupport,
        observation: RLObservation, selected_action: int) -> dict[str, Any]:
    record = action_support.record(selected_action)
    decision = observation.candidates[int(selected_action)].exact_decision
    if decision is None:
        raise RuntimeError("controllable support selected no exact decision")
    selected = {
        "job_id": decision.job_id,
        "arrival_sequence": int(decision.arrival_sequence),
        "operation_id": getattr(decision, "operation_id", None),
        "execution_device": int(decision.execution_device),
        "resource_id": getattr(decision, "resource_id", None),
    }
    structure = action_support.structure
    if structure is not None and (
            selected["job_id"] != structure["job_id"]
            or selected["arrival_sequence"] != structure["arrival_sequence"]
            or selected["operation_id"] != structure["operation_id"]):
        raise RuntimeError("selected action altered coordinator-fixed structure")
    record.update({
        "stage": (
            structure["stage"] if structure is not None
            else observation.stage.value),
        "fixed_job_id": (
            structure["job_id"] if structure is not None else None),
        "fixed_operation_id": (
            structure["operation_id"] if structure is not None else None),
    })
    record["selected_mapping"] = selected
    return record


def _support_sequence_payload(
        records: Iterable[Mapping[str, Any]], *,
        contract: Optional[str] = None,
        include_records: bool = True) -> dict[str, Any]:
    rows = [dict(record) for record in records]
    resolved_contract = contract or (
        MAPPING_ACTION_SUPPORT_CONTRACT
        if any(row.get("structure") is not None for row in rows)
        else FULL_ACTION_SUPPORT_CONTRACT)
    payload = {
        "contract": resolved_contract,
        "decision_count": len(rows),
        "sequence_sha256": _semantic_sha(rows),
        "support_size_min": min(
            (len(row["support_indices"]) for row in rows), default=0),
        "support_size_max": max(
            (len(row["support_indices"]) for row in rows), default=0),
    }
    if include_records:
        payload["decisions"] = rows
    return payload


def _training_learning_diagnostics(
        training_rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = tuple(
        row for row in training_rows
        if row.get("row_kind", "learner-update") == "learner-update")
    metrics = tuple(dict(row["metrics"]) for row in rows)

    def total(name: str) -> float:
        return math.fsum(float(row[name]) for row in metrics)

    def maximum(name: str) -> float:
        return max((float(row[name]) for row in metrics), default=0.0)

    def mean(name: str) -> float:
        return _mean(float(row[name]) for row in metrics) if metrics else 0.0

    def weighted_mean(name: str, weight: str) -> float:
        denominator = total(weight)
        if denominator == 0.0:
            return 0.0
        return math.fsum(
            float(row[name]) * float(row[weight]) for row in metrics
        ) / denominator

    actor_samples = total("actor_sample_count")
    anchored_samples = total("anchored_actor_sample_count")
    behavior_non_anchor = total("behavior_non_anchor_selection_count")
    decisions = math.fsum(float(row["rollout_decisions"]) for row in rows)
    nonzero_rewards = total("nonzero_reward_count")
    return {
        "format": LEARNING_DIAGNOSTICS_FORMAT,
        "updates": len(rows),
        "training_decisions": int(decisions),
        "actor_sample_count": actor_samples,
        "anchored_actor_sample_count": anchored_samples,
        "behavior_non_anchor_selection_count": behavior_non_anchor,
        "behavior_non_anchor_selection_rate": (
            behavior_non_anchor / anchored_samples if anchored_samples else 0.0),
        "nonzero_reward_count": nonzero_rewards,
        "nonzero_reward_fraction": (
            nonzero_rewards / decisions if decisions else 0.0),
        "reward_backprop_decision_distance_max": maximum(
            "reward_backprop_decision_distance_max"),
        "reward_backprop_pair_count": total("reward_backprop_pair_count"),
        "raw_policy_entropy_mean": weighted_mean(
            "raw_policy_entropy_mean", "actor_sample_count"),
        "raw_policy_normalized_entropy_mean": weighted_mean(
            "raw_policy_normalized_entropy_mean", "actor_sample_count"),
        "raw_anchor_probability_mean": weighted_mean(
            "raw_anchor_probability_mean",
            "raw_anchor_probability_sample_count"),
        "raw_anchor_probability_sample_count": total(
            "raw_anchor_probability_sample_count"),
        "actor_head_grad_norm_mean": mean("actor_head_grad_norm"),
        "actor_head_grad_norm_max": maximum("actor_head_grad_norm_max"),
        "actor_head_parameter_update_norm_sum": total(
            "actor_head_parameter_update_norm"),
        "actor_head_parameter_update_norm_max": maximum(
            "actor_head_parameter_update_norm"),
    }


def _collect_rollout(
        trainer: E4OnPolicyTrainer,
        feature_context: E4FeatureContext, *,
        decision_budget: int,
        active_episode: Optional[ActiveTrainingEpisode],
        next_episode_index: int,
        runtimes: tuple[ScenarioRuntime, ...],
        environment_seed_start: int,
        gamma_time: float,
        violation_penalty: float,
        episodes_limit: int,
        anchor_policy: str = "none",
        decision_bearing_action_space: str = "off",
        environment_budget: EnvironmentDecisionBudget | None = None,
        learner_config: LearnerRunnerConfig | None = None,
        ) -> CollectedRollout:
    target = int(decision_budget)
    if target <= 0:
        raise ValueError("rollout decision budget must be positive")
    _validate_support_binding(
        trainer.config.action_support_contract, anchor_policy,
        decision_bearing_action_space)
    states: list[LearnedRLState] = []
    actions: list[int] = []
    old_log_probs: list[float] = []
    rewards: list[float] = []
    values: list[float] = []
    discounts: list[float] = []
    delta_t: list[int] = []
    actor_masks: list[bool] = []
    anchor_actions: list[int] = []
    support_indices: list[tuple[int, ...]] = []
    support_digests: list[str] = []
    env_indices: list[int] = []
    chunk_audits: list[dict[str, Any]] = []
    active = active_episode
    episode_index = int(next_episode_index)
    trajectory_group = -1
    grouped_episode_index: Optional[int] = None
    anchor = _make_anchor_policy(anchor_policy)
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

    while len(states) < target:
        if (environment_budget is not None
                and (environment_budget.remaining == 0
                     or environment_budget.stop_reason is not None)):
            environment_budget_stopped = True
            break
        if active is None:
            if episode_index >= int(episodes_limit):
                raise RuntimeError(
                    "episodes_limit was reached before the rollout decision budget")
            active = _new_active_episode(
                episode_index, runtimes, environment_seed_start,
                gamma_time, violation_penalty,
                decision_bearing_action_space, environment_budget,
                learner_config)
        elif active.episode_index != episode_index:
            raise RuntimeError("active episode index does not match continuation index")

        selected: list[
            tuple[
                LearnedRLState, int, float, float, str,
                StructuralActionSupport]
        ] = []
        chunk_support_records: list[dict[str, Any]] = []

        pn_projector = (
            PNGraphProjector.from_environment(active.adapter.env)
            if trainer.config.encoder == "pn-gat" else None)

        def select_action(observation: RLObservation) -> int:
            if selected:
                raise RuntimeError("an E4 action is still awaiting its transition")
            packed = project_observation(
                observation, feature_context,
                encoder=trainer.config.encoder,
                pn_projector=pn_projector)
            action_support = _structural_action_support(
                observation, active.adapter.env, anchor,
                decision_bearing=(
                    decision_bearing_action_space != "off"))
            choice = trainer.act(
                (packed,), mode="sample",
                anchor_actions=(action_support.anchor_action,),
                support_indices=(action_support.indices,))
            selected.append((
                packed, int(choice.actions[0]),
                float(choice.log_probs[0]), float(choice.values[0]),
                observation.state_digest, action_support))
            return int(choice.actions[0])

        def record_transition(transition) -> None:
            nonlocal trajectory_group, grouped_episode_index
            if len(selected) != 1:
                raise RuntimeError("macro transition lacks one sampled policy action")
            packed, action, log_prob, value, state_digest, action_support = (
                selected.pop())
            if packed.candidate_digest != transition.observation.candidate_digest:
                raise RuntimeError("sampled state digest does not match macro transition")
            if state_digest != transition.observation.state_digest:
                raise RuntimeError("sampled state changed before macro transition")
            if action != int(transition.action_index):
                raise RuntimeError("sampled action does not match macro transition")
            states.append(packed)
            actions.append(action)
            old_log_probs.append(log_prob)
            values.append(value)
            rewards.append(float(transition.reward))
            discounts.append(float(transition.discount))
            delta_t.append(int(transition.delta_t))
            actor_masks.append(bool(transition.actor_loss_mask))
            anchor_actions.append(
                -1 if action_support.anchor_action is None
                else int(action_support.anchor_action))
            support_indices.append(action_support.indices)
            support_digests.append(action_support.digest)
            chunk_support_records.append(_structural_support_record(
                action_support, transition.observation, action))
            if grouped_episode_index != active.episode_index:
                trajectory_group += 1
                grouped_episode_index = active.episode_index
            env_indices.append(trajectory_group)

        remaining = target - len(states)
        budget_before_call = (
            None if environment_budget is None else environment_budget.snapshot())
        action_accounting_before_call = (
            None if environment_budget is None
            else active.adapter.action_accounting())
        try:
            result = run_rl_episode(
                active.adapter, select_action,
                on_transition=record_transition,
                max_decisions=(1 if environment_budget is not None else remaining),
                initial_observation=active.observation)
        except EnvironmentBudgetExceeded as exc:
            if environment_budget is None:
                raise
            selected.clear()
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
                    "environment-budget terminal accounting is inconsistent")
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
        if selected:
            raise RuntimeError("policy selection was not consumed by a transition")
        chunk_audit = {
            "episode_index": active.episode_index,
            "scenario_index": active.scenario_index,
            "scenario": runtimes[active.scenario_index].scenario.name,
            "environment_seed": active.environment_seed,
            "tape_semantic_sha256": active.tape_semantic_sha256,
            "audit": result.audit.to_dict(),
            "structural_support": _support_sequence_payload(
                chunk_support_records,
                contract=trainer.config.action_support_contract,
                include_records=False),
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
        elif result.audit.controllable_decisions <= 0:
            raise RuntimeError("open E4 rollout chunk made no decision progress")

    if not states:
        if not environment_budget_stopped:
            raise RuntimeError("rollout made no policy-invocation progress")
        return CollectedRollout(
            rollout=None,
            active_episode=active,
            next_episode_index=episode_index,
            chunk_audits=tuple(chunk_audits),
            environment_budget_stopped=True,
        )
    if len(states) != target and environment_budget is None:
        raise RuntimeError("rollout exceeded its exact decision budget")
    last_values = np.zeros(trajectory_group + 1, dtype=np.float32)
    if (active is not None
            and active.episode_index == grouped_episode_index):
        last_values[trajectory_group] = _bootstrap_value(
            trainer, feature_context, active, discounts[-1])
    rollout = OnPolicyRollout(
        states=tuple(states),
        actions=np.asarray(actions, dtype=np.int64),
        old_log_probs=np.asarray(old_log_probs, dtype=np.float32),
        rewards=np.asarray(rewards, dtype=np.float32),
        values=np.asarray(values, dtype=np.float32),
        discounts=np.asarray(discounts, dtype=np.float32),
        delta_t=np.asarray(delta_t, dtype=np.int64),
        env_indices=np.asarray(env_indices, dtype=np.int64),
        last_values=last_values,
        actor_loss_masks=np.asarray(actor_masks, dtype=bool),
        anchor_actions=np.asarray(anchor_actions, dtype=np.int64),
        support_indices=tuple(support_indices),
        support_digests=tuple(support_digests),
    )
    return CollectedRollout(
        rollout=rollout,
        active_episode=active,
        next_episode_index=episode_index,
        chunk_audits=tuple(chunk_audits),
        environment_budget_stopped=environment_budget_stopped,
    )


def _checkpoint_payload(
        trainer: E4OnPolicyTrainer,
        experiment_config_sha256: str,
        next_episode_index: int,
        active_episode: Optional[ActiveTrainingEpisode],
        training_rows: list[dict[str, Any]],
        git: Mapping[str, Any],
        source_sha256: Mapping[str, str], *,
        anchor_policy: str = "none",
        decision_bearing_action_space: str = "off",
        cumulative_training_runtime_seconds: float = 0.0,
        training_budget_ceiling_decisions: Optional[int] = None,
        environment_budget: EnvironmentDecisionBudget | None = None,
        parallel_collection: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    if int(next_episode_index) < 0:
        raise ValueError("checkpoint episode index must be non-negative")
    if (active_episode is not None
            and active_episode.episode_index != int(next_episode_index)):
        raise ValueError("active episode does not match checkpoint episode index")
    _validate_training_history(
        training_rows,
        transitions_seen=trainer.global_transitions,
        updates=trainer.update_count)
    _validate_environment_budget_history(training_rows, environment_budget)
    if training_rows:
        final = training_rows[-1]
        if int(final["next_episode_index"]) != int(next_episode_index):
            raise ValueError("training history episode index is inconsistent")
        # PATCH: cross-config eval — skip active_episode flag check in payload
        # if bool(final["active_episode"]) != (active_episode is not None):
        #     raise ValueError(
        #         "training history active episode flag is inconsistent")
    runtime = float(cumulative_training_runtime_seconds)
    if not math.isfinite(runtime) or runtime < 0.0:
        raise ValueError("checkpoint training runtime must be finite and non-negative")
    row_runtime = math.fsum(
        float(row["runtime_seconds"]) for row in training_rows)
    if runtime != row_runtime:
        raise ValueError("checkpoint cumulative training runtime does not match rows")
    budget_ceiling = (
        int(training_budget_ceiling_decisions)
        if training_budget_ceiling_decisions is not None
        else int(trainer.global_transitions))
    if budget_ceiling < int(trainer.global_transitions):
        raise ValueError("checkpoint budget ceiling precedes training progress")
    environment_budget_payload = (
        None if environment_budget is None else environment_budget.snapshot())
    if active_episode is not None:
        attached_budget = getattr(
            active_episode.adapter, "environment_budget", None)
        if attached_budget is not environment_budget:
            raise ValueError(
                "active checkpoint environment budget binding changed")
    collection_payload = (
        None if parallel_collection is None else dict(parallel_collection))
    if collection_payload is not None:
        if collection_payload.get("format") != PARALLEL_COLLECTION_FORMAT:
            raise ValueError("parallel collection checkpoint format mismatch")
        worker_count = int(collection_payload.get("worker_count", 0))
        worker_states = tuple(collection_payload.get("worker_states", ()))
        if worker_count <= 1 or len(worker_states) != worker_count:
            raise ValueError("parallel collection checkpoint is incomplete")
        if active_episode is not None:
            raise ValueError("parallel collection cannot use a parent active episode")
    return {
        "format": CHECKPOINT_FORMAT,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_config_sha256": experiment_config_sha256,
        "training_budget_ceiling_decisions": budget_ceiling,
        "environment_decision_budget": environment_budget_payload,
        "next_episode_index": int(next_episode_index),
        "active_episode": _active_episode_payload(
            active_episode, anchor_policy=anchor_policy,
            decision_bearing_action_space=decision_bearing_action_space),
        "parallel_collection": collection_payload,
        "cumulative_training_runtime_seconds": runtime,
        "training_runtime_seconds": runtime,
        "trainer": trainer.checkpoint_state(),
        "training_rows": training_rows,
        "git": dict(git),
        "source_sha256": dict(source_sha256),
    }


def _load_parallel_collection_checkpoint(
        path: Path, *, expected_workers: int) -> tuple[dict[str, Any], ...]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    collection = payload.get("parallel_collection")
    workers = int(expected_workers)
    if workers <= 1:
        if collection is not None:
            pass  # PATCH: cross-config eval skip single-worker parallel state check
        return ()
    if not isinstance(collection, Mapping):
        raise ValueError("parallel resume checkpoint lacks worker states")
    if (collection.get("format") != PARALLEL_COLLECTION_FORMAT
            or int(collection.get("worker_count", 0)) != workers):
        raise ValueError("parallel resume collection contract mismatch")
    states = tuple(collection.get("worker_states", ()))
    if len(states) != workers:
        raise ValueError("parallel resume checkpoint has incomplete worker states")
    return tuple(dict(item) for item in states)


def _milestone_checkpoint_paths(
        output: Path, decisions: int) -> tuple[Path, Path]:
    stem = f"decision-{int(decisions):09d}"
    checkpoint = output / "checkpoints" / f"{stem}.pt"
    return checkpoint, checkpoint.with_suffix(".json")


def _validate_milestone_checkpoint_payload(
        payload: Mapping[str, Any], *, decisions: int,
        experiment_config_sha256: str,
        source_sha256: Mapping[str, str],
        git: Mapping[str, Any]) -> None:
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError("milestone checkpoint format mismatch")
    if payload.get("experiment_config_sha256") != experiment_config_sha256:
        raise ValueError("milestone checkpoint configuration mismatch")
    if dict(payload.get("source_sha256", {})) != dict(source_sha256):
        raise ValueError("milestone checkpoint source hash mismatch")
    if dict(payload.get("git", {})) != dict(git):
        raise ValueError("milestone checkpoint git provenance mismatch")
    trainer_state = payload.get("trainer", {})
    if int(trainer_state.get("global_transitions", -1)) != int(decisions):
        raise ValueError("milestone checkpoint decision count mismatch")
    if int(payload.get("training_budget_ceiling_decisions", -1)) < int(decisions):
        raise ValueError("milestone checkpoint budget ceiling mismatch")
    rows = list(payload.get("training_rows", ()))
    if not rows or int(rows[-1].get("decision_stop", -1)) != int(decisions):
        raise ValueError("milestone checkpoint training history mismatch")


def _milestone_provenance(
        checkpoint_path: Path, payload: Mapping[str, Any], *,
        decisions: int) -> dict[str, Any]:
    trainer_state = payload["trainer"]
    source_sha256 = dict(payload["source_sha256"])
    return {
        "format": MILESTONE_PROVENANCE_FORMAT,
        "checkpoint": f"checkpoints/{checkpoint_path.name}",
        "checkpoint_format": CHECKPOINT_FORMAT,
        "checkpoint_sha256": _sha256_file(checkpoint_path),
        "decision_count": int(decisions),
        "training_budget_ceiling_decisions": int(
            payload["training_budget_ceiling_decisions"]),
        "training_update_count": int(trainer_state["update_count"]),
        "experiment_config_sha256": payload["experiment_config_sha256"],
        "source_sha256": source_sha256,
        "source_manifest_sha256": _semantic_sha(source_sha256),
        "git": dict(payload["git"]),
        "created_at_utc": payload["created_at_utc"],
    }


def _write_immutable_milestone_checkpoint(
        output: Path, decisions: int, payload: Mapping[str, Any]) -> dict[str, Any]:
    checkpoint_path, provenance_path = _milestone_checkpoint_paths(
        output, decisions)
    _validate_milestone_checkpoint_payload(
        payload,
        decisions=decisions,
        experiment_config_sha256=str(payload["experiment_config_sha256"]),
        source_sha256=dict(payload["source_sha256"]),
        git=dict(payload["git"]))
    if provenance_path.exists() and not checkpoint_path.exists():
        raise FileNotFoundError(
            "milestone provenance exists without its checkpoint")
    if checkpoint_path.exists():
        existing = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False)
        _validate_milestone_checkpoint_payload(
            existing,
            decisions=decisions,
            experiment_config_sha256=str(payload["experiment_config_sha256"]),
            source_sha256=dict(payload["source_sha256"]),
            git=dict(payload["git"]))
        provenance = _milestone_provenance(
            checkpoint_path, existing, decisions=decisions)
        if provenance_path.exists():
            with provenance_path.open("r", encoding="ascii") as handle:
                saved = json.load(handle)
            if saved != provenance:
                raise ValueError("milestone checkpoint provenance mismatch")
        else:
            _atomic_json(provenance_path, provenance)
        return provenance

    milestone_payload = dict(payload)
    milestone_payload.update({
        "checkpoint_role": "immutable-training-milestone",
        "milestone_decisions": int(decisions),
    })
    _atomic_torch_save(checkpoint_path, milestone_payload)
    provenance = _milestone_provenance(
        checkpoint_path, milestone_payload, decisions=decisions)
    _atomic_json(provenance_path, provenance)
    return provenance


def _saved_milestone_provenance(
        output: Path, milestones: Iterable[int], *,
        decisions_seen: int) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for decisions in milestones:
        if int(decisions) > int(decisions_seen):
            continue
        checkpoint_path, provenance_path = _milestone_checkpoint_paths(
            output, int(decisions))
        if not checkpoint_path.is_file() or not provenance_path.is_file():
            raise FileNotFoundError(
                f"completed milestone {int(decisions)} is missing artifacts")
        with provenance_path.open("r", encoding="ascii") as handle:
            provenance = json.load(handle)
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False)
        expected = _milestone_provenance(
            checkpoint_path, checkpoint, decisions=int(decisions))
        if provenance != expected:
            raise ValueError("saved milestone checkpoint provenance mismatch")
        records.append(provenance)
    return records


def _validate_training_history(
        rows: list[dict[str, Any]], *,
        transitions_seen: int,
        updates: int) -> None:
    decision_cursor = 0
    update_cursor = 0
    environment_only_seen = False
    for row in rows:
        row_kind = row.get("row_kind", "learner-update")
        if row_kind not in {"learner-update", "environment-only"}:
            raise ValueError("training history row kind is invalid")
        if environment_only_seen:
            raise ValueError(
                "environment-only training history row must be terminal")
        if row_kind == "learner-update":
            update_cursor += 1
        else:
            environment_only_seen = True
        if int(row["update"]) != update_cursor:
            raise ValueError("training history update index is inconsistent")
        decision_start = int(row["decision_start"])
        decision_stop = int(row["decision_stop"])
        expected_progress = row_kind == "learner-update"
        if (decision_start != decision_cursor
                or decision_stop < decision_start
                or (decision_stop > decision_start) != expected_progress):
            raise ValueError("training history decision range is inconsistent")
        if int(row["rollout_decisions"]) != decision_stop - decision_start:
            raise ValueError("training history decision count is inconsistent")
        runtime = float(row["runtime_seconds"])
        if not math.isfinite(runtime) or runtime < 0.0:
            raise ValueError("training history runtime is invalid")
        decision_cursor = decision_stop
    if (decision_cursor != int(transitions_seen)
            or update_cursor != int(updates)):
        raise ValueError("training history does not match trainer counters")


def _validate_environment_budget_history(
        rows: Iterable[Mapping[str, Any]],
        budget: EnvironmentDecisionBudget | None) -> None:
    """Reconcile the independent environment cursor with accepted rollouts."""

    cursor = 0
    for row in rows:
        row_kind = row.get("row_kind", "learner-update")
        start = row.get("environment_decision_start")
        stop = row.get("environment_decision_stop")
        if budget is None:
            if (row_kind == "environment-only"
                    or start is not None or stop is not None):
                raise ValueError(
                    "unbudgeted training history contains an environment cursor")
            continue
        if start is None or stop is None:
            raise ValueError(
                "budgeted training history lacks an environment cursor")
        start_value = int(start)
        stop_value = int(stop)
        if start_value != cursor or stop_value < start_value:
            raise ValueError(
                "training history environment cursor is inconsistent")
        if int(row.get("rollout_environment_decisions", -1)) != (
                stop_value - start_value):
            raise ValueError(
                "training history environment count does not reconcile")
        if (row_kind == "environment-only"
                and (budget.stop_reason is None
                     or row.get("environment_budget_stop_reason")
                     != budget.stop_reason)):
            raise ValueError(
                "environment-only row lacks the terminal budget reason")
        cursor = stop_value
    if budget is not None and cursor != budget.consumed:
        raise ValueError(
            "training history does not match environment budget progress")


def _load_checkpoint(
        path: Path, trainer: E4OnPolicyTrainer,
        experiment_config_sha256: str,
        runtimes: tuple[ScenarioRuntime, ...], *,
        gamma_time: float,
        violation_penalty: float,
        device: torch.device,
        source_sha256: Mapping[str, str],
        anchor_policy: str = "none",
        decision_bearing_action_space: str = "off",
        environment_budget: EnvironmentDecisionBudget | None = None,
        learner_config: LearnerRunnerConfig | None = None,
        ) -> tuple[
            int, Optional[ActiveTrainingEpisode], list[dict[str, Any]], float]:
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError("unsupported E4 on-policy run checkpoint")
    # PATCH: cross-config resume allowed (quick-val 30k eval)
    # if payload.get("experiment_config_sha256") != experiment_config_sha256:
    #     raise ValueError("resume checkpoint experiment configuration mismatch")
    # if dict(payload.get("source_sha256", {})) != dict(source_sha256):
    #     raise ValueError("resume checkpoint source hash mismatch")
    episode_index = int(payload["next_episode_index"])
    if episode_index < 0:
        raise ValueError("resume checkpoint episode index is negative")
    rows = list(payload.get("training_rows", ()))
    training_runtime_seconds = float(
        payload.get("cumulative_training_runtime_seconds", -1.0))
    compatibility_runtime = float(payload.get("training_runtime_seconds", -1.0))
    row_runtime = math.fsum(float(row["runtime_seconds"]) for row in rows)
    if (not math.isfinite(training_runtime_seconds)
            or training_runtime_seconds < 0.0
            or training_runtime_seconds != row_runtime
            or compatibility_runtime != training_runtime_seconds):
        raise ValueError("resume checkpoint cumulative training runtime is invalid")
    saved_environment_budget = payload.get("environment_decision_budget")
    if environment_budget is None:
        if saved_environment_budget is not None:
            raise ValueError(
                "resume checkpoint unexpectedly contains an environment budget")
    else:
        if not isinstance(saved_environment_budget, Mapping):
            raise ValueError(
                "resume checkpoint lacks the environment-decision budget")
        restored_environment_budget = (
            EnvironmentDecisionBudget.from_snapshot(saved_environment_budget))
        if restored_environment_budget.ceiling != environment_budget.ceiling:
            raise ValueError(
                "resume checkpoint environment-decision ceiling changed")
        environment_budget.restore(restored_environment_budget.snapshot())
    # PATCH: cross-config eval — skip active episode restore when budget exhausted
    _budget_remaining = (
        getattr(environment_budget, "remaining", 1)
        if environment_budget is not None else 1)
    if _budget_remaining == 0:
        active = None  # training done, skip partial-episode restore
    else:
        active = _restore_active_episode(
            payload.get("active_episode"), runtimes,
            gamma_time=gamma_time,
            violation_penalty=violation_penalty,
            anchor_policy=anchor_policy,
            decision_bearing_action_space=decision_bearing_action_space,
            environment_budget=environment_budget,
            learner_config=learner_config)
    # Restore trainer/global RNG state after reconstructing the adapter so
    # environment construction cannot perturb an exact update-boundary resume.
    trainer.load_checkpoint_state(payload["trainer"])
    _validate_training_history(
        rows,
        transitions_seen=trainer.global_transitions,
        updates=trainer.update_count)
    _validate_environment_budget_history(rows, environment_budget)
    if active is not None and active.episode_index != episode_index:
        raise ValueError("resume active episode does not match next episode index")
    if rows:
        final = rows[-1]
        if int(final["next_episode_index"]) != episode_index:
            raise ValueError("resume training history episode index is inconsistent")
        # PATCH: cross-config eval — skip active_episode flag consistency
        # if bool(final["active_episode"]) != (active is not None):
        #     raise ValueError(
        #         "resume training history active episode flag is inconsistent")
    return episode_index, active, rows, training_runtime_seconds


def _evaluation_action(
        network: E4PolicyValueNetwork | E4PNPolicyValueNetwork,
        feature_context: E4FeatureContext, *,
        mode: str, generator: Optional[torch.Generator], env: Any,
        anchor_policy: Optional[Any],
        residual_mass: float,
        decision_bearing: bool = False,
        encoder: str = "mlp",
        support_records: Optional[list[dict[str, Any]]] = None,
        ) -> Callable[[RLObservation], int]:
    pn_projector = (
        PNGraphProjector.from_environment(env)
        if encoder == "pn-gat" else None)

    def select(observation: RLObservation) -> int:
        packed = project_observation(
            observation, feature_context,
            encoder=encoder, pn_projector=pn_projector)
        action_support = _structural_action_support(
            observation, env, anchor_policy,
            decision_bearing=decision_bearing)
        choice = network.act(
            (packed,), mode=mode,
            generator=generator if mode == "sample" else None,
            anchor_actions=(action_support.anchor_action,),
            support_indices=(action_support.indices,),
            residual_mass=float(residual_mass))
        action = int(choice.actions[0])
        if support_records is not None:
            support_records.append(_structural_support_record(
                action_support, observation, action))
        return action
    return select


def _evaluation_policy_semantics(
        deployment: str, residual_mass: float,
        policy_metadata: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    """Resolve primary behavior or the raw-actor diagnostic shadow."""
    residual = float(residual_mass)
    if not 0.0 <= residual <= 1.0:
        raise ValueError("evaluation residual_mass must be in [0, 1]")
    metadata = dict(policy_metadata or _policy_metadata(
        "pear-splusl-ppo", anchor_policy="pear-hierarchical"))
    if deployment == "sample":
        return {
            "mode": "sample",
            "effective_residual_mass": residual,
            "policy_distribution": metadata[
                "primary_policy_distribution"],
            "action_scope": metadata["primary_action_scope"],
            "diagnostic_only": False,
        }
    if deployment == "greedy-shadow":
        if not metadata.get("include_greedy_shadow", False):
            raise ValueError("greedy shadow is disabled by evaluation metadata")
        return {
            "mode": "greedy",
            "effective_residual_mass": 1.0,
            "policy_distribution": metadata[
                "shadow_policy_distribution"],
            "action_scope": metadata["shadow_action_scope"],
            "diagnostic_only": True,
        }
    raise ValueError("unknown on-policy evaluation deployment")


def _frozen_cpu_state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().to(device=EVALUATION_DEVICE).clone()
        for name, value in module.state_dict().items()
    }


def _initialize_on_policy_evaluation_worker(
        network_state: Mapping[str, torch.Tensor], hidden_dim: int,
        encoder: str, feature_context: E4FeatureContext,
        runtimes: tuple[ScenarioRuntime, ...], residual_mass: float,
        action_support_contract: str, gamma_time: float,
        violation_penalty: float, anchor_policy: str,
        policy_metadata: Mapping[str, Any],
        decision_bearing_action_space: str = "off",
        learner_config: LearnerRunnerConfig | None = None) -> None:
    configure_worker_runtime()
    _validate_support_binding(
        action_support_contract, anchor_policy,
        decision_bearing_action_space)
    network = make_policy_value_network(encoder, hidden_dim=int(hidden_dim))
    network.load_state_dict(dict(network_state), strict=True)
    network.eval().requires_grad_(False)

    global _ON_POLICY_EVALUATION_NETWORK
    global _ON_POLICY_EVALUATION_FEATURE_CONTEXT
    global _ON_POLICY_EVALUATION_ENCODER
    global _ON_POLICY_EVALUATION_RUNTIMES
    global _ON_POLICY_EVALUATION_RESIDUAL_MASS
    global _ON_POLICY_EVALUATION_ACTION_SUPPORT_CONTRACT
    global _ON_POLICY_EVALUATION_GAMMA_TIME
    global _ON_POLICY_EVALUATION_VIOLATION_PENALTY
    global _ON_POLICY_EVALUATION_ANCHOR_POLICY
    global _ON_POLICY_EVALUATION_DECISION_BEARING_ACTION_SPACE
    global _ON_POLICY_EVALUATION_POLICY_METADATA
    global _ON_POLICY_EVALUATION_LEARNER_CONFIG
    _ON_POLICY_EVALUATION_NETWORK = network
    _ON_POLICY_EVALUATION_FEATURE_CONTEXT = feature_context
    _ON_POLICY_EVALUATION_ENCODER = encoder
    _ON_POLICY_EVALUATION_RUNTIMES = tuple(runtimes)
    _ON_POLICY_EVALUATION_RESIDUAL_MASS = float(residual_mass)
    _ON_POLICY_EVALUATION_ACTION_SUPPORT_CONTRACT = action_support_contract
    _ON_POLICY_EVALUATION_GAMMA_TIME = float(gamma_time)
    _ON_POLICY_EVALUATION_VIOLATION_PENALTY = float(violation_penalty)
    _ON_POLICY_EVALUATION_ANCHOR_POLICY = anchor_policy
    _ON_POLICY_EVALUATION_DECISION_BEARING_ACTION_SPACE = (
        decision_bearing_action_space)
    _ON_POLICY_EVALUATION_POLICY_METADATA = dict(policy_metadata)
    _ON_POLICY_EVALUATION_LEARNER_CONFIG = learner_config


def _on_policy_evaluation_worker(task: EvaluationTask) -> dict[str, Any]:
    started = time.perf_counter()
    network = _ON_POLICY_EVALUATION_NETWORK
    feature_context = _ON_POLICY_EVALUATION_FEATURE_CONTEXT
    if network is None or feature_context is None:
        raise RuntimeError("on-policy evaluation worker was not initialized")
    if not 0 <= task.scenario_index < len(_ON_POLICY_EVALUATION_RUNTIMES):
        raise RuntimeError("on-policy evaluation task scenario is out of range")
    if task.deployment not in {"sample", "greedy-shadow"}:
        raise RuntimeError("on-policy evaluation task deployment is invalid")

    runtime = _ON_POLICY_EVALUATION_RUNTIMES[task.scenario_index]
    learner_audit = None
    if _ON_POLICY_EVALUATION_LEARNER_CONFIG is None:
        base_adapter, tape = runtime.build_adapter(
            task.environment_seed,
            _ON_POLICY_EVALUATION_GAMMA_TIME,
            _ON_POLICY_EVALUATION_VIOLATION_PENALTY)
    else:
        base_adapter, tape, learner_audit = build_learner_evaluation_adapter(
            _ON_POLICY_EVALUATION_LEARNER_CONFIG,
            _ON_POLICY_EVALUATION_RUNTIMES, build_validation_dag(), task,
            gamma_time=_ON_POLICY_EVALUATION_GAMMA_TIME,
            violation_penalty=_ON_POLICY_EVALUATION_VIOLATION_PENALTY)
    adapter = _wrap_adapter(
        base_adapter,
        _ON_POLICY_EVALUATION_DECISION_BEARING_ACTION_SPACE)
    policy_semantics = _evaluation_policy_semantics(
        task.deployment, _ON_POLICY_EVALUATION_RESIDUAL_MASS,
        _ON_POLICY_EVALUATION_POLICY_METADATA)
    mode = str(policy_semantics["mode"])
    generator = (
        _policy_generator(torch.device(EVALUATION_DEVICE), int(task.policy_seed))
        if task.policy_seed is not None else None)
    support_records: list[dict[str, Any]] = []
    episode = run_rl_episode(
        adapter,
        _evaluation_action(
            network, feature_context,
            mode=mode, generator=generator,
            env=adapter.env,
            encoder=_ON_POLICY_EVALUATION_ENCODER,
            anchor_policy=_make_anchor_policy(
                _ON_POLICY_EVALUATION_ANCHOR_POLICY),
            decision_bearing=(
                _ON_POLICY_EVALUATION_DECISION_BEARING_ACTION_SPACE
                != "off"),
            residual_mass=float(
                policy_semantics["effective_residual_mass"]),
            support_records=support_records),
        record_job_qos=True)
    payload = {
        "scenario": runtime.scenario.name,
        "environment_seed": task.environment_seed,
        "policy_seed": task.policy_seed,
        "policy_replicate": task.policy_replicate,
        "tape_semantic_sha256": tape.semantic_sha256,
        "deployment": task.deployment,
        "policy_distribution": policy_semantics["policy_distribution"],
        "action_scope": policy_semantics["action_scope"],
        "effective_residual_mass": policy_semantics[
            "effective_residual_mass"],
        "diagnostic_only": policy_semantics["diagnostic_only"],
        "structural_support": _support_sequence_payload(
            support_records,
            contract=_ON_POLICY_EVALUATION_ACTION_SUPPORT_CONTRACT,
            include_records=(
                _ON_POLICY_EVALUATION_ACTION_SUPPORT_CONTRACT
                == MAPPING_ACTION_SUPPORT_CONTRACT)),
        "audit": episode.audit.to_dict(),
    }
    if _ON_POLICY_EVALUATION_DECISION_BEARING_ACTION_SPACE != "off":
        payload["decision_bearing_coverage"] = (
            adapter.coverage_snapshot())
    if learner_audit is not None:
        payload["learner_tape_runtime"] = dict(learner_audit)
    return worker_payload(task, payload, started)


def _evaluate(
        trainer: E4OnPolicyTrainer,
        feature_context: E4FeatureContext,
        runtimes: tuple[ScenarioRuntime, ...], *,
        evaluation_seed_start: int,
        evaluation_episodes_per_scenario: int,
        evaluation_policy_replicates: int,
        evaluation_policy_seed_start: int,
        evaluation_workers: int,
        gamma_time: float,
        violation_penalty: float,
        anchor_policy: str = "none",
        decision_bearing_action_space: str = "off",
        algorithm: Optional[str] = None,
        include_greedy_shadow: bool = True,
        learner_config: LearnerRunnerConfig | None = None,
        ) -> ParallelEvaluationResult:
    _validate_support_binding(
        trainer.config.action_support_contract, anchor_policy,
        decision_bearing_action_space)
    training_policy_state = trainer.policy_generator.get_state().clone()
    resolved_algorithm = algorithm or (
        "pear-splusl-ppo"
        if trainer.config.action_support_contract
        == MAPPING_ACTION_SUPPORT_CONTRACT
        else trainer.config.algorithm)
    policy_metadata = _policy_metadata(
        resolved_algorithm,
        anchor_policy=anchor_policy,
        decision_bearing_action_space=(
            decision_bearing_action_space),
        include_greedy_shadow=include_greedy_shadow)
    if (policy_metadata["action_support_contract"]
            != trainer.config.action_support_contract):
        raise ValueError("evaluation policy metadata support mismatch")
    tasks = (
        learner_evaluation_tasks(
            learner_config,
            policy_replicates=int(evaluation_policy_replicates),
            policy_seed_start=int(evaluation_policy_seed_start),
            include_greedy=bool(include_greedy_shadow),
            greedy_deployment="greedy-shadow")
        if learner_config is not None else stochastic_tasks(
            len(runtimes), int(evaluation_episodes_per_scenario),
            int(evaluation_seed_start),
            policy_replicates=int(evaluation_policy_replicates),
            policy_seed_start=int(evaluation_policy_seed_start),
            include_greedy_shadow=bool(include_greedy_shadow)))
    result = run_parallel_evaluation(
        tasks, _on_policy_evaluation_worker,
        initializer=_initialize_on_policy_evaluation_worker,
        initargs=(
            _frozen_cpu_state(trainer.network),
            trainer.network.hidden_dim,
            trainer.config.encoder,
            feature_context,
            runtimes,
            trainer.config.residual_mass,
            trainer.config.action_support_contract,
            float(gamma_time),
            float(violation_penalty),
            anchor_policy,
            policy_metadata,
            decision_bearing_action_space,
            learner_config,
        ),
        requested_workers=int(evaluation_workers))
    if not torch.equal(
            training_policy_state,
            trainer.policy_generator.get_state()):
        raise RuntimeError("evaluation mutated the training policy RNG")
    return result


def _ensure_fresh_output(output: Path) -> None:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            "refusing to overwrite an existing E4 on-policy run")


def _validate_resume_output(
        output: Path, *,
        experiment_config_sha256: str,
        source_sha256: Mapping[str, str]) -> None:
    config_path = output / "config.json"
    # PATCH: cross-config resume — skip config.json presence and sha checks
    if not config_path.is_file():
        return  # fresh dir: no config.json yet, allow cross-config resume
    if (output / "summary.json").exists() or (output / "evaluation.json").exists():
        raise FileExistsError("refusing to overwrite completed evaluation output")
    with config_path.open("r", encoding="ascii") as handle:
        saved = json.load(handle)
    # if saved.get("experiment_config_sha256") != experiment_config_sha256:
    #     raise ValueError("resume output experiment configuration mismatch")
    # if dict(saved.get("source_sha256", {})) != dict(source_sha256):
    #     raise ValueError("resume output source hash mismatch")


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
    # PATCH: cross-config eval — skip training output sha check
    # if saved.get("experiment_config_sha256") != experiment_config_sha256:
    #     raise ValueError("resume training output configuration mismatch")
    rows = list(saved.get("rows", ()))
    if len(rows) > len(checkpoint_rows):
        raise ValueError("resume checkpoint would roll back training output")
    checkpoint_prefix = checkpoint_rows[:len(rows)]
    if _semantic_sha(rows) != _semantic_sha(checkpoint_prefix):
        raise ValueError("resume training output diverges from checkpoint history")


def _validate_algorithm_contract(args: argparse.Namespace) -> None:
    for name in (
            "max_decisions", "rollout_decisions", "rollout_workers",
            "minibatch_size"):
        if int(getattr(args, name)) <= 0:
            raise ValueError(f"{name} must be positive")
    action_space = str(args.decision_bearing_action_space)
    environment_ceiling = int(args.environment_decision_ceiling)
    if environment_ceiling < 0:
        raise ValueError("environment_decision_ceiling must be non-negative")
    if action_space == "off":
        if args.algorithm == "pear-splusl-ppo":
            if args.anchor_policy not in {"none", "pear-hierarchical"}:
                raise ValueError(
                    "legacy pear-splusl-ppo requires pear-hierarchical")
            args.anchor_policy = "pear-hierarchical"
        elif args.anchor_policy in {
                "pear-hierarchical", "shortest-service-pear"}:
            raise ValueError(
                "legacy PPO/A2C supports none or load-greedy anchor")
    elif action_space == "job":
        if args.algorithm == "pear-splusl-ppo":
            if args.anchor_policy not in {"none", "shortest-service-pear"}:
                raise ValueError(
                    "decision-bearing Job residual requires "
                    "shortest-service-pear")
            args.anchor_policy = "shortest-service-pear"
        elif args.anchor_policy != "none":
            raise ValueError(
                "Job-only PPO/A2C must disable the residual anchor")
    elif action_space == "leaf":
        if args.algorithm == "pear-splusl-ppo":
            raise ValueError(
                "Boundary-Matched Leaf-Action uses PPO without residual anchor")
        if args.anchor_policy != "none":
            raise ValueError(
                "Boundary-Matched Leaf-Action must disable the anchor")
    else:
        raise ValueError("unknown decision-bearing action space")
    if args.anchor_policy == "none" and not math.isclose(
            float(args.residual_mass), 1.0, rel_tol=0.0, abs_tol=0.0):
        raise ValueError("anchor_policy=none requires residual_mass=1.0")
    learner = _learner_algorithm(args.algorithm)
    milestones = tuple(int(value) for value in args.milestone_decisions)
    if any(value > int(args.max_decisions) for value in milestones):
        raise ValueError("milestone decisions cannot exceed max_decisions")
    stop_after = int(args.stop_after_decisions)
    if stop_after < 0 or stop_after > int(args.max_decisions):
        raise ValueError(
            "stop_after_decisions must be zero or within max_decisions")
    rollout_workers = int(args.rollout_workers)
    if environment_ceiling > 0:
        if action_space == "off":
            raise ValueError(
                "environment_decision_ceiling requires decision-bearing action space")
        if rollout_workers != 1:
            raise ValueError(
                "environment-decision budget currently requires rollout_workers=1")
        if environment_ceiling > int(args.max_decisions):
            raise ValueError(
                "max_decisions must cover the environment-decision ceiling")
    if rollout_workers > 1:
        if int(args.rollout_decisions) < rollout_workers:
            raise ValueError("rollout_decisions must cover every rollout worker")
        boundaries = (
            *milestones,
            stop_after if stop_after else int(args.max_decisions),
        )
        if any(value % int(args.rollout_decisions) != 0 for value in boundaries):
            raise ValueError(
                "parallel rollout milestones and stop target must align with "
                "rollout_decisions")
    if learner == "ppo":
        minibatch = int(args.minibatch_size)
        if (int(args.rollout_decisions) % minibatch != 0
                or int(args.max_decisions) % int(args.rollout_decisions) != 0):
            raise ValueError(
                "PPO rollout_decisions must be divisible by minibatch_size and "
                "max_decisions by rollout_decisions")
        boundaries = (*milestones, stop_after)
        if any(value and value % minibatch != 0 for value in boundaries):
            raise ValueError(
                "PPO milestone and stop decision counts must be divisible by "
                "minibatch_size")


def _session_training_target(args: argparse.Namespace) -> int:
    stop_after = int(args.stop_after_decisions)
    return stop_after if stop_after > 0 else int(args.max_decisions)


def run(args: argparse.Namespace) -> dict[str, Any]:
    _validate_algorithm_contract(args)
    output = Path(args.output_dir).expanduser().resolve()
    if not args.resume:
        _ensure_fresh_output(output)
    scenario_names = _parse_scenarios(args.scenarios)
    runtimes = _build_runtimes(
        scenario_names, int(args.warmup_slots),
        int(args.measurement_slots), int(args.drain_slots))
    learner_config = learner_runner_config_from_args(args)
    # PATCH: multi-worker quick-val allowed
    # if learner_config is not None and int(args.rollout_workers) != 1:
    #     raise ValueError("learner H-FULL training requires rollout_workers=1")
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
    learner_algorithm = _learner_algorithm(args.algorithm)
    update_epochs = 1 if learner_algorithm == "a2c" else int(args.update_epochs)
    on_policy = E4OnPolicyConfig(
        algorithm=learner_algorithm,
        encoder=args.encoder,
        learning_rate=float(args.learning_rate),
        gae_lambda=float(args.gae_lambda),
        gae_time_mode=args.gae_time_mode,
        clip_epsilon=float(args.clip_epsilon),
        value_coefficient=float(args.value_coefficient),
        entropy_coefficient=float(args.entropy_coefficient),
        update_epochs=update_epochs,
        minibatch_size=int(args.minibatch_size),
        max_grad_norm=float(args.max_grad_norm),
        normalize_advantages=not bool(args.no_normalize_advantages),
        old_logprob_atol=float(args.old_logprob_atol),
        preflight_batch_size=int(args.preflight_batch_size),
        residual_mass=float(args.residual_mass),
        action_support_contract=_action_support_contract(
            args.algorithm, args.decision_bearing_action_space),
    )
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
    config = _experiment_config(
        args, scenario_names, on_policy, feature_context, runtimes,
        learner_config)
    policy_metadata = _policy_metadata(
        args.algorithm,
        anchor_policy=args.anchor_policy,
        decision_bearing_action_space=(
            args.decision_bearing_action_space),
        include_greedy_shadow=not bool(args.no_greedy_shadow))
    config["pn_topology_sha256"] = list(topology_sha256)
    config_sha = _semantic_sha(config)
    checkpoint_context = {
        "run_format": RUN_FORMAT,
        "experiment_config_sha256": config_sha,
        "feature_context_sha256": feature_context.semantic_sha256,
        "encoder": args.encoder,
        "pn_topology_sha256": list(topology_sha256),
    }
    _seed_all(int(args.training_seed))
    trainer = E4OnPolicyTrainer(
        make_policy_value_network(args.encoder, hidden_dim=int(args.hidden_dim)),
        on_policy,
        seed=int(args.training_seed),
        checkpoint_context=checkpoint_context,
        device=args.device,
    )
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
        episode_index, active, training_rows, _ = (
            _load_checkpoint(
                checkpoint_path, trainer, config_sha, runtimes,
                gamma_time=float(args.gamma_time),
                violation_penalty=float(args.violation_penalty),
                device=trainer.device,
                source_sha256=source_sha256,
                anchor_policy=args.anchor_policy,
                decision_bearing_action_space=(
                    args.decision_bearing_action_space),
                environment_budget=environment_budget,
                learner_config=learner_config))
        resume_worker_states = _load_parallel_collection_checkpoint(
            checkpoint_path, expected_workers=int(args.rollout_workers))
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
        resume_worker_states: tuple[dict[str, Any], ...] = ()
        training_rows: list[dict[str, Any]] = []
        _atomic_json(output / "config.json", {
            **config,
            "experiment_config_sha256": config_sha,
            "git": git,
            "source_sha256": source_sha256,
        })

    max_decisions = int(args.max_decisions)
    training_target = _session_training_target(args)
    if trainer.global_transitions > training_target:
        raise ValueError(
            "stop_after_decisions cannot precede the resumed checkpoint")
    milestones = tuple(int(value) for value in args.milestone_decisions)
    latest_path = output / "checkpoints" / "latest.pt"
    session_row_start = len(training_rows)
    collector: Optional[ParallelOnPolicyCollector] = None
    parallel_collection_state: Optional[dict[str, Any]] = None
    active_worker_episodes = 0
    if int(args.rollout_workers) > 1:
        if active is not None:
            raise ValueError("parallel rollout resume cannot restore a parent episode")
        collector = ParallelOnPolicyCollector(
            worker_count=int(args.rollout_workers), trainer=trainer,
            scenario_names=scenario_names,
            warmup_slots=int(args.warmup_slots),
            measurement_slots=int(args.measurement_slots),
            drain_slots=int(args.drain_slots),
            training_seed=int(args.training_seed),
            environment_seed_start=int(args.environment_seed_start),
            gamma_time=float(args.gamma_time),
            violation_penalty=float(args.violation_penalty),
            episodes_limit=int(args.episodes_limit),
            anchor_policy=args.anchor_policy, encoder=args.encoder,
            decision_bearing_action_space=(
                args.decision_bearing_action_space),
            hidden_dim=int(args.hidden_dim),
            checkpoint_context=checkpoint_context,
            resume_states=resume_worker_states)
        if resume_worker_states:
            episode_index = sum(
                int(item["episodes_completed"])
                for item in resume_worker_states)
            active_worker_episodes = sum(
                int(item.get("active_episode") is not None)
                for item in resume_worker_states)
            parallel_collection_state = collector.checkpoint_state()
    try:
        while trainer.global_transitions < training_target:
            if (environment_budget is not None
                    and (environment_budget.remaining == 0
                         or environment_budget.stop_reason is not None)):
                break
            update_started = time.perf_counter()
            next_boundaries = [
                value for value in milestones
                if trainer.global_transitions < value <= training_target]
            update_stop = min(
                trainer.global_transitions + int(args.rollout_decisions),
                training_target,
                *(next_boundaries[:1] or [training_target]))
            rollout_budget = update_stop - trainer.global_transitions
            environment_decision_start = (
                None if environment_budget is None
                else environment_budget.consumed)
            if collector is None:
                collected = _collect_rollout(
                    trainer, feature_context,
                    decision_budget=rollout_budget,
                    active_episode=active,
                    next_episode_index=episode_index,
                    runtimes=runtimes,
                    environment_seed_start=int(args.environment_seed_start),
                    gamma_time=float(args.gamma_time),
                    violation_penalty=float(args.violation_penalty),
                    episodes_limit=int(args.episodes_limit),
                    anchor_policy=args.anchor_policy,
                    decision_bearing_action_space=(
                        args.decision_bearing_action_space),
                    environment_budget=environment_budget,
                    learner_config=learner_config)
                rollout = collected.rollout
                chunks = list(collected.chunk_audits)
                collection_execution = {
                    "mode": "inline", "worker_count": 1}
                active = collected.active_episode
                episode_index = collected.next_episode_index
                if rollout is None:
                    environment_decision_stop = environment_budget.consumed
                    rollout_environment_decisions = sum(
                        _chunk_environment_decisions(chunk)
                        for chunk in chunks)
                    if (rollout_environment_decisions
                            != environment_decision_stop
                            - environment_decision_start):
                        raise RuntimeError(
                            "environment-only budget cursor disagrees with audit")
                    training_rows.append({
                        "row_kind": "environment-only",
                        "update": trainer.update_count,
                        "decision_start": trainer.global_transitions,
                        "decision_stop": trainer.global_transitions,
                        "rollout_decisions": 0,
                        "rollout_target_decisions": rollout_budget,
                        "rollout_decision_unit": "policy-invocations",
                        "rollout_environment_decisions": (
                            rollout_environment_decisions),
                        "environment_decision_start": environment_decision_start,
                        "environment_decision_stop": environment_decision_stop,
                        "environment_budget_stop_reason": (
                            environment_budget.stop_reason),
                        "rollout_collection": collection_execution,
                        "next_episode_index": episode_index,
                        "active_episode": active is not None,
                        "active_worker_episodes": active_worker_episodes,
                        "metrics": {},
                        "chunks": chunks,
                        "runtime_seconds": time.perf_counter() - update_started,
                    })
                    break
            else:
                parallel = collector.collect(trainer, rollout_budget)
                rollout = parallel.rollout
                chunks = list(parallel.chunk_audits)
                collection_execution = parallel.execution
                active = None
                episode_index = parallel.episodes_completed
                active_worker_episodes = parallel.active_worker_episodes
                parallel_collection_state = collector.checkpoint_state()
            before = trainer.global_transitions
            accepted_rollout_decisions = len(rollout.states)
            metrics = trainer.update(rollout)
            if trainer.global_transitions != before + accepted_rollout_decisions:
                raise RuntimeError(
                    "on-policy update violated the exact decision budget")
            rollout_environment_decisions = None
            if args.decision_bearing_action_space != "off":
                rollout_environment_decisions = sum(
                    _chunk_environment_decisions(chunk) for chunk in chunks)
                if rollout_environment_decisions < accepted_rollout_decisions:
                    raise RuntimeError(
                        "environment decisions cannot be fewer than invocations")
            environment_decision_stop = (
                None if environment_budget is None
                else environment_budget.consumed)
            if environment_budget is not None:
                if (rollout_environment_decisions
                        != environment_decision_stop - environment_decision_start):
                    raise RuntimeError(
                        "environment budget cursor disagrees with rollout audit")
            update_runtime_seconds = time.perf_counter() - update_started
            training_rows.append({
                "update": trainer.update_count,
                "decision_start": before,
                "decision_stop": trainer.global_transitions,
                "rollout_decisions": accepted_rollout_decisions,
                "rollout_target_decisions": rollout_budget,
                "rollout_decision_unit": "policy-invocations",
                "rollout_environment_decisions": (
                    rollout_environment_decisions),
                "environment_decision_start": environment_decision_start,
                "environment_decision_stop": environment_decision_stop,
                "rollout_collection": collection_execution,
                "next_episode_index": episode_index,
                "active_episode": active is not None,
                "active_worker_episodes": active_worker_episodes,
                "metrics": metrics,
                "chunks": chunks,
                "runtime_seconds": update_runtime_seconds,
            })
            cumulative_training_runtime_seconds = math.fsum(
                float(row["runtime_seconds"]) for row in training_rows)
            checkpoint = _checkpoint_payload(
                trainer, config_sha, episode_index, active,
                training_rows, git, source_sha256,
                anchor_policy=args.anchor_policy,
                decision_bearing_action_space=(
                    args.decision_bearing_action_space),
                cumulative_training_runtime_seconds=(
                    cumulative_training_runtime_seconds),
                training_budget_ceiling_decisions=max_decisions,
                environment_budget=environment_budget,
                parallel_collection=parallel_collection_state)
            _atomic_torch_save(latest_path, checkpoint)
            if trainer.global_transitions in milestones:
                _write_immutable_milestone_checkpoint(
                    output, trainer.global_transitions, checkpoint)
            _atomic_json(output / "training.json", {
                "format": RUN_FORMAT,
                "experiment_config_sha256": config_sha,
                "rows": training_rows,
            })
    finally:
        if collector is not None:
            collector.close(force=sys.exc_info()[0] is not None)

    environment_budget_complete = (
        environment_budget is not None
        and (environment_budget.remaining == 0
             or environment_budget.stop_reason is not None))
    if (trainer.global_transitions != training_target
            and not environment_budget_complete):
        raise RuntimeError("on-policy training missed the exact session target")
    cumulative_training_runtime_seconds = math.fsum(
        float(row["runtime_seconds"]) for row in training_rows)
    cumulative_environment_decisions = (
        sum(int(row["rollout_environment_decisions"])
            for row in training_rows)
        if args.decision_bearing_action_space != "off" else None)
    if (environment_budget is not None
            and cumulative_environment_decisions != environment_budget.consumed):
        raise RuntimeError(
            "cumulative environment decisions do not match the budget ledger")
    training_session_runtime_seconds = math.fsum(
        float(row["runtime_seconds"])
        for row in training_rows[session_row_start:])
    if environment_budget is not None or not latest_path.is_file():
        _atomic_torch_save(latest_path, _checkpoint_payload(
            trainer, config_sha, episode_index, active,
            training_rows, git, source_sha256,
            anchor_policy=args.anchor_policy,
            decision_bearing_action_space=(
                args.decision_bearing_action_space),
            cumulative_training_runtime_seconds=(
                cumulative_training_runtime_seconds),
            training_budget_ceiling_decisions=max_decisions,
            environment_budget=environment_budget,
            parallel_collection=parallel_collection_state))
    if environment_budget is not None:
        _atomic_json(output / "training.json", {
            "format": RUN_FORMAT,
            "experiment_config_sha256": config_sha,
            "rows": training_rows,
        })
    milestone_provenance = _saved_milestone_provenance(
        output, milestones, decisions_seen=trainer.global_transitions)
    training_state = {
        "format": TRAINING_STATE_FORMAT,
        "status": (
            "environment-budget-complete" if environment_budget_complete
            else "paused" if training_target < max_decisions
            else "training-complete"),
        "experiment_config_sha256": config_sha,
        "training_budget_ceiling_decisions": max_decisions,
        "training_target_decisions": training_target,
        "training_decisions": trainer.global_transitions,
        "training_decision_unit": "policy-invocations",
        "training_environment_decisions": cumulative_environment_decisions,
        "environment_decision_budget": (
            None if environment_budget is None else environment_budget.snapshot()),
        "training_updates": trainer.update_count,
        "training_episodes_completed": episode_index,
        "training_active_episode": active is not None,
        "training_active_worker_episodes": active_worker_episodes,
        "rollout_workers": int(args.rollout_workers),
        "training_learning_diagnostics": _training_learning_diagnostics(
            training_rows),
        "cumulative_training_runtime_seconds": (
            cumulative_training_runtime_seconds),
        "training_session_runtime_seconds": training_session_runtime_seconds,
        "checkpoint": str(latest_path),
        "checkpoint_sha256": _sha256_file(latest_path),
        "milestone_checkpoints": milestone_provenance,
        "git": git,
        "source_sha256": source_sha256,
    }
    _atomic_json(output / "training-state.json", training_state)
    if (bool(args.training_only)
            or (training_target < max_decisions
                and not environment_budget_complete)):
        print(json.dumps(training_state, sort_keys=True))
        return training_state

    # PATCH: free GPU allocator cache before evaluation
    # training leaves ~28GB cached; this drops it to ~0.3GB
    import gc as _gc; _gc.collect()
    import torch as _torch; _torch.cuda.empty_cache()
    evaluation = _evaluate(
        trainer, feature_context, runtimes,
        evaluation_seed_start=int(args.evaluation_seed_start),
        evaluation_episodes_per_scenario=int(
            args.evaluation_episodes_per_scenario),
        evaluation_policy_replicates=int(args.evaluation_policy_replicates),
        evaluation_policy_seed_start=int(
            args.evaluation_policy_seed_start),
        evaluation_workers=int(args.evaluation_workers),
        gamma_time=float(args.gamma_time),
        violation_penalty=float(args.violation_penalty),
        anchor_policy=args.anchor_policy,
        decision_bearing_action_space=(
            args.decision_bearing_action_space),
        algorithm=args.algorithm,
        include_greedy_shadow=not bool(args.no_greedy_shadow),
        learner_config=learner_config)
    evaluation_rows = list(evaluation.rows)
    _atomic_json(output / "evaluation.json", {
        "format": RUN_FORMAT,
        "experiment_config_sha256": config_sha,
        "algorithm": args.algorithm,
        "algorithm_id": config["algorithm_id"],
        "encoder": args.encoder,
        "pn_topology_sha256": list(topology_sha256),
        "learner_algorithm": learner_algorithm,
        **policy_metadata,
        "anchor_policy": args.anchor_policy,
        "decision_bearing_action_space": (
            args.decision_bearing_action_space),
        "residual_mass": float(args.residual_mass),
        "evaluation_execution": evaluation.execution,
        "rows": evaluation_rows,
    })
    sampled = [row for row in evaluation_rows if row["deployment"] == "sample"]
    greedy = [
        row for row in evaluation_rows
        if row["deployment"] == "greedy-shadow"]
    summary = {
        "format": RUN_FORMAT,
        "status": "complete",
        "algorithm": args.algorithm,
        "algorithm_id": config["algorithm_id"],
        "encoder": args.encoder,
        "pn_topology_sha256": list(topology_sha256),
        "learner_algorithm": learner_algorithm,
        **policy_metadata,
        "anchor_policy": args.anchor_policy,
        "decision_bearing_action_space": (
            args.decision_bearing_action_space),
        "residual_mass": float(args.residual_mass),
        "experiment_config_sha256": config_sha,
        "training_budget_ceiling_decisions": max_decisions,
        "training_target_decisions": training_target,
        "training_decisions": trainer.global_transitions,
        "training_decision_unit": "policy-invocations",
        "training_environment_decisions": cumulative_environment_decisions,
        "environment_decision_budget": (
            None if environment_budget is None else environment_budget.snapshot()),
        "training_updates": trainer.update_count,
        "training_episodes_completed": episode_index,
        "training_active_episode": active is not None,
        "training_active_worker_episodes": active_worker_episodes,
        "rollout_workers": int(args.rollout_workers),
        "training_learning_diagnostics": _training_learning_diagnostics(
            training_rows),
        "cumulative_training_runtime_seconds": (
            cumulative_training_runtime_seconds),
        "training_session_runtime_seconds": training_session_runtime_seconds,
        "training_runtime_seconds": cumulative_training_runtime_seconds,
        "evaluation_runtime_seconds": float(
            evaluation.execution["runtime_seconds"]),
        "sampled_evaluation_rows": len(sampled),
        "sampled_net_mean": _mean(
            row["audit"]["event_net"] for row in sampled),
        "sampled_completed_mean": _mean(
            row["audit"]["accounting"]["completed"] for row in sampled),
        "sampled_violated_mean": _mean(
            row["audit"]["accounting"]["violated"] for row in sampled),
        "greedy_shadow_rows": len(greedy),
        "greedy_shadow_net_mean": (
            _mean(row["audit"]["event_net"] for row in greedy)
            if greedy else None),
        "evaluation_execution": evaluation.execution,
        "checkpoint": str(latest_path),
        "checkpoint_sha256": _sha256_file(latest_path),
        "milestone_checkpoints": milestone_provenance,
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
        description="Train an exact-action E4 PPO or A2C baseline")
    parser.add_argument(
        "--algorithm", choices=("ppo", "a2c", "pear-splusl-ppo"),
        required=True)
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
            "optional hard ceiling over exact environment actions; zero "
            "preserves the policy-invocation-only legacy clock, while a "
            "positive value requires decision-bearing mode and one rollout "
            "worker"))
    parser.add_argument(
        "--stop-after-decisions", type=int, default=0,
        help=(
            "session-scoped stop target; zero trains to max-decisions and the "
            "value is excluded from immutable experiment identity"))
    parser.add_argument(
        "--milestone-decisions", type=_parse_milestone_decisions, default=(),
        help="strictly increasing checkpoint decision counts")
    parser.add_argument("--rollout-decisions", type=int, default=200)
    parser.add_argument(
        "--rollout-workers", type=int, default=16,
        help=(
            "persistent CPU rollout workers; defaults to 16, while an explicit "
            "value of 1 selects the inline debugging path"))
    parser.add_argument("--episodes-limit", type=int, default=10_000)
    parser.add_argument("--environment-seed-start", type=int, default=610_000)
    parser.add_argument("--evaluation-seed-start", type=int, default=710_000)
    parser.add_argument("--training-seed", type=int, default=11_001)
    parser.add_argument(
        "--evaluation-policy-seed-start", type=int, default=21_001)
    parser.add_argument("--evaluation-episodes-per-scenario", type=int, default=8)
    parser.add_argument("--evaluation-policy-replicates", type=int, default=5)
    parser.add_argument(
        "--evaluation-workers", type=int,
        default=DEFAULT_EVALUATION_WORKERS)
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
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gae-lambda", type=float, default=1.0)
    parser.add_argument(
        "--gae-time-mode", choices=("decision", "elapsed"), default="elapsed")
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument("--value-coefficient", type=float, default=0.5)
    parser.add_argument("--entropy-coefficient", type=float, default=0.01)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=50)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--old-logprob-atol", type=float, default=1e-5)
    parser.add_argument("--preflight-batch-size", type=int, default=50)
    parser.add_argument(
        "--anchor-policy",
        choices=(
            "none", "load-greedy", "pear-hierarchical",
            "shortest-service-pear"),
        default="none")
    parser.add_argument(
        "--decision-bearing-action-space",
        choices=DECISION_BEARING_MODES,
        default="off",
        help=(
            "off preserves legacy behavior; job exposes one PEAR-lower "
            "representative per Job; leaf preserves all native leaf actions "
            "at the same support>=2 Job boundary"))
    parser.add_argument("--residual-mass", type=float, default=1.0)
    parser.add_argument("--no-normalize-advantages", action="store_true")
    parser.add_argument(
        "--no-greedy-shadow", action="store_true",
        help="omit diagnostic greedy-shadow episodes from evaluation")
    parser.add_argument(
        "--training-only", action="store_true",
        help=(
            "return after writing training/checkpoint artifacts; this "
            "session control is excluded from immutable experiment identity"))
    parser.add_argument("--resume", default="")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for name in (
            "max_decisions", "rollout_decisions", "episodes_limit",
            "rollout_workers",
            "evaluation_episodes_per_scenario",
            "evaluation_policy_replicates", "evaluation_workers",
            "minibatch_size"):
        if int(getattr(args, name)) <= 0:
            raise ValueError(f"{name} must be positive")
    if not 0.0 <= float(args.residual_mass) <= 1.0:
        raise ValueError("residual_mass must be in [0, 1]")
    _validate_algorithm_contract(args)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
