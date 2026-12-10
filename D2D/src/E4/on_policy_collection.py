"""Checkpointable persistent workers for E4 on-policy rollout collection."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from typing import Any, Mapping, Sequence

import torch

from run_e4_validation import build_validation_dag

from .actor_critic import E4OnPolicyConfig, E4OnPolicyTrainer, make_policy_value_network
from .parallel_rollout import PersistentRolloutWorkers, merge_on_policy_rollouts
from .rl_features import E4FeatureContext


COLLECTION_FORMAT = "e4-on-policy-parallel-collection-v1"
WORKER_STATE_FORMAT = "e4-on-policy-rollout-worker-state-v1"
POLICY_SEED_STRIDE = 1_000_003
ENVIRONMENT_SEED_STRIDE = 1_000_000


@dataclass(frozen=True)
class ParallelCollectionResult:
    rollout: Any
    chunk_audits: tuple[dict[str, Any], ...]
    execution: dict[str, Any]
    worker_states: tuple[dict[str, Any], ...]
    episodes_completed: int
    active_worker_episodes: int


def rollout_quotas(total_decisions: int, worker_count: int) -> tuple[int, ...]:
    decisions = int(total_decisions)
    workers = int(worker_count)
    if workers <= 1:
        raise ValueError("parallel rollout collection requires at least two workers")
    if decisions < workers:
        raise ValueError("rollout decision budget must cover every worker")
    base, remainder = divmod(decisions, workers)
    quotas = tuple(base + int(slot < remainder) for slot in range(workers))
    if min(quotas) <= 0 or sum(quotas) != decisions:
        raise RuntimeError("parallel rollout quotas do not match the decision budget")
    return quotas


def worker_seed_plan(
        worker_count: int, *, training_seed: int,
        environment_seed_start: int) -> tuple[dict[str, int], ...]:
    workers = int(worker_count)
    if workers <= 1:
        raise ValueError("parallel rollout seed plan requires at least two workers")
    return tuple({
        "slot_id": slot,
        "policy_seed": (
            int(training_seed) + (slot + 1) * POLICY_SEED_STRIDE),
        "environment_seed_start": (
            int(environment_seed_start) + slot * ENVIRONMENT_SEED_STRIDE),
        "initial_episode_index": slot,
    } for slot in range(workers))


def _network_state_cpu(network: Any) -> dict[str, Any]:
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in network.state_dict().items()
    }


def _runtime_contract(payload: Mapping[str, Any]):
    import run_e4_on_policy_baseline as runner

    runtimes = runner._build_runtimes(
        tuple(payload["scenario_names"]),
        int(payload["warmup_slots"]),
        int(payload["measurement_slots"]),
        int(payload["drain_slots"]))
    features = E4FeatureContext.from_dags((build_validation_dag(),))
    return runner, runtimes, features


def _worker_snapshot(state: Mapping[str, Any]) -> dict[str, Any]:
    runner = state["runner"]
    active = runner._active_episode_payload(
        state["active_episode"], anchor_policy=state["anchor_policy"],
        decision_bearing_action_space=(
            state["decision_bearing_action_space"]))
    return {
        "format": WORKER_STATE_FORMAT,
        "slot_id": int(state["slot_id"]),
        "plan": dict(state["plan"]),
        "next_episode_index": int(state["next_episode_index"]),
        "episodes_completed": int(state["episodes_completed"]),
        "active_episode": active,
        "policy_generator_state": (
            state["trainer"].policy_generator.get_state().cpu().clone()),
        "round_count": int(state["round_count"]),
    }


def _validate_resume_state(
        snapshot: Mapping[str, Any], plan: Mapping[str, int]) -> None:
    if snapshot.get("format") != WORKER_STATE_FORMAT:
        raise ValueError("unsupported parallel rollout worker state")
    if int(snapshot.get("slot_id", -1)) != int(plan["slot_id"]):
        raise ValueError("parallel rollout worker slot changed on resume")
    if dict(snapshot.get("plan", {})) != dict(plan):
        raise ValueError("parallel rollout worker seed plan changed on resume")
    if min(
            int(snapshot.get("next_episode_index", -1)),
            int(snapshot.get("episodes_completed", -1)),
            int(snapshot.get("round_count", -1))) < 0:
        raise ValueError("parallel rollout worker counters are invalid")


def _worker_initializer(slot_id: int, payload: Mapping[str, Any]):
    runner, runtimes, features = _runtime_contract(payload)
    plan = dict(payload["plan"])
    if int(plan["slot_id"]) != int(slot_id):
        raise ValueError("parallel rollout initializer slot mismatch")
    config = E4OnPolicyConfig(**dict(payload["on_policy_config"]))
    trainer = E4OnPolicyTrainer(
        make_policy_value_network(
            str(payload["encoder"]), hidden_dim=int(payload["hidden_dim"])),
        config, seed=int(plan["policy_seed"]),
        checkpoint_context=dict(payload["checkpoint_context"]), device="cpu")
    trainer.network.load_state_dict(payload["network_state"], strict=True)
    snapshot = payload.get("worker_state")
    if snapshot is None:
        active = None
        next_episode_index = int(plan["initial_episode_index"])
        episodes_completed = 0
        round_count = 0
    else:
        _validate_resume_state(snapshot, plan)
        trainer.policy_generator.set_state(torch.as_tensor(
            snapshot["policy_generator_state"], dtype=torch.uint8, device="cpu"))
        active = runner._restore_active_episode(
            snapshot.get("active_episode"), runtimes,
            gamma_time=float(payload["gamma_time"]),
            violation_penalty=float(payload["violation_penalty"]),
            anchor_policy=str(payload["anchor_policy"]),
            decision_bearing_action_space=str(
                payload["decision_bearing_action_space"]))
        next_episode_index = int(snapshot["next_episode_index"])
        episodes_completed = int(snapshot["episodes_completed"])
        round_count = int(snapshot["round_count"])
        if runner._active_episode_payload(
                active, anchor_policy=str(payload["anchor_policy"]),
                decision_bearing_action_space=str(
                    payload["decision_bearing_action_space"])) != (
                snapshot.get("active_episode")):
            return None  # PATCH: cross-config eval skip active episode mismatch
    return {
        "slot_id": int(slot_id),
        "runner": runner,
        "trainer": trainer,
        "runtimes": runtimes,
        "features": features,
        "plan": plan,
        "active_episode": active,
        "next_episode_index": next_episode_index,
        "episodes_completed": episodes_completed,
        "round_count": round_count,
        "gamma_time": float(payload["gamma_time"]),
        "violation_penalty": float(payload["violation_penalty"]),
        "episodes_limit": int(payload["episodes_limit"]),
        "anchor_policy": str(payload["anchor_policy"]),
        "decision_bearing_action_space": str(
            payload["decision_bearing_action_space"]),
    }


def _worker_handler(state: dict[str, Any], command: str, payload: Any):
    if command != "COLLECT":
        raise ValueError(f"unsupported on-policy rollout command: {command}")
    state["trainer"].network.load_state_dict(
        payload["network_state"], strict=True)
    before_episode = int(state["next_episode_index"])
    collected = state["runner"]._collect_rollout(
        state["trainer"], state["features"],
        decision_budget=int(payload["decision_budget"]),
        active_episode=state["active_episode"],
        next_episode_index=state["next_episode_index"],
        runtimes=state["runtimes"],
        environment_seed_start=int(state["plan"]["environment_seed_start"]),
        gamma_time=state["gamma_time"],
        violation_penalty=state["violation_penalty"],
        episodes_limit=state["episodes_limit"],
        anchor_policy=state["anchor_policy"],
        decision_bearing_action_space=(
            state["decision_bearing_action_space"]))
    state["active_episode"] = collected.active_episode
    state["next_episode_index"] = int(collected.next_episode_index)
    state["episodes_completed"] += (
        int(collected.next_episode_index) - before_episode)
    state["round_count"] += 1
    return {
        "slot_id": int(state["slot_id"]),
        "round_id": int(payload["round_id"]),
        "rollout": collected.rollout,
        "chunk_audits": collected.chunk_audits,
        "worker_state": _worker_snapshot(state),
        "pid": os.getpid(),
    }


class ParallelOnPolicyCollector:
    """Persistent rollout pool with parent-owned exact worker snapshots."""

    def __init__(
            self, *, worker_count: int, trainer: E4OnPolicyTrainer,
            scenario_names: Sequence[str], warmup_slots: int,
            measurement_slots: int, drain_slots: int,
            training_seed: int, environment_seed_start: int,
            gamma_time: float, violation_penalty: float,
            episodes_limit: int, anchor_policy: str, encoder: str,
            hidden_dim: int, checkpoint_context: Mapping[str, Any],
            decision_bearing_action_space: str = "off",
            resume_states: Sequence[Mapping[str, Any]] = (),
            request_timeout_seconds: float = 1200.0) -> None:
        self.worker_count = int(worker_count)
        self.plan = worker_seed_plan(
            self.worker_count, training_seed=int(training_seed),
            environment_seed_start=int(environment_seed_start))
        restored = tuple(resume_states)
        if restored and len(restored) != self.worker_count:
            raise ValueError("resume requires one state per rollout worker")
        if restored:
            restored = tuple(sorted(
                (dict(item) for item in restored),
                key=lambda item: int(item["slot_id"])))
            for snapshot, plan in zip(restored, self.plan):
                _validate_resume_state(snapshot, plan)
        network_state = _network_state_cpu(trainer.network)
        payloads = tuple({
            "plan": plan,
            "scenario_names": tuple(str(name) for name in scenario_names),
            "warmup_slots": int(warmup_slots),
            "measurement_slots": int(measurement_slots),
            "drain_slots": int(drain_slots),
            "on_policy_config": asdict(trainer.config),
            "checkpoint_context": dict(checkpoint_context),
            "network_state": network_state,
            "gamma_time": float(gamma_time),
            "violation_penalty": float(violation_penalty),
            "episodes_limit": int(episodes_limit),
            "anchor_policy": str(anchor_policy),
            "decision_bearing_action_space": str(
                decision_bearing_action_space),
            "encoder": str(encoder),
            "hidden_dim": int(hidden_dim),
            "worker_state": (restored[slot] if restored else None),
        } for slot, plan in enumerate(self.plan))
        self.workers = PersistentRolloutWorkers(
            _worker_initializer, payloads, _worker_handler,
            request_timeout_seconds=float(request_timeout_seconds),
            worker_threads=1)
        self.worker_states = restored
        self.round_count = max(
            (int(item["round_count"]) for item in restored), default=0)

    def collect(
            self, trainer: E4OnPolicyTrainer,
            decision_budget: int) -> ParallelCollectionResult:
        quotas = rollout_quotas(decision_budget, self.worker_count)
        network_state = _network_state_cpu(trainer.network)
        responses = self.workers.request("COLLECT", tuple({
            "round_id": self.round_count,
            "decision_budget": quota,
            "network_state": network_state,
        } for quota in quotas))
        for slot, (response, expected) in enumerate(zip(responses, quotas)):
            if (int(response["slot_id"]) != slot
                    or int(response["round_id"]) != self.round_count):
                raise RuntimeError("parallel rollout response order changed")
            decisions = sum(
                int(chunk["audit"]["controllable_decisions"])
                for chunk in response["chunk_audits"])
            invalid = sum(
                int(chunk["audit"]["metrics"]["invalid_actions"])
                for chunk in response["chunk_audits"])
            if decisions != expected:
                raise RuntimeError("parallel rollout worker missed its quota")
            if invalid != 0:
                raise RuntimeError("parallel rollout worker attempted an invalid action")
        rollout = merge_on_policy_rollouts(tuple(
            response["rollout"] for response in responses))
        if len(rollout.states) != int(decision_budget):
            raise RuntimeError("parallel rollout merge missed the decision budget")
        self.worker_states = tuple(
            dict(response["worker_state"]) for response in responses)
        self.round_count += 1
        chunks = tuple({
            "worker_slot": slot,
            **dict(chunk),
        } for slot, response in enumerate(responses)
            for chunk in response["chunk_audits"])
        execution = {
            **self.workers.execution_payload(),
            "collection_format": COLLECTION_FORMAT,
            "round_id": self.round_count - 1,
            "decision_budget": int(decision_budget),
            "quota_by_worker": list(quotas),
        }
        return ParallelCollectionResult(
            rollout=rollout,
            chunk_audits=chunks,
            execution=execution,
            worker_states=self.worker_states,
            episodes_completed=sum(
                int(item["episodes_completed"]) for item in self.worker_states),
            active_worker_episodes=sum(
                int(item.get("active_episode") is not None)
                for item in self.worker_states),
        )

    def checkpoint_state(self) -> dict[str, Any]:
        if len(self.worker_states) != self.worker_count:
            raise RuntimeError("parallel collector has no complete worker snapshot")
        return {
            "format": COLLECTION_FORMAT,
            "worker_count": self.worker_count,
            "seed_plan": list(self.plan),
            "worker_states": list(self.worker_states),
            "execution": self.workers.execution_payload(),
        }

    def close(self, *, force: bool = False) -> None:
        self.workers.close(force=force)


__all__ = [
    "COLLECTION_FORMAT",
    "ENVIRONMENT_SEED_STRIDE",
    "POLICY_SEED_STRIDE",
    "ParallelCollectionResult",
    "ParallelOnPolicyCollector",
    "WORKER_STATE_FORMAT",
    "rollout_quotas",
    "worker_seed_plan",
]
