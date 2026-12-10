"""Identity-safe SMDP adapter for reinforcement-learning policies on E4."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import json
import math
from typing import Any, Mapping, Optional
import weakref

from .model import (
    AccountingSnapshot,
    E4Environment,
    E4StateView,
    OperationDecision,
    PlacementDecision,
)


RL_ADAPTER_FORMAT = "e4-rl-adapter-v2"


class RLContractError(RuntimeError):
    """Raised before mutation when an RL observation or action is invalid."""


class RLStage(str, Enum):
    PLACEMENT = "placement"
    OPERATION = "operation"
    ADVANCE = "advance"
    CLOSED = "closed"


@dataclass(frozen=True)
class EpisodeLoadContext:
    """Policy-visible, episode-static load inputs with no future tape data."""

    lambda_i: tuple[float, ...]
    lambda_ref: float
    eta: float

    def __post_init__(self) -> None:
        rates = tuple(float(value) for value in self.lambda_i)
        reference = float(self.lambda_ref)
        eta = float(self.eta)
        if not rates or any(not math.isfinite(value) or value < 0.0 for value in rates):
            raise ValueError("lambda_i must contain finite non-negative rates")
        if not math.isfinite(reference) or reference <= 0.0:
            raise ValueError("lambda_ref must be finite and positive")
        if not math.isfinite(eta) or eta < 0.0:
            raise ValueError("eta must be finite and non-negative")
        expected = sum(rates) / reference
        if not math.isclose(eta, expected, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError("eta must equal sum(lambda_i) / lambda_ref")
        object.__setattr__(self, "lambda_i", rates)
        object.__setattr__(self, "lambda_ref", reference)
        object.__setattr__(self, "eta", eta)

    @property
    def lambda_total(self) -> float:
        return sum(self.lambda_i)

    def to_dict(self) -> dict[str, Any]:
        return {
            "lambda_i": list(self.lambda_i),
            "lambda_total": self.lambda_total,
            "lambda_ref": self.lambda_ref,
            "eta": self.eta,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "EpisodeLoadContext":
        return cls(
            lambda_i=tuple(float(item) for item in value["lambda_i"]),
            lambda_ref=float(value["lambda_ref"]),
            eta=float(value["eta"]),
        )


@dataclass(frozen=True)
class RLCandidate:
    """One exact candidate. Structural keys are never model features."""

    stable_key: tuple[Any, ...]
    exact_decision: Optional[PlacementDecision | OperationDecision]
    forced: bool
    actor_loss_mask: bool
    job_group: int
    operation_group: int


@dataclass(frozen=True)
class RLObservation:
    """One immutable policy observation and its epoch-local legal support."""

    view: E4StateView
    stage: RLStage
    candidates: tuple[RLCandidate, ...]
    candidate_digest: str
    state_digest: str
    load: EpisodeLoadContext

    @property
    def epoch(self) -> int:
        return self.view.epoch

    @property
    def controllable(self) -> bool:
        return self.stage in {RLStage.PLACEMENT, RLStage.OPERATION}

    @property
    def closed(self) -> bool:
        return self.stage == RLStage.CLOSED


@dataclass(frozen=True)
class RLEventDelta:
    offered: int = 0
    admitted: int = 0
    rejected: int = 0
    completed: int = 0
    violated: int = 0
    pending: int = 0
    energy: tuple[float, ...] = ()

    def __add__(self, other: "RLEventDelta") -> "RLEventDelta":
        if self.energy and other.energy and len(self.energy) != len(other.energy):
            raise ValueError("energy delta dimensions differ")
        if self.energy and other.energy:
            energy = tuple(a + b for a, b in zip(self.energy, other.energy))
        else:
            energy = self.energy or other.energy
        return RLEventDelta(
            offered=self.offered + other.offered,
            admitted=self.admitted + other.admitted,
            rejected=self.rejected + other.rejected,
            completed=self.completed + other.completed,
            violated=self.violated + other.violated,
            pending=self.pending + other.pending,
            energy=energy,
        )


@dataclass(frozen=True)
class RLTransition:
    """One primitive or decision-boundary E4 SMDP transition.

    ``discount`` is the sole bootstrap contract.  A closeout with pending Jobs
    is marked truncated for accounting, but has zero discount because the
    finite-horizon objective does not value work after the declared closeout.
    """

    observation: RLObservation
    action_index: int
    action_key: tuple[Any, ...]
    reward: float
    next_observation: RLObservation
    delta_t: int
    discount: float
    terminated: bool
    truncated: bool
    actor_loss_mask: bool
    events: RLEventDelta


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("ascii")


def _semantic_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _decision_payload(candidate: RLCandidate) -> dict[str, Any]:
    decision = candidate.exact_decision
    if isinstance(decision, PlacementDecision):
        exact = {
            "kind": "placement",
            "epoch": decision.epoch,
            "job_id": decision.job_id,
            "arrival_sequence": decision.arrival_sequence,
            "origin_device": decision.origin_device,
            "execution_device": decision.execution_device,
            "absolute_deadline": decision.absolute_deadline,
        }
    elif isinstance(decision, OperationDecision):
        exact = {
            "kind": "operation",
            "epoch": decision.epoch,
            "job_id": decision.job_id,
            "arrival_sequence": decision.arrival_sequence,
            "operation_id": decision.operation_id,
            "resource_id": decision.resource_id,
            "execution_device": decision.execution_device,
            "absolute_deadline": decision.absolute_deadline,
            "busy_slots": decision.busy_slots,
            "memory_demand": decision.memory_demand,
        }
    else:
        exact = {"kind": "advance", "target_time": candidate.stable_key[-1]}
    return {
        "stable_key": list(candidate.stable_key),
        "forced": candidate.forced,
        "actor_loss_mask": candidate.actor_loss_mask,
        "job_group": candidate.job_group,
        "operation_group": candidate.operation_group,
        "exact": exact,
    }


def candidate_support_digest(
        stage: RLStage, epoch: int,
        candidates: tuple[RLCandidate, ...]) -> str:
    """Authenticate one ordered, epoch-local exact candidate support."""

    stage = RLStage(stage)
    candidates = tuple(candidates)
    return hashlib.sha256(_canonical_bytes({
        "format": RL_ADAPTER_FORMAT,
        "stage": stage.value,
        "epoch": int(epoch),
        "candidates": [_decision_payload(candidate) for candidate in candidates],
    })).hexdigest()


def _accounting_delta(
        before: AccountingSnapshot, after: AccountingSnapshot,
        energy_before: tuple[float, ...],
        energy_after: tuple[float, ...]) -> RLEventDelta:
    if len(energy_before) != len(energy_after):
        raise RLContractError("energy vector dimension changed during a transition")
    delta = RLEventDelta(
        offered=after.offered - before.offered,
        admitted=after.admitted - before.admitted,
        rejected=after.rejected - before.rejected,
        completed=after.completed - before.completed,
        violated=after.violated - before.violated,
        pending=after.pending - before.pending,
        energy=tuple(after_value - before_value for before_value, after_value in zip(
            energy_before, energy_after)),
    )
    for name in ("offered", "admitted", "rejected", "completed", "violated"):
        if getattr(delta, name) < 0:
            raise RLContractError(f"cumulative accounting counter decreased: {name}")
    return delta


class E4RLAdapter:
    """Expose exact E4 decisions through one versioned SMDP contract.

    ``step`` exposes a forced one-slot advance only when no scheduler decision
    is legal. ``step_to_decision`` folds those forced advances into the prior
    controllable action, so learning algorithms never receive a strategic wait.
    """

    def __init__(
            self, env: E4Environment, load: EpisodeLoadContext, *,
            arrival_horizon: int, closeout_horizon: int,
            gamma_time: float = 0.999, violation_penalty: float = 1.0,
            max_forced_advances: int = 1_000_000) -> None:
        self.env = env
        self.load = load
        self.arrival_horizon = int(arrival_horizon)
        self.closeout_horizon = int(closeout_horizon)
        self.gamma_time = float(gamma_time)
        self.violation_penalty = float(violation_penalty)
        self.max_forced_advances = int(max_forced_advances)
        if len(load.lambda_i) != env.config.n_devices:
            raise ValueError("lambda_i must have one entry per E4 device")
        if self.arrival_horizon < 0:
            raise ValueError("arrival_horizon must be non-negative")
        if self.closeout_horizon < self.arrival_horizon:
            raise ValueError("closeout_horizon must not precede arrival_horizon")
        if env.tape is not None and env.tape.horizon != self.arrival_horizon:
            raise ValueError("arrival_horizon must equal the E4 tape horizon")
        if env.tape is not None and any(
                not math.isclose(expected, actual, rel_tol=1e-12, abs_tol=1e-15)
                for expected, actual in zip(load.lambda_i, env.tape.lambdas)):
            raise ValueError("lambda_i must match the E4 arrival tape rates")
        if not 0.0 <= self.gamma_time <= 1.0:
            raise ValueError("gamma_time must be in [0, 1]")
        if not math.isfinite(self.violation_penalty) or self.violation_penalty < 0.0:
            raise ValueError("violation_penalty must be finite and non-negative")
        if self.max_forced_advances <= 0:
            raise ValueError("max_forced_advances must be positive")
        if env.time > self.closeout_horizon:
            raise ValueError("environment already passed closeout_horizon")
        self._issued_observations: weakref.WeakValueDictionary[
            int, RLObservation] = weakref.WeakValueDictionary()

    def _candidates(self) -> tuple[RLStage, tuple[RLCandidate, ...]]:
        if self.env.closed:
            return RLStage.CLOSED, ()
        placements = tuple(sorted(
            self.env.legal_placements(),
            key=lambda item: (item.arrival_sequence, item.execution_device),
        ))
        if placements:
            sequence_to_group = {
                sequence: index for index, sequence in enumerate(sorted({
                    item.arrival_sequence for item in placements}))
            }
            candidates = tuple(RLCandidate(
                stable_key=(
                    "placement", item.arrival_sequence, item.execution_device),
                exact_decision=item, forced=False, actor_loss_mask=True,
                job_group=sequence_to_group[item.arrival_sequence],
                operation_group=-1,
            ) for item in placements)
            return RLStage.PLACEMENT, candidates

        operations = tuple(sorted(
            self.env.legal_operations(),
            key=lambda item: (
                item.arrival_sequence, item.operation_id,
                item.execution_device, item.resource_id),
        ))
        if operations:
            sequences = sorted({item.arrival_sequence for item in operations})
            sequence_to_group = {value: index for index, value in enumerate(sequences)}
            operation_keys = sorted({
                (item.arrival_sequence, item.operation_id) for item in operations})
            operation_to_group = {
                value: index for index, value in enumerate(operation_keys)}
            candidates = tuple(RLCandidate(
                stable_key=(
                    "operation", item.arrival_sequence, item.operation_id,
                    item.execution_device, item.resource_id),
                exact_decision=item, forced=False, actor_loss_mask=True,
                job_group=sequence_to_group[item.arrival_sequence],
                operation_group=operation_to_group[
                    (item.arrival_sequence, item.operation_id)],
            ) for item in operations)
            return RLStage.OPERATION, candidates

        if self.env.time < self.closeout_horizon:
            target = self.env.time + 1
            return RLStage.ADVANCE, (RLCandidate(
                stable_key=("advance", target), exact_decision=None,
                forced=True, actor_loss_mask=False,
                job_group=-1, operation_group=-1,
            ),)
        return RLStage.CLOSED, ()

    def observe(self) -> RLObservation:
        """Return a read-only observation without advancing or mutating E4."""
        stage, candidates = self._candidates()
        view = self.env.view()
        state_digest = _semantic_sha256({
            "format": RL_ADAPTER_FORMAT,
            "load": self.load.to_dict(),
            "environment": self.env.snapshot(),
        })
        observation = RLObservation(
            view=view, stage=stage, candidates=candidates,
            candidate_digest=candidate_support_digest(
                stage, view.epoch, candidates),
            state_digest=state_digest,
            load=self.load,
        )
        self._issued_observations[id(observation)] = observation
        return observation

    def reset(self) -> RLObservation:
        """Open the current boundary and return its exact candidate support."""
        if self.env.closed:
            raise RLContractError("cannot reset an adapter over a closed environment")
        self.env.advance_to(
            self.env.time,
            accept_offers_at_target=(self.env.time < self.closeout_horizon),
        )
        if self.env.time == self.closeout_horizon:
            self.env.close_horizon(self.closeout_horizon)
        return self.observe()

    def _validate_observation(self, observation: RLObservation) -> None:
        if not isinstance(observation, RLObservation):
            raise RLContractError("step requires an RLObservation")
        try:
            supplied_digest = candidate_support_digest(
                observation.stage,
                observation.epoch,
                observation.candidates,
            )
        except (AttributeError, IndexError, TypeError, ValueError) as exc:
            raise RLContractError(
                "observation candidate support is malformed"
            ) from exc
        if supplied_digest != observation.candidate_digest:
            raise RLContractError(
                "observation candidate digest does not authenticate its support"
            )

        current = self.observe()
        if observation.epoch != current.epoch:
            raise RLContractError("observation epoch is stale")
        if observation.stage != current.stage:
            raise RLContractError("observation stage is stale")
        if observation.candidates != current.candidates:
            raise RLContractError("observation exact candidate support is stale")
        if observation.view != current.view:
            raise RLContractError("observation state is stale (view mismatch)")
        if observation.load != current.load:
            raise RLContractError("observation load context is stale")
        if observation.candidate_digest != current.candidate_digest:
            raise RLContractError("observation candidate support is stale")
        if observation.state_digest != current.state_digest:
            raise RLContractError("observation environment state is stale")

    def _step(
            self, observation: RLObservation, action_index: int, *,
            trusted_observation: bool) -> RLTransition:
        if trusted_observation:
            if self._issued_observations.get(id(observation)) is not observation:
                raise RLContractError(
                    "trusted observation was not issued by this adapter")
            if (observation.epoch != self.env.epoch
                    or observation.view.time != self.env.time):
                raise RLContractError("trusted observation is stale")
        else:
            self._validate_observation(observation)
        index = int(action_index)
        if not 0 <= index < len(observation.candidates):
            raise RLContractError("action index is outside the legal candidate support")
        if observation.closed:
            raise RLContractError("closed observations have no executable actions")
        candidate = observation.candidates[index]
        before_time = self.env.time
        before_accounting = self.env.accounting()
        before_energy = self.env.metrics().spent_energy

        if candidate.forced:
            if observation.stage != RLStage.ADVANCE or len(observation.candidates) != 1:
                raise RLContractError("forced advance support is malformed")
            if self.env.legal_placements() or self.env.legal_operations():
                raise RLContractError("advance is forbidden while a scheduler action is legal")
            target = before_time + 1
            if target >= self.closeout_horizon:
                self.env.close_horizon(self.closeout_horizon)
            else:
                self.env.advance_to(
                    target,
                    accept_offers_at_target=(target < self.closeout_horizon),
                )
        else:
            if candidate.exact_decision is None:
                raise RLContractError("controllable candidate lacks an exact E4 decision")
            self.env.apply(candidate.exact_decision)

        after_accounting = self.env.accounting()
        after_energy = self.env.metrics().spent_energy
        events = _accounting_delta(
            before_accounting, after_accounting, before_energy, after_energy)
        reward = (
            float(events.completed)
            - self.violation_penalty * float(events.violated))
        next_observation = self.observe()
        delta_t = self.env.time - before_time
        if delta_t < 0:
            raise RLContractError("environment time moved backwards")
        closed = self.env.closed
        truncated = bool(closed and after_accounting.pending)
        terminated = bool(closed and not truncated)
        discount = 0.0 if closed else self.gamma_time ** delta_t
        return RLTransition(
            observation=observation, action_index=index,
            action_key=candidate.stable_key, reward=reward,
            next_observation=next_observation, delta_t=delta_t,
            discount=discount, terminated=terminated, truncated=truncated,
            actor_loss_mask=candidate.actor_loss_mask, events=events,
        )

    def step(self, observation: RLObservation, action_index: int) -> RLTransition:
        """Apply one exact candidate or one forced no-action boundary advance."""
        return self._step(
            observation, action_index, trusted_observation=False)

    def _step_to_decision(
            self, observation: RLObservation, action_index: int, *,
            trusted_observation: bool) -> RLTransition:
        if not observation.controllable:
            raise RLContractError("step_to_decision requires a controllable observation")
        first = self._step(
            observation, action_index,
            trusted_observation=trusted_observation)
        reward = first.reward
        elapsed = first.delta_t
        continuation_discount = first.discount
        events = first.events
        current = first
        forced = 0
        while current.next_observation.stage == RLStage.ADVANCE:
            if forced >= self.max_forced_advances:
                raise RLContractError("forced advance limit exceeded")
            advanced = self._step(
                current.next_observation, 0,
                trusted_observation=trusted_observation)
            reward += continuation_discount * advanced.reward
            elapsed += advanced.delta_t
            events = events + advanced.events
            continuation_discount *= advanced.discount
            current = advanced
            forced += 1
        closed = current.terminated or current.truncated
        expected_discount = 0.0 if closed else self.gamma_time ** elapsed
        if not math.isclose(
                continuation_discount, expected_discount,
                rel_tol=1e-12, abs_tol=1e-15):
            raise RLContractError("folded SMDP discount is inconsistent")
        return RLTransition(
            observation=observation, action_index=int(action_index),
            action_key=first.action_key, reward=reward,
            next_observation=current.next_observation, delta_t=elapsed,
            discount=expected_discount,
            terminated=current.terminated, truncated=current.truncated,
            actor_loss_mask=True, events=events,
        )

    def step_to_decision(
            self, observation: RLObservation,
            action_index: int) -> RLTransition:
        """Fold forced advances into one controllable decision transition."""
        return self._step_to_decision(
            observation, action_index, trusted_observation=False)

    def step_to_decision_trusted(
            self, observation: RLObservation,
            action_index: int) -> RLTransition:
        """Step an observation just emitted by this adapter without rehashing it.

        This is an execution-only fast path for deterministic oracle rollouts.
        Callers must not retain observations across any external environment
        mutation.  The default public stepping path retains full validation.
        """
        return self._step_to_decision(
            observation, action_index, trusted_observation=True)

    def advance_to_decision(self) -> tuple[RLObservation, RLEventDelta]:
        """Consume only forced advances, typically before the first decision."""
        observation = self.observe()
        events = RLEventDelta(energy=tuple(0.0 for _ in self.env.battery))
        forced = 0
        while observation.stage == RLStage.ADVANCE:
            if forced >= self.max_forced_advances:
                raise RLContractError("forced advance limit exceeded")
            transition = self.step(observation, 0)
            events = events + transition.events
            observation = transition.next_observation
            forced += 1
        if events.completed or events.violated:
            raise RLContractError(
                "terminal reward occurred before the first controllable action")
        return observation, events

    def state_dict(self) -> dict[str, Any]:
        environment = self.env.snapshot()
        observation = self.observe()
        return {
            "format": RL_ADAPTER_FORMAT,
            "load": self.load.to_dict(),
            "arrival_horizon": self.arrival_horizon,
            "closeout_horizon": self.closeout_horizon,
            "gamma_time": self.gamma_time,
            "violation_penalty": self.violation_penalty,
            "max_forced_advances": self.max_forced_advances,
            "environment": environment,
            "environment_snapshot_sha256": _semantic_sha256(environment),
            "candidate_digest": observation.candidate_digest,
            "state_digest": observation.state_digest,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> RLObservation:
        if state.get("format") != RL_ADAPTER_FORMAT:
            raise ValueError("unsupported E4 RL adapter checkpoint format")
        expected = {
            "load": self.load.to_dict(),
            "arrival_horizon": self.arrival_horizon,
            "closeout_horizon": self.closeout_horizon,
            "gamma_time": self.gamma_time,
            "violation_penalty": self.violation_penalty,
            "max_forced_advances": self.max_forced_advances,
        }
        actual = {key: state[key] for key in expected}
        if actual != expected:
            raise ValueError("adapter checkpoint contract does not match this adapter")
        environment = state["environment"]
        if _semantic_sha256(environment) != state.get("environment_snapshot_sha256"):
            raise RLContractError("adapter checkpoint environment snapshot hash differs")
        rollback = self.env.snapshot()
        try:
            self.env.restore(environment)
            observation = self.observe()
            if observation.candidate_digest != state.get("candidate_digest"):
                raise RLContractError("restored candidate support digest differs")
            if observation.state_digest != state.get("state_digest"):
                raise RLContractError("restored environment state digest differs")
        except Exception:
            self.env.restore(rollback)
            raise
        return observation


__all__ = [
    "E4RLAdapter",
    "EpisodeLoadContext",
    "RLCandidate",
    "RLContractError",
    "RLEventDelta",
    "RLObservation",
    "RLStage",
    "RLTransition",
    "RL_ADAPTER_FORMAT",
    "candidate_support_digest",
]
