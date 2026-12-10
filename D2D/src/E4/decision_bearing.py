"""Decision-bearing Job-level SMDP adapter for PEAR-constrained RL.

The native E4 adapter exposes every exact legal action.  The paper protocol
requires a higher-level invocation boundary: the learner is called only when
at least two legal Jobs have a PEAR-lower representative.  Singleton Job
states and no-action advances are folded into the preceding transition and
are accounted as deterministic forced segments.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from typing import Any, Mapping

from .g3_headroom import resolve_job_support
from .decision_budget import (
    EnvironmentBudgetExceeded,
    EnvironmentDecisionBudget,
)
from .rl_adapter import (
    E4RLAdapter,
    RLEventDelta,
    RLCandidate,
    RLContractError,
    RLObservation,
    RLStage,
    RLTransition,
    candidate_support_digest,
)


DECISION_BEARING_FORMAT = "e4-decision-bearing-smdp-v2"
DECISION_BEARING_OBSERVATION_FORMAT = "e4-decision-bearing-observation-v2"
DECISION_BEARING_ACTION_SPACES = ("job", "leaf")


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("ascii")


def _semantic_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _validate_sha256(name: str, value: Any) -> str:
    digest = str(value)
    if len(digest) != 64 or digest.lower() != digest:
        raise ValueError(f"{name} must be a lowercase SHA256")
    try:
        int(digest, 16)
    except ValueError as exc:
        raise ValueError(f"{name} must be a lowercase SHA256") from exc
    return digest


class DecisionBearingAdapter:
    """Wrap :class:`E4RLAdapter` with Job-level decision-bearing boundaries."""

    format = DECISION_BEARING_FORMAT
    exclude_reset_prefix_from_metrics = False

    def __init__(
            self, base: E4RLAdapter, *, action_space: str = "job",
            environment_budget: EnvironmentDecisionBudget | None = None,
            ) -> None:
        action_space = str(action_space)
        if action_space not in DECISION_BEARING_ACTION_SPACES:
            raise ValueError(
                "decision-bearing action_space must be job or leaf")
        self.base = base
        self.action_space = action_space
        self.env = base.env
        self.load = base.load
        self.gamma_time = base.gamma_time
        self.violation_penalty = base.violation_penalty
        self.max_forced_advances = base.max_forced_advances
        self._coverage = Counter()
        self._support_histogram: Counter[str] = Counter()
        self._invocation_support_histogram: Counter[str] = Counter()
        self._episode_start_prefix_events = RLEventDelta(
            energy=tuple(0.0 for _ in base.env.battery))
        self._current_base_observation: RLObservation | None = None
        self._current_observation: RLObservation | None = None
        self._environment_budget = environment_budget

    def __getattr__(self, name: str) -> Any:
        return getattr(self.base, name)

    @property
    def environment_budget(self) -> EnvironmentDecisionBudget | None:
        """Return the optional hard environment-decision ledger."""

        return self._environment_budget

    def attach_environment_budget(
            self, budget: EnvironmentDecisionBudget | None) -> None:
        """Attach a ledger; ``None`` preserves the legacy uncapped behavior."""

        self._environment_budget = budget

    def environment_budget_snapshot(self) -> dict[str, Any] | None:
        budget = self._environment_budget
        return None if budget is None else budget.snapshot()

    def _runtime_snapshot(self) -> dict[str, Any]:
        """Capture adapter state without invoking wrapped-observation logic."""

        return {
            "base_adapter": self.base.state_dict(),
            "coverage": self._coverage.copy(),
            "support_histogram": self._support_histogram.copy(),
            "invocation_support_histogram": (
                self._invocation_support_histogram.copy()),
            "episode_start_prefix_events": self._episode_start_prefix_events,
            "current_base_observation": self._current_base_observation,
            "current_observation": self._current_observation,
        }

    def _rollback_budgeted_call(
            self, snapshot: Mapping[str, Any], budget_state: Mapping[str, Any],
            *, reason: str) -> None:
        self._restore_runtime_snapshot(snapshot)
        budget = self._environment_budget
        if budget is None:
            raise RuntimeError("budgeted rollback lost its environment ledger")
        budget.restore(budget_state)
        budget.stop(reason)

    def _restore_runtime_snapshot(self, snapshot: Mapping[str, Any]) -> None:
        self.base.load_state_dict(snapshot["base_adapter"])
        self._coverage = snapshot["coverage"].copy()
        self._support_histogram = snapshot["support_histogram"].copy()
        self._invocation_support_histogram = (
            snapshot["invocation_support_histogram"].copy())
        self._episode_start_prefix_events = snapshot[
            "episode_start_prefix_events"]
        self._current_base_observation = snapshot["current_base_observation"]
        self._current_observation = snapshot["current_observation"]

    def _budgeted_call(self, operation, *, phase: str):
        """Execute a prefix/macro atomically against the optional ledger."""

        budget = self._environment_budget
        if budget is None:
            return operation()
        if (budget.stop_reason is not None
                and budget.stop_reason != "ceiling_reached"):
            raise EnvironmentBudgetExceeded(
                ceiling=budget.ceiling, consumed=budget.consumed, cost=0)
        if budget.stop_reason == "ceiling_reached":
            raise EnvironmentBudgetExceeded(
                ceiling=budget.ceiling, consumed=budget.consumed, cost=0)
        runtime = self._runtime_snapshot()
        budget_state = budget.snapshot()
        before = self.action_accounting()
        try:
            result = operation()
            after = self.action_accounting()
            cost = int(after["environment_decisions"] - before[
                "environment_decisions"])
            if cost < 0:
                raise RLContractError(
                    "decision-bearing environment action count decreased")
            if not budget.can_commit(cost):
                raise EnvironmentBudgetExceeded(
                    ceiling=budget.ceiling,
                    consumed=budget.consumed,
                    cost=cost)
            budget.commit(cost)
            return result
        except EnvironmentBudgetExceeded as exc:
            self._rollback_budgeted_call(
                runtime, budget_state,
                reason=(
                "prefix_would_overshoot"
                if phase == "prefix" else "macro_would_overshoot"))
            raise EnvironmentBudgetExceeded(
                ceiling=budget.ceiling,
                consumed=budget.consumed,
                cost=exc.cost) from exc
        except Exception:
            self._restore_runtime_snapshot(runtime)
            budget.restore(budget_state)
            raise

    @staticmethod
    def _bucket(size: int) -> str:
        if size <= 0:
            return "0"
        if size == 1:
            return "1"
        return "2+"

    def _job_support(self, observation: RLObservation):
        if observation.stage not in {RLStage.PLACEMENT, RLStage.OPERATION}:
            return None
        support = resolve_job_support(self.base, observation)
        size = len(support.indices)
        self._support_histogram[self._bucket(size)] += 1
        return support

    @staticmethod
    def _event_delta(before: Any, after: Any,
                     energy_before: tuple[float, ...],
                     energy_after: tuple[float, ...]) -> RLEventDelta:
        if len(energy_before) != len(energy_after):
            raise RLContractError("energy vector dimension changed in prefix")
        return RLEventDelta(
            offered=after.offered - before.offered,
            admitted=after.admitted - before.admitted,
            rejected=after.rejected - before.rejected,
            completed=after.completed - before.completed,
            violated=after.violated - before.violated,
            pending=after.pending - before.pending,
            energy=tuple(
                end - start for start, end in zip(energy_before, energy_after)),
        )

    def _wrapped_observation(
            self, observation: RLObservation, *,
            support: Any | None = None) -> RLObservation:
        if observation.stage in {RLStage.PLACEMENT, RLStage.OPERATION}:
            support = support or self._job_support(observation)
            if support is None or len(support.indices) < 2:
                raise RLContractError(
                    "decision-bearing observation requires at least two Jobs")
            if self.action_space == "job":
                # The base adapter's operation groups index every exact
                # operation. A Job-level support retains one representative
                # per Job, so re-index the retained operations densely.
                operation_group_by_index = {
                    index: position
                    for position, index in enumerate(support.indices)
                }
                candidates = tuple(
                    RLCandidate(
                        stable_key=observation.candidates[index].stable_key,
                        exact_decision=(
                            observation.candidates[index].exact_decision),
                        forced=False,
                        actor_loss_mask=True,
                        job_group=position,
                        operation_group=(
                            -1 if observation.stage == RLStage.PLACEMENT
                            else operation_group_by_index[index]),
                    )
                    for position, index in enumerate(support.indices))
                representative_indices = list(support.indices)
            else:
                candidates = observation.candidates
                representative_indices = list(range(len(candidates)))
            digest = candidate_support_digest(
                observation.stage, observation.epoch, candidates)
            state_digest = _semantic_sha256({
                "format": DECISION_BEARING_OBSERVATION_FORMAT,
                "action_space": self.action_space,
                "base_state_digest": observation.state_digest,
                "base_candidate_digest": observation.candidate_digest,
                "representative_indices": representative_indices,
                "support_digest": support.digest,
                "stage": observation.stage.value,
            })
            wrapped = RLObservation(
                view=observation.view,
                stage=observation.stage,
                candidates=candidates,
                candidate_digest=digest,
                state_digest=state_digest,
                load=observation.load,
            )
        elif observation.stage == RLStage.CLOSED:
            wrapped = RLObservation(
                view=observation.view,
                stage=observation.stage,
                candidates=(),
                candidate_digest=candidate_support_digest(
                    observation.stage, observation.epoch, ()),
                state_digest=_semantic_sha256({
                    "format": DECISION_BEARING_OBSERVATION_FORMAT,
                    "action_space": self.action_space,
                    "base_state_digest": observation.state_digest,
                    "base_candidate_digest": observation.candidate_digest,
                    "stage": observation.stage.value,
                }),
                load=observation.load,
            )
        else:
            raise RLContractError(
                "decision-bearing adapter must not expose an ADVANCE state")
        self._current_base_observation = observation
        self._current_observation = wrapped
        return wrapped

    def _validate_current(self, observation: RLObservation) -> RLObservation:
        current_base = self.base.observe()
        support = self._job_support(current_base)
        current = self._wrapped_observation(current_base, support=support)
        if observation != current:
            raise RLContractError("decision-bearing observation is stale")
        return current_base

    def _forced_step(
            self, observation: RLObservation, *, phase: str) -> RLTransition:
        if observation.stage == RLStage.ADVANCE:
            transition = self.base.step(observation, 0)
            environment_decisions = 1
            forced_advances = 1
        elif observation.stage in {RLStage.PLACEMENT, RLStage.OPERATION}:
            support = self._job_support(observation)
            if support is None or len(support.indices) >= 2:
                raise RLContractError("forced step reached a decision-bearing state")
            action = int(support.anchor_action)
            transition = self.base.step_to_decision_trusted(observation, action)
            environment_decisions = 1 + int(transition.delta_t)
            forced_advances = int(transition.delta_t)
            stage = observation.stage.value
            self._coverage["forced_singleton_action_count"] += 1
            self._coverage[f"{phase}_forced_singleton_action_count"] += 1
            self._coverage[f"forced_singleton_{stage}_action_count"] += 1
        else:
            raise RLContractError("cannot force a closed observation")
        self._coverage["forced_action_count"] += 1
        self._coverage[f"{phase}_forced_action_count"] += 1
        self._coverage["forced_advance_count"] += forced_advances
        self._coverage[f"{phase}_forced_advance_count"] += forced_advances
        self._coverage["environment_decision_count"] += environment_decisions
        self._coverage[
            f"{phase}_environment_decision_count"] += environment_decisions
        self._coverage["forced_time_slots"] += int(transition.delta_t)
        self._coverage[f"{phase}_forced_time_slots"] += int(transition.delta_t)
        return transition

    def _fold_prefix(self, observation: RLObservation) -> RLObservation:
        current = observation
        while current.stage == RLStage.ADVANCE:
            current = self._forced_step(current, phase="episode_start").next_observation
        while current.stage in {RLStage.PLACEMENT, RLStage.OPERATION}:
            support = self._job_support(current)
            if support is not None and len(support.indices) >= 2:
                return self._wrapped_observation(current, support=support)
            current = self._forced_step(current, phase="episode_start").next_observation
        return self._wrapped_observation(current)

    def _reset_unbudgeted(self) -> RLObservation:
        self._coverage["episode_count"] += 1
        self._coverage["episode_start_prefix_count"] += 1
        before_accounting = self.base.env.accounting()
        before_energy = self.base.env.metrics().spent_energy
        current = self.base.reset()
        observation = self._fold_prefix(current)
        after_accounting = self.base.env.accounting()
        after_energy = self.base.env.metrics().spent_energy
        prefix_events = self._event_delta(
            before_accounting, after_accounting, before_energy, after_energy)
        self._episode_start_prefix_events = prefix_events
        for name in (
                "offered", "admitted", "rejected", "completed", "violated",
                "pending"):
            self._coverage[f"episode_start_prefix_{name}"] = int(
                getattr(prefix_events, name))
        return observation

    def reset(self) -> RLObservation:
        """Reset and fold the prefix as one atomic budget transaction."""

        return self._budgeted_call(self._reset_unbudgeted, phase="prefix")

    def observe(self) -> RLObservation:
        current = self.base.observe()
        if current.stage == RLStage.ADVANCE:
            raise RLContractError("observe cannot expose an ADVANCE state")
        support = self._job_support(current)
        if current.stage in {RLStage.PLACEMENT, RLStage.OPERATION}:
            if support is None or len(support.indices) < 2:
                raise RLContractError("observe reached an unforced singleton state")
        return self._wrapped_observation(current, support=support)

    def advance_to_decision(self):
        raise RLContractError(
            "decision-bearing adapter consumes forced segments in reset/step")

    def _step_to_boundary(
            self, first_observation: RLObservation, action_index: int,
            *, trusted: bool) -> RLTransition:
        if first_observation.stage not in {RLStage.PLACEMENT, RLStage.OPERATION}:
            raise RLContractError("learned action requires a decision-bearing state")
        current_base = self._validate_current(first_observation)
        support = self._job_support(current_base)
        if support is None or len(support.indices) < 2:
            raise RLContractError("learned action was invoked outside support>=2")
        self._support_histogram["invocation"] += 1
        self._support_histogram[f"invocation_{self._bucket(len(support.indices))}"] += 1
        self._invocation_support_histogram[str(len(support.indices))] += 1
        index = int(action_index)
        if self.action_space == "job":
            if not 0 <= index < len(support.indices):
                raise RLContractError("Job-level action index is outside support")
            base_index = int(support.indices[index])
        else:
            if not 0 <= index < len(current_base.candidates):
                raise RLContractError("leaf action index is outside native support")
            base_index = index
        if base_index != int(support.anchor_action):
            self._coverage["anchor_override_count"] += 1
        first = self.base.step_to_decision_trusted(current_base, base_index)
        self._coverage["environment_decision_count"] += 1 + int(first.delta_t)
        self._coverage["policy_environment_decision_count"] += 1
        self._coverage["forced_advance_count"] += int(first.delta_t)
        self._coverage["post_action_forced_advance_count"] += int(first.delta_t)
        self._coverage["forced_time_slots"] += int(first.delta_t)
        self._coverage["post_action_forced_time_slots"] += int(first.delta_t)
        self._coverage[
            f"policy_{first_observation.stage.value}_invocation_count"] += 1
        reward = float(first.reward)
        elapsed = int(first.delta_t)
        continuation_discount = float(first.discount)
        events = first.events
        current = first
        forced = 0
        while True:
            next_base = current.next_observation
            if next_base.stage == RLStage.CLOSED:
                next_observation = self._wrapped_observation(next_base)
                break
            if next_base.stage == RLStage.ADVANCE:
                forced_step = self._forced_step(next_base, phase="post_action")
            else:
                next_support = self._job_support(next_base)
                if next_support is not None and len(next_support.indices) >= 2:
                    next_observation = self._wrapped_observation(
                        next_base, support=next_support)
                    break
                forced_step = self._forced_step(next_base, phase="post_action")
            forced += 1
            if forced > self.max_forced_advances:
                raise RLContractError("decision-bearing forced segment exceeded limit")
            reward += continuation_discount * float(forced_step.reward)
            elapsed += int(forced_step.delta_t)
            continuation_discount *= float(forced_step.discount)
            events = events + forced_step.events
            current = forced_step
        closed = bool(current.terminated or current.truncated)
        expected_discount = 0.0 if closed else self.gamma_time ** elapsed
        if not math.isclose(
                continuation_discount, expected_discount,
                rel_tol=1e-12, abs_tol=1e-15):
            raise RLContractError("decision-bearing SMDP discount is inconsistent")
        self._coverage["invocation_count"] += 1
        has_forced_suffix = bool(forced > 0 or first.delta_t > 0)
        self._coverage["post_action_forced_segment_count"] += int(
            has_forced_suffix)
        self._coverage["post_action_forced_segments_total"] += (
            forced + int(first.delta_t))
        return RLTransition(
            observation=first_observation,
            action_index=index,
            action_key=first.action_key,
            reward=reward,
            next_observation=next_observation,
            delta_t=elapsed,
            discount=expected_discount,
            terminated=current.terminated,
            truncated=current.truncated,
            actor_loss_mask=True,
            events=events,
        )

    def step_to_decision(self, observation: RLObservation, action_index: int):
        return self._budgeted_call(
            lambda: self._step_to_boundary(
                observation, action_index, trusted=False),
            phase="macro")

    def step_to_decision_trusted(
            self, observation: RLObservation, action_index: int):
        return self._budgeted_call(
            lambda: self._step_to_boundary(
                observation, action_index, trusted=True),
            phase="macro")

    def coverage_snapshot(self) -> dict[str, Any]:
        return {
            "format": DECISION_BEARING_FORMAT,
            "action_space": self.action_space,
            "counters": {str(key): int(value) for key, value in sorted(self._coverage.items())},
            "support_size_histogram": {
                str(key): int(value)
                for key, value in sorted(self._support_histogram.items())
            },
            "invocation_support_size_histogram": {
                str(key): int(value)
                for key, value in sorted(self._invocation_support_histogram.items())
            },
            "invocation_count": int(self._coverage.get("invocation_count", 0)),
            "invocation_stratum": (
                "zero" if self._coverage.get("invocation_count", 0) == 0
                else "one" if self._coverage.get("invocation_count", 0) == 1
                else "two_or_more"),
            "closed": bool(self.base.env.closed),
            "anchor_override_count": int(
                self._coverage.get("anchor_override_count", 0)),
            "anchor_override_rate": (
                float(self._coverage.get("anchor_override_count", 0))
                / max(1, int(self._coverage.get("invocation_count", 0)))),
            "episode_start_prefix_events": {
                "offered": self._episode_start_prefix_events.offered,
                "admitted": self._episode_start_prefix_events.admitted,
                "rejected": self._episode_start_prefix_events.rejected,
                "completed": self._episode_start_prefix_events.completed,
                "violated": self._episode_start_prefix_events.violated,
                "pending": self._episode_start_prefix_events.pending,
                "energy": list(self._episode_start_prefix_events.energy),
            },
            "environment_decision_budget": self.environment_budget_snapshot(),
        }

    def action_accounting(self) -> dict[str, int]:
        """Return cumulative exact environment-action counts for audits."""

        return {
            "environment_decisions": int(
                self._coverage.get("environment_decision_count", 0)),
            "policy_invocations": int(
                self._coverage.get("invocation_count", 0)),
            "forced_advance_actions": int(
                self._coverage.get("forced_advance_count", 0)),
            "forced_singleton_actions": int(
                self._coverage.get("forced_singleton_action_count", 0)),
            "forced_placement_actions": int(
                self._coverage.get(
                    "forced_singleton_placement_action_count", 0)),
            "forced_operation_actions": int(
                self._coverage.get(
                    "forced_singleton_operation_action_count", 0)),
        }

    def state_dict(self) -> dict[str, Any]:
        observation = self.observe()
        base_state = self.base.state_dict()
        return {
            "format": DECISION_BEARING_FORMAT,
            "action_space": self.action_space,
            "base_adapter": base_state,
            "candidate_digest": observation.candidate_digest,
            "state_digest": observation.state_digest,
            "coverage": self.coverage_snapshot(),
            "environment_budget": self.environment_budget_snapshot(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> RLObservation:
        if state.get("format") != DECISION_BEARING_FORMAT:
            raise ValueError("unsupported decision-bearing adapter state")
        if state.get("action_space") != self.action_space:
            raise ValueError("decision-bearing action space changed on restore")
        rollback_budget = (
            None if self._environment_budget is None
            else self._environment_budget.snapshot())
        coverage = state.get("coverage", {})
        if (not isinstance(coverage, Mapping)
                or coverage.get("format") != DECISION_BEARING_FORMAT
                or coverage.get("action_space") != self.action_space):
            raise ValueError("decision-bearing coverage contract changed")
        checkpoint_budget = state.get("environment_budget")
        restored_budget = None
        if checkpoint_budget is not None:
            restored_budget = EnvironmentDecisionBudget.from_snapshot(
                checkpoint_budget)
            coverage_budget = coverage.get("environment_decision_budget")
            if coverage_budget != restored_budget.snapshot():
                raise ValueError(
                    "decision-bearing coverage budget does not reconcile")
            if (self._environment_budget is not None
                    and self._environment_budget.snapshot()
                    != restored_budget.snapshot()):
                raise ValueError(
                    "decision-bearing environment budget changed on restore")
        elif self._environment_budget is not None:
            raise ValueError(
                "decision-bearing checkpoint lacks attached environment budget")
        base_state = state.get("base_adapter")
        if not isinstance(base_state, Mapping):
            raise ValueError("decision-bearing checkpoint lacks base adapter")
        expected_candidate_digest = _validate_sha256(
            "decision-bearing candidate digest", state.get("candidate_digest"))
        expected_state_digest = _validate_sha256(
            "decision-bearing state digest", state.get("state_digest"))
        counters = coverage.get("counters", {})
        histogram = coverage.get("support_size_histogram", {})
        if not isinstance(counters, Mapping) or not isinstance(histogram, Mapping):
            raise ValueError("decision-bearing coverage counters are malformed")
        restored_coverage = Counter({
            str(key): int(value) for key, value in counters.items()})
        restored_support_histogram = Counter({
            str(key): int(value) for key, value in histogram.items()})
        invocation_histogram = (
            coverage.get("invocation_support_size_histogram", {})
            if isinstance(coverage, Mapping) else {})
        if not isinstance(invocation_histogram, Mapping):
            raise ValueError("decision-bearing invocation histogram is malformed")
        restored_invocation_histogram = Counter({
            str(key): int(value)
            for key, value in invocation_histogram.items()})
        if min((
                *restored_coverage.values(),
                *restored_support_histogram.values(),
                *restored_invocation_histogram.values()), default=0) < 0:
            raise ValueError("decision-bearing coverage contains a negative count")
        prefix_events = (
            coverage.get("episode_start_prefix_events", {})
            if isinstance(coverage, Mapping) else {})
        if not isinstance(prefix_events, Mapping):
            raise ValueError("decision-bearing prefix events are malformed")
        restored_prefix_events = RLEventDelta(
            offered=int(prefix_events.get("offered", 0)),
            admitted=int(prefix_events.get("admitted", 0)),
            rejected=int(prefix_events.get("rejected", 0)),
            completed=int(prefix_events.get("completed", 0)),
            violated=int(prefix_events.get("violated", 0)),
            pending=int(prefix_events.get("pending", 0)),
            energy=tuple(float(value) for value in prefix_events.get(
                "energy", ())))
        rollback_base = self.base.state_dict()
        rollback_coverage = self._coverage.copy()
        rollback_support_histogram = self._support_histogram.copy()
        rollback_invocation_histogram = (
            self._invocation_support_histogram.copy())
        rollback_prefix_events = self._episode_start_prefix_events
        try:
            self.base.load_state_dict(base_state)
            self._coverage = restored_coverage
            self._support_histogram = restored_support_histogram
            self._invocation_support_histogram = (
                restored_invocation_histogram)
            self._episode_start_prefix_events = restored_prefix_events
            current = self.observe()
            self._support_histogram = restored_support_histogram
            if current.candidate_digest != expected_candidate_digest:
                raise ValueError(
                    "decision-bearing candidate digest mismatch on restore")
            if current.state_digest != expected_state_digest:
                raise ValueError(
                    "decision-bearing state digest mismatch on restore")
            if restored_budget is not None:
                if self._environment_budget is None:
                    self._environment_budget = restored_budget
                else:
                    self._environment_budget.restore(
                        restored_budget.snapshot())
            return current
        except Exception:
            self.base.load_state_dict(rollback_base)
            self._coverage = rollback_coverage
            self._support_histogram = rollback_support_histogram.copy()
            self._invocation_support_histogram = (
                rollback_invocation_histogram.copy())
            self._episode_start_prefix_events = rollback_prefix_events
            if rollback_budget is None:
                self._environment_budget = None
            else:
                if self._environment_budget is None:
                    self._environment_budget = EnvironmentDecisionBudget.from_snapshot(
                        rollback_budget)
                else:
                    self._environment_budget.restore(rollback_budget)
            raise


__all__ = [
    "DECISION_BEARING_ACTION_SPACES",
    "DECISION_BEARING_FORMAT",
    "DecisionBearingAdapter",
]
