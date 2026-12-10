"""Auditable hard ceilings for decision-bearing E4 environment actions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


ENVIRONMENT_DECISION_BUDGET_FORMAT = "e4-environment-decision-budget-v1"


class EnvironmentBudgetExceeded(RuntimeError):
    """Raised when a complete SMDP transition would overshoot its ceiling."""

    def __init__(self, *, ceiling: int, consumed: int, cost: int) -> None:
        self.ceiling = int(ceiling)
        self.consumed = int(consumed)
        self.cost = int(cost)
        super().__init__(
            "environment-decision budget would overshoot: "
            f"consumed={self.consumed}, cost={self.cost}, "
            f"ceiling={self.ceiling}")


@dataclass
class EnvironmentDecisionBudget:
    """Mutable, serializable ledger for one environment-decision budget.

    ``consumed`` advances only when a complete prefix or SMDP macro is
    accepted.  A rejected macro therefore cannot overshoot or partially spend
    the budget.  ``slack`` is the unspent budget at the point a caller stops;
    it is exposed even while running so a checkpoint is self-describing.
    """

    ceiling: int
    consumed: int = 0
    stop_reason: str | None = None

    format = ENVIRONMENT_DECISION_BUDGET_FORMAT

    def __post_init__(self) -> None:
        self.ceiling = int(self.ceiling)
        self.consumed = int(self.consumed)
        if self.ceiling < 0:
            raise ValueError("environment-decision ceiling must be non-negative")
        if self.consumed < 0 or self.consumed > self.ceiling:
            raise ValueError("environment-decision consumed is outside ceiling")
        if self.stop_reason is not None:
            self.stop_reason = str(self.stop_reason)
            if not self.stop_reason:
                raise ValueError("environment-decision stop_reason must be non-empty")

    @property
    def remaining(self) -> int:
        return self.ceiling - self.consumed

    @property
    def slack(self) -> int:
        return self.remaining

    def can_commit(self, cost: int) -> bool:
        cost = int(cost)
        if cost < 0:
            raise ValueError("environment-decision cost must be non-negative")
        return self.consumed + cost <= self.ceiling

    def commit(self, cost: int) -> None:
        """Commit one complete prefix/macro, refusing any overshoot."""

        cost = int(cost)
        if cost < 0:
            raise ValueError("environment-decision cost must be non-negative")
        if not self.can_commit(cost):
            raise EnvironmentBudgetExceeded(
                ceiling=self.ceiling, consumed=self.consumed, cost=cost)
        if self.stop_reason is not None and self.stop_reason != "ceiling_reached":
            raise RuntimeError(
                "cannot commit after environment-decision budget stopped: "
                f"{self.stop_reason}")
        self.consumed += cost
        if self.consumed == self.ceiling:
            self.stop_reason = "ceiling_reached"

    def stop(self, reason: str) -> None:
        reason = str(reason)
        if not reason:
            raise ValueError("environment-decision stop reason must be non-empty")
        self.stop_reason = reason

    def snapshot(self) -> dict[str, Any]:
        return {
            "format": self.format,
            "ceiling": self.ceiling,
            "consumed": self.consumed,
            "remaining": self.remaining,
            "stop_reason": self.stop_reason,
            "slack": self.slack,
        }

    state_dict = snapshot

    @classmethod
    def from_snapshot(
            cls, state: Mapping[str, Any]) -> "EnvironmentDecisionBudget":
        if not isinstance(state, Mapping):
            raise ValueError("environment-decision budget state must be a mapping")
        if state.get("format") != ENVIRONMENT_DECISION_BUDGET_FORMAT:
            raise ValueError("unsupported environment-decision budget format")
        budget = cls(
            ceiling=int(state["ceiling"]),
            consumed=int(state["consumed"]),
            stop_reason=(
                None if state.get("stop_reason") is None
                else str(state["stop_reason"])),
        )
        if int(state.get("remaining", -1)) != budget.remaining:
            raise ValueError("environment-decision remaining does not reconcile")
        if int(state.get("slack", -1)) != budget.slack:
            raise ValueError("environment-decision slack does not reconcile")
        return budget

    def restore(self, state: Mapping[str, Any]) -> None:
        restored = self.from_snapshot(state)
        self.ceiling = restored.ceiling
        self.consumed = restored.consumed
        self.stop_reason = restored.stop_reason


__all__ = [
    "ENVIRONMENT_DECISION_BUDGET_FORMAT",
    "EnvironmentBudgetExceeded",
    "EnvironmentDecisionBudget",
]
