"""Reusable mathematical components for Rainbow DQN and DQfD.

This module deliberately has no dependency on the PEAR environment or DGL.  It
contains the small, testable pieces used by the upgraded DQN learner.  Rewards
in :class:`NStepSMDPAccumulator` follow the SMDP convention: a transition's
reward is observed at its end and the next reward is discounted by the elapsed
time of the preceding transition.
"""

from __future__ import annotations

import copy
import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F


class NoisyLinear(nn.Module):
    """Factorised Gaussian noisy linear layer from the NoisyNet paper.

    Noise is active only while the module is in training mode.  Calling
    :meth:`reset_noise` resamples the factorised input/output noise.  Parameters
    and the currently sampled noise buffers are all included in the standard
    ``nn.Module.state_dict()``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        sigma_init: float = 0.1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("in_features and out_features must be positive")
        if not math.isfinite(sigma_init) or sigma_init < 0.0:
            raise ValueError("sigma_init must be non-negative")

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.sigma_init = float(sigma_init)

        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.register_buffer("weight_epsilon", torch.empty(out_features, in_features))

        if bias:
            self.bias_mu = nn.Parameter(torch.empty(out_features))
            self.bias_sigma = nn.Parameter(torch.empty(out_features))
            self.register_buffer("bias_epsilon", torch.empty(out_features))
        else:
            self.register_parameter("bias_mu", None)
            self.register_parameter("bias_sigma", None)
            self.register_buffer("bias_epsilon", None)

        self.reset_parameters()
        self.reset_noise()

    @property
    def bias(self) -> Optional[Tensor]:
        """Return the deterministic bias for compatibility with ``nn.Linear``."""

        return self.bias_mu

    @property
    def weight(self) -> Tensor:
        """Return the deterministic weight for compatibility with ``nn.Linear``."""

        return self.weight_mu

    def reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(self.in_features)
        nn.init.uniform_(self.weight_mu, -bound, bound)
        nn.init.constant_(self.weight_sigma, self.sigma_init / math.sqrt(self.in_features))
        if self.bias_mu is not None:
            nn.init.uniform_(self.bias_mu, -bound, bound)
            nn.init.constant_(self.bias_sigma, self.sigma_init / math.sqrt(self.out_features))

    @staticmethod
    def _scaled_noise(
        size: int,
        reference: Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> Tensor:
        values = torch.randn(
            size,
            dtype=reference.dtype,
            device=reference.device,
            generator=generator,
        )
        return values.sign() * values.abs().sqrt()

    def reset_noise(self, generator: Optional[torch.Generator] = None) -> None:
        epsilon_in = self._scaled_noise(self.in_features, self.weight_epsilon, generator)
        epsilon_out = self._scaled_noise(self.out_features, self.weight_epsilon, generator)
        self.weight_epsilon.copy_(epsilon_out.outer(epsilon_in))
        if self.bias_epsilon is not None:
            self.bias_epsilon.copy_(epsilon_out)

    def forward(self, inputs: Tensor) -> Tensor:
        if self.training:
            weight = self.weight_mu + self.weight_sigma * self.weight_epsilon
            bias = None
            if self.bias_mu is not None:
                bias = self.bias_mu + self.bias_sigma * self.bias_epsilon
        else:
            weight = self.weight_mu
            bias = self.bias_mu
        return F.linear(inputs, weight, bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"sigma_init={self.sigma_init}, bias={self.bias_mu is not None}"
        )


def masked_dueling_aggregation(
    value: Tensor,
    advantage: Tensor,
    action_mask: Tensor,
    invalid_value: Optional[float] = None,
) -> Tensor:
    """Combine dueling streams while centring over legal actions only.

    ``value`` may have shape ``advantage.shape[:-1]`` or the same shape with a
    trailing singleton.  Rows without a legal action use a zero advantage mean;
    this keeps forced-tick value estimates finite.  Invalid actions are left
    finite by default so they remain usable in auxiliary losses.  Pass
    ``invalid_value`` (normally ``-inf``) to mask them for action selection.
    """

    if advantage.ndim < 1:
        raise ValueError("advantage must have an action dimension")
    mask = torch.as_tensor(action_mask, dtype=torch.bool, device=advantage.device)
    if mask.shape != advantage.shape:
        raise ValueError("action_mask must have the same shape as advantage")

    if value.shape == advantage.shape[:-1]:
        value = value.unsqueeze(-1)
    expected_value_shape = advantage.shape[:-1] + (1,)
    if value.shape != expected_value_shape:
        raise ValueError(
            f"value must have shape {advantage.shape[:-1]} or {expected_value_shape}"
        )

    valid_count = mask.sum(dim=-1, keepdim=True)
    advantage_sum = torch.where(mask, advantage, torch.zeros_like(advantage)).sum(
        dim=-1, keepdim=True
    )
    advantage_mean = advantage_sum / valid_count.clamp_min(1).to(advantage.dtype)
    q_values = value + advantage - advantage_mean
    if invalid_value is not None:
        q_values = q_values.masked_fill(~mask, invalid_value)
    return q_values


@dataclass(frozen=True)
class ReplayKey:
    """Stable address of an item in one replay partition."""

    partition: str
    index: int

    def __post_init__(self) -> None:
        if self.partition not in {"online", "warmup", "demo"}:
            raise ValueError("partition must be 'online', 'warmup', or 'demo'")
        if self.index < 0:
            raise ValueError("index must be non-negative")


class ReplayBatch(NamedTuple):
    transitions: Tuple[Any, ...]
    keys: Tuple[ReplayKey, ...]
    weights: np.ndarray
    probabilities: np.ndarray
    is_demo: np.ndarray
    is_warmup: np.ndarray


class ReplayBuffer:
    """Replay with optional protected demonstration and warmup partitions.

    ``capacity`` is the total non-demonstration capacity.  ``warmup_capacity``
    reserves part of it for append-only behaviour-warmup transitions; remaining
    online entries use a ring.  Once the protected partition is full, further
    warmup-labelled entries enter the online ring.  Demonstration capacity
    remains additional and append-only.

    ``sampling_mode='event-stratified'`` samples positive-completion,
    violation, and neutral transitions with a 25/25/50 mixture inside each
    non-demo partition.  Missing event classes redistribute their quota over
    available classes.  Reported probabilities include every partition and
    event-class mixture, so ``(N * P(i)) ** -beta`` remains a valid IS
    correction.  Default arguments preserve the legacy replay behaviour.

    Transition payloads are ownership-immutable after insertion.  Sampling and
    checkpoint snapshots therefore retain payload references, while storage and
    priority containers are copied.  Ring replacement cannot mutate a captured
    checkpoint, and large graph arrays are not duplicated in memory before
    ``torch.save`` serialises them.
    """

    _STATE_VERSION = 2
    _EVENT_CATEGORIES = ("positive", "violation", "neutral")
    _EVENT_FRACTIONS = (0.25, 0.25, 0.50)

    def __init__(
        self,
        capacity: int,
        *,
        prioritized: bool = False,
        alpha: float = 0.6,
        beta: float = 0.4,
        priority_epsilon: float = 1e-6,
        demo_capacity: int = 0,
        demo_priority_bonus: float = 1.0,
        warmup_capacity: int = 0,
        warmup_sample_fraction: float = 0.0,
        sampling_mode: str = "uniform",
        seed: Optional[int] = None,
    ) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if demo_capacity < 0:
            raise ValueError("demo_capacity must be non-negative")
        if warmup_capacity < 0 or warmup_capacity >= capacity:
            raise ValueError("warmup_capacity must be in [0, capacity)")
        if not 0.0 <= warmup_sample_fraction <= 1.0:
            raise ValueError("warmup_sample_fraction must be in [0, 1]")
        if warmup_sample_fraction > 0.0 and warmup_capacity == 0:
            raise ValueError(
                "warmup_sample_fraction requires a positive warmup_capacity"
            )
        if sampling_mode not in {"uniform", "event-stratified"}:
            raise ValueError(
                "sampling_mode must be 'uniform' or 'event-stratified'"
            )
        if not math.isfinite(alpha) or not math.isfinite(beta) or alpha < 0.0 or beta < 0.0:
            raise ValueError("alpha and beta must be non-negative")
        if not math.isfinite(priority_epsilon) or priority_epsilon <= 0.0:
            raise ValueError("priority_epsilon must be positive")
        if not math.isfinite(demo_priority_bonus) or demo_priority_bonus < 0.0:
            raise ValueError("demo_priority_bonus must be non-negative")

        self.capacity = int(capacity)
        self.warmup_capacity = int(warmup_capacity)
        self.warmup_sample_fraction = float(warmup_sample_fraction)
        self.sampling_mode = str(sampling_mode)
        self._online_capacity = self.capacity - self.warmup_capacity
        self.demo_capacity = int(demo_capacity)
        self.prioritized = bool(prioritized)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.priority_epsilon = float(priority_epsilon)
        self.demo_priority_bonus = float(demo_priority_bonus)

        self._online: List[Any] = []
        self._online_priorities: List[float] = []
        self._online_next = 0
        self._warmup: List[Any] = []
        self._warmup_priorities: List[float] = []
        self._demos: List[Any] = []
        self._demo_priorities: List[float] = []
        self._max_priority = 1.0
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self._online) + len(self._warmup) + len(self._demos)

    @property
    def online_size(self) -> int:
        return len(self._online)

    @property
    def demo_size(self) -> int:
        return len(self._demos)

    @property
    def warmup_size(self) -> int:
        return len(self._warmup)

    @property
    def max_priority(self) -> float:
        return self._max_priority

    @staticmethod
    def _validate_priority(priority: float) -> float:
        priority = float(priority)
        if not math.isfinite(priority) or priority < 0.0:
            raise ValueError("priority must be finite and non-negative")
        return priority

    @staticmethod
    def _transition_info(transition: Any) -> Mapping[str, Any]:
        if isinstance(transition, Mapping):
            candidate = transition.get("info", transition)
        else:
            candidate = getattr(transition, "info", {})
        return candidate if isinstance(candidate, Mapping) else {}

    @classmethod
    def _is_behavior_warmup(cls, transition: Any) -> bool:
        return bool(cls._transition_info(transition).get("behavior_warmup", False))

    @classmethod
    def _event_category(cls, transition: Any) -> str:
        """Classify a transition using environment facts, then base reward."""

        info = cls._transition_info(transition)

        def finite_number(*names: str) -> Optional[float]:
            for name in names:
                if name not in info:
                    continue
                try:
                    value = float(info[name])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(value):
                    return value
            return None

        jobs = finite_number(
            "return_jobs", "jobs", "finished_jobs", "completed_jobs"
        )
        violations = finite_number(
            "return_violations", "violations", "new_violations"
        )
        base_reward = finite_number(
            "return_discounted_base_reward",
            "discounted_base_reward",
            "undiscounted_base_reward",
            "base_reward",
        )
        if (violations is not None and violations > 0.0) or (
            violations is None and base_reward is not None and base_reward < 0.0
        ):
            return "violation"
        if (jobs is not None and jobs > 0.0) or (
            jobs is None and base_reward is not None and base_reward > 0.0
        ):
            return "positive"
        return "neutral"

    def _storage(self, partition: str) -> List[Any]:
        if partition == "online":
            return self._online
        if partition == "warmup":
            return self._warmup
        if partition == "demo":
            return self._demos
        raise ValueError(f"unknown replay partition: {partition}")

    def _priorities(self, partition: str) -> List[float]:
        if partition == "online":
            return self._online_priorities
        if partition == "warmup":
            return self._warmup_priorities
        if partition == "demo":
            return self._demo_priorities
        raise ValueError(f"unknown replay partition: {partition}")

    def add(
        self,
        transition: Any,
        priority: Optional[float] = None,
        *,
        demo: bool = False,
    ) -> ReplayKey:
        raw_priority = self._max_priority if priority is None else self._validate_priority(priority)
        self._max_priority = max(self._max_priority, raw_priority)

        if demo:
            if self.demo_capacity == 0:
                raise ValueError("demo_capacity is zero")
            if len(self._demos) >= self.demo_capacity:
                raise OverflowError("demonstration replay is full; demos are never overwritten")
            index = len(self._demos)
            self._demos.append(transition)
            self._demo_priorities.append(raw_priority)
            return ReplayKey("demo", index)

        if (
            self.warmup_capacity > 0
            and len(self._warmup) < self.warmup_capacity
            and self._is_behavior_warmup(transition)
        ):
            index = len(self._warmup)
            self._warmup.append(transition)
            self._warmup_priorities.append(raw_priority)
            return ReplayKey("warmup", index)

        if len(self._online) < self._online_capacity:
            index = len(self._online)
            self._online.append(transition)
            self._online_priorities.append(raw_priority)
        else:
            index = self._online_next
            self._online[index] = transition
            self._online_priorities[index] = raw_priority
        self._online_next = (index + 1) % self._online_capacity
        return ReplayKey("online", index)

    def add_demo(self, transition: Any, priority: Optional[float] = None) -> ReplayKey:
        return self.add(transition, priority, demo=True)

    def _priority_masses(self, partition: str) -> np.ndarray:
        priorities = self._priorities(partition)
        if not priorities:
            return np.empty(0, dtype=np.float64)
        if not self.prioritized:
            return np.ones(len(priorities), dtype=np.float64)
        values = np.asarray(priorities, dtype=np.float64)
        if partition == "demo":
            values = values + self.demo_priority_bonus
        masses = np.power(values + self.priority_epsilon, self.alpha)
        if np.any(~np.isfinite(masses)) or np.any(masses <= 0.0):
            raise ValueError("priorities produced invalid sampling masses")
        return masses

    @staticmethod
    def _allocate_counts(
        total: int,
        weights: Sequence[float],
        available: Sequence[bool],
    ) -> List[int]:
        if len(weights) != len(available):
            raise ValueError("weights and available must have the same length")
        counts = [0] * len(weights)
        if total == 0:
            return counts
        active = [
            index
            for index, (weight, present) in enumerate(zip(weights, available))
            if present and weight > 0.0
        ]
        if not active:
            active = [index for index, present in enumerate(available) if present]
        if not active:
            raise ValueError("cannot allocate samples over empty replay groups")
        active_total = sum(float(weights[index]) for index in active)
        if active_total <= 0.0:
            normalized = {index: 1.0 / len(active) for index in active}
        else:
            normalized = {
                index: float(weights[index]) / active_total for index in active
            }
        exact = {index: total * normalized[index] for index in active}
        for index in active:
            counts[index] = int(math.floor(exact[index]))
        remainder = total - sum(counts)
        order = sorted(
            active,
            key=lambda index: (exact[index] - counts[index], -index),
            reverse=True,
        )
        for index in order[:remainder]:
            counts[index] += 1
        return counts

    def _partition_counts(
        self, batch_size: int, demo_fraction: Optional[float]
    ) -> Dict[str, int]:
        if demo_fraction is not None and not 0.0 <= demo_fraction <= 1.0:
            raise ValueError("demo_fraction must be in [0, 1]")
        warmup_fraction = self.warmup_sample_fraction
        if demo_fraction is not None:
            if demo_fraction + warmup_fraction > 1.0 + 1e-12:
                raise ValueError(
                    "demo_fraction + warmup_sample_fraction must not exceed 1"
                )
            weights = (
                max(0.0, 1.0 - demo_fraction - warmup_fraction),
                warmup_fraction,
                demo_fraction,
            )
        else:
            online_mass = float(self._priority_masses("online").sum())
            demo_mass = float(self._priority_masses("demo").sum())
            ordinary_mass = online_mass + demo_mass
            if ordinary_mass > 0.0:
                remaining = 1.0 - warmup_fraction
                online_weight = remaining * online_mass / ordinary_mass
                demo_weight = remaining * demo_mass / ordinary_mass
            else:
                online_weight = demo_weight = 0.0
            weights = (online_weight, warmup_fraction, demo_weight)
        partitions = ("online", "warmup", "demo")
        counts = self._allocate_counts(
            batch_size,
            weights,
            [bool(self._storage(partition)) for partition in partitions],
        )
        return dict(zip(partitions, counts))

    def _draw_group(
        self,
        partition: str,
        indices: Sequence[int],
        count: int,
        group_probability: float,
    ) -> Tuple[List[Tuple[Any, ReplayKey, float, bool, bool]], List[float]]:
        if count == 0:
            return [], []
        if not indices:
            raise ValueError(f"cannot sample an empty {partition} replay group")
        storage = self._storage(partition)
        masses = self._priority_masses(partition)
        group_masses = np.asarray([masses[index] for index in indices], dtype=np.float64)
        conditional = group_masses / group_masses.sum()
        choices = self._rng.choices(
            range(len(indices)), weights=group_masses.tolist(), k=count
        )
        rows = []
        for choice in choices:
            index = int(indices[choice])
            rows.append(
                (
                    storage[index],
                    ReplayKey(partition, index),
                    group_probability * float(conditional[choice]),
                    partition == "demo",
                    partition == "warmup",
                )
            )
        support = (group_probability * conditional).tolist()
        return rows, support

    def _draw_partition(
        self,
        partition: str,
        count: int,
        partition_probability: float,
    ) -> Tuple[List[Tuple[Any, ReplayKey, float, bool, bool]], List[float]]:
        storage = self._storage(partition)
        if partition == "demo" or self.sampling_mode == "uniform":
            return self._draw_group(
                partition,
                list(range(len(storage))),
                count,
                partition_probability,
            )

        category_indices = {
            category: [] for category in self._EVENT_CATEGORIES
        }
        for index, transition in enumerate(storage):
            category_indices[self._event_category(transition)].append(index)
        category_counts = self._allocate_counts(
            count,
            self._EVENT_FRACTIONS,
            [bool(category_indices[name]) for name in self._EVENT_CATEGORIES],
        )
        rows: List[Tuple[Any, ReplayKey, float, bool, bool]] = []
        support: List[float] = []
        for category, category_count in zip(
            self._EVENT_CATEGORIES, category_counts
        ):
            if category_count == 0:
                continue
            category_probability = category_count / float(count)
            group_rows, group_support = self._draw_group(
                partition,
                category_indices[category],
                category_count,
                partition_probability * category_probability,
            )
            rows.extend(group_rows)
            support.extend(group_support)
        return rows, support

    def sample(
        self,
        batch_size: int,
        *,
        beta: Optional[float] = None,
        demo_fraction: Optional[float] = None,
    ) -> ReplayBatch:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if len(self) == 0:
            raise ValueError("cannot sample an empty replay buffer")
        beta = self.beta if beta is None else float(beta)
        if not math.isfinite(beta) or beta < 0.0:
            raise ValueError("beta must be non-negative")

        use_legacy_sampling = (
            self.sampling_mode == "uniform"
            and not self._warmup
            and self.warmup_sample_fraction == 0.0
        )
        if demo_fraction is None and use_legacy_sampling:
            partitions = []
            masses = []
            for partition in ("online", "demo"):
                part_masses = self._priority_masses(partition)
                partitions.extend((partition, index) for index in range(len(part_masses)))
                masses.extend(part_masses.tolist())
            total_mass = float(sum(masses))
            minimum_probability = min(masses) / total_mass
            choices = self._rng.choices(range(len(partitions)), weights=masses, k=batch_size)
            rows = []
            for choice in choices:
                partition, index = partitions[choice]
                storage = self._storage(partition)
                rows.append(
                    (
                        storage[index],
                        ReplayKey(partition, index),
                        masses[choice] / total_mass,
                        partition == "demo",
                        False,
                    )
                )
        else:
            partition_counts = self._partition_counts(batch_size, demo_fraction)
            rows: List[Tuple[Any, ReplayKey, float, bool, bool]] = []
            support_probabilities: List[float] = []
            for partition in ("online", "warmup", "demo"):
                count = partition_counts[partition]
                if count == 0:
                    continue
                partition_probability = count / float(batch_size)
                partition_rows, partition_support = self._draw_partition(
                    partition, count, partition_probability
                )
                rows.extend(partition_rows)
                support_probabilities.extend(partition_support)
            minimum_probability = min(support_probabilities)
            self._rng.shuffle(rows)

        probabilities = np.asarray([row[2] for row in rows], dtype=np.float64)
        if np.any(probabilities <= 0.0):
            raise RuntimeError("sampling produced a non-positive probability")
        raw_weights = np.power(len(self) * probabilities, -beta)
        maximum_weight = (len(self) * minimum_probability) ** -beta
        weights = (raw_weights / maximum_weight).astype(np.float32)
        return ReplayBatch(
            transitions=tuple(row[0] for row in rows),
            keys=tuple(row[1] for row in rows),
            weights=weights,
            probabilities=probabilities.astype(np.float32),
            is_demo=np.asarray([row[3] for row in rows], dtype=np.bool_),
            is_warmup=np.asarray([row[4] for row in rows], dtype=np.bool_),
        )

    def update_priorities(
        self, keys: Sequence[ReplayKey], priorities: Sequence[float]
    ) -> None:
        if len(keys) != len(priorities):
            raise ValueError("keys and priorities must have the same length")
        for key, priority in zip(keys, priorities):
            value = self._validate_priority(priority)
            target = self._priorities(key.partition)
            if key.index >= len(target):
                raise IndexError(f"invalid replay key: {key}")
            target[key.index] = value
            self._max_priority = max(self._max_priority, value)

    def state_dict(self) -> Dict[str, Any]:
        # Tuple construction snapshots the ring slots without copying their
        # potentially multi-gigabyte PackedState payloads.  Replay operations
        # replace slots; they never mutate a stored transition in place.
        return {
            "version": self._STATE_VERSION,
            "capacity": self.capacity,
            "warmup_capacity": self.warmup_capacity,
            "warmup_sample_fraction": self.warmup_sample_fraction,
            "sampling_mode": self.sampling_mode,
            "demo_capacity": self.demo_capacity,
            "prioritized": self.prioritized,
            "alpha": self.alpha,
            "beta": self.beta,
            "priority_epsilon": self.priority_epsilon,
            "demo_priority_bonus": self.demo_priority_bonus,
            "online": tuple(self._online),
            "online_priorities": tuple(self._online_priorities),
            "online_next": self._online_next,
            "warmup": tuple(self._warmup),
            "warmup_priorities": tuple(self._warmup_priorities),
            "demos": tuple(self._demos),
            "demo_priorities": tuple(self._demo_priorities),
            "max_priority": self._max_priority,
            "rng_state": self._rng.getstate(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        state_version = int(state.get("version", -1))
        if state_version not in {1, self._STATE_VERSION}:
            raise ValueError("unsupported replay state version")
        expected = {
            "capacity": self.capacity,
            "demo_capacity": self.demo_capacity,
            "prioritized": self.prioritized,
        }
        if state_version >= 2:
            expected["warmup_capacity"] = self.warmup_capacity
        for name, current in expected.items():
            if state[name] != current:
                raise ValueError(
                    f"replay {name} mismatch: checkpoint={state[name]!r}, current={current!r}"
                )

        # Rebuild private mutable containers while retaining immutable payload
        # references loaded by the checkpoint deserialiser.  Deep-copying here
        # would momentarily double replay RAM during resume.
        online = list(state["online"])
        warmup = list(state.get("warmup", ()))
        demos = list(state["demos"])
        online_priorities = [self._validate_priority(v) for v in state["online_priorities"]]
        warmup_priorities = [
            self._validate_priority(v) for v in state.get("warmup_priorities", ())
        ]
        demo_priorities = [self._validate_priority(v) for v in state["demo_priorities"]]
        if (
            len(online) != len(online_priorities)
            or len(online) > self._online_capacity
        ):
            raise ValueError("invalid online replay checkpoint")
        if (
            len(warmup) != len(warmup_priorities)
            or len(warmup) > self.warmup_capacity
        ):
            raise ValueError("invalid warmup replay checkpoint")
        if len(demos) != len(demo_priorities) or len(demos) > self.demo_capacity:
            raise ValueError("invalid demonstration replay checkpoint")
        online_next = int(state["online_next"])
        if not 0 <= online_next < self._online_capacity:
            raise ValueError("invalid online replay write index")

        alpha = float(state["alpha"])
        beta = float(state["beta"])
        priority_epsilon = float(state["priority_epsilon"])
        demo_priority_bonus = float(state["demo_priority_bonus"])
        warmup_sample_fraction = float(
            state.get("warmup_sample_fraction", self.warmup_sample_fraction)
        )
        sampling_mode = str(state.get("sampling_mode", self.sampling_mode))
        if not math.isfinite(alpha) or not math.isfinite(beta) or alpha < 0.0 or beta < 0.0:
            raise ValueError("invalid alpha or beta in replay checkpoint")
        if not math.isfinite(priority_epsilon) or priority_epsilon <= 0.0:
            raise ValueError("invalid priority epsilon in replay checkpoint")
        if not math.isfinite(demo_priority_bonus) or demo_priority_bonus < 0.0:
            raise ValueError("invalid demo priority bonus in replay checkpoint")
        if not 0.0 <= warmup_sample_fraction <= 1.0:
            raise ValueError("invalid warmup sample fraction in replay checkpoint")
        if sampling_mode not in {"uniform", "event-stratified"}:
            raise ValueError("invalid sampling mode in replay checkpoint")

        self.alpha = alpha
        self.beta = beta
        self.priority_epsilon = priority_epsilon
        self.demo_priority_bonus = demo_priority_bonus
        self.warmup_sample_fraction = warmup_sample_fraction
        self.sampling_mode = sampling_mode
        self._online = online
        self._online_priorities = online_priorities
        self._online_next = online_next
        self._warmup = warmup
        self._warmup_priorities = warmup_priorities
        self._demos = demos
        self._demo_priorities = demo_priorities
        self._max_priority = self._validate_priority(state["max_priority"])
        self._rng.setstate(state["rng_state"])


class UniformReplayBuffer(ReplayBuffer):
    def __init__(self, capacity: int, **kwargs: Any) -> None:
        kwargs.pop("prioritized", None)
        super().__init__(capacity, prioritized=False, **kwargs)


class PrioritizedReplayBuffer(ReplayBuffer):
    def __init__(self, capacity: int, **kwargs: Any) -> None:
        kwargs.pop("prioritized", None)
        super().__init__(capacity, prioritized=True, **kwargs)


@dataclass(frozen=True)
class SMDPTransition:
    state: Any
    action: int
    reward: float
    next_state: Any
    delta_t: int
    terminated: bool = False
    truncated: bool = False
    info: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.delta_t < 0:
            raise ValueError("delta_t must be non-negative")
        if self.terminated and self.truncated:
            raise ValueError("a transition cannot be both terminated and truncated")
        if not math.isfinite(float(self.reward)):
            raise ValueError("reward must be finite")


@dataclass(frozen=True)
class NStepTransition(SMDPTransition):
    discount: float = 1.0
    n_steps: int = 1


def _return_info(
    transitions: Sequence[SMDPTransition], gamma_time: float
) -> Dict[str, Any]:
    """Preserve one-step metadata and add facts for the aggregated return."""

    if not transitions:
        raise ValueError("return metadata requires at least one transition")
    info = dict(transitions[0].info)
    elapsed = 0
    jobs = 0.0
    violations = 0.0
    discounted_jobs = 0.0
    discounted_violations = 0.0
    discounted_base_reward = 0.0
    for transition in transitions:
        step_info = transition.info
        jobs += float(step_info.get("jobs", 0.0))
        violations += float(step_info.get("violations", 0.0))
        discounted_jobs += (
            gamma_time ** elapsed
        ) * float(step_info.get("discounted_jobs", step_info.get("jobs", 0.0)))
        discounted_violations += (
            gamma_time ** elapsed
        ) * float(step_info.get(
            "discounted_violations", step_info.get("violations", 0.0)))
        discounted_base_reward += (
            gamma_time ** elapsed
        ) * float(step_info.get("discounted_base_reward", transition.reward))
        elapsed += int(transition.delta_t)
    info.update({
        "return_jobs": jobs,
        "return_violations": violations,
        "return_discounted_jobs": discounted_jobs,
        "return_discounted_violations": discounted_violations,
        "return_discounted_base_reward": discounted_base_reward,
    })
    return info


class NStepSMDPAccumulator:
    """Build time-aware n-step returns and flush episode boundaries safely."""

    _STATE_VERSION = 1

    def __init__(self, n_step: int, gamma_time: float) -> None:
        if n_step <= 0:
            raise ValueError("n_step must be positive")
        if not 0.0 <= gamma_time <= 1.0:
            raise ValueError("gamma_time must be in [0, 1]")
        self.n_step = int(n_step)
        self.gamma_time = float(gamma_time)
        self._queue: Deque[SMDPTransition] = deque()

    def __len__(self) -> int:
        return len(self._queue)

    def _aggregate(self, limit: int) -> NStepTransition:
        if not self._queue:
            raise RuntimeError("cannot aggregate an empty n-step queue")
        first = self._queue[0]
        reward = 0.0
        elapsed = 0
        used = 0
        final = first
        selected = []
        for transition in list(self._queue)[:limit]:
            selected.append(transition)
            reward += (self.gamma_time ** elapsed) * float(transition.reward)
            elapsed += int(transition.delta_t)
            final = transition
            used += 1
            if transition.terminated or transition.truncated:
                break
        return NStepTransition(
            state=first.state,
            action=first.action,
            reward=reward,
            next_state=final.next_state,
            delta_t=elapsed,
            terminated=final.terminated,
            truncated=final.truncated,
            info=_return_info(selected, self.gamma_time),
            discount=self.gamma_time ** elapsed,
            n_steps=used,
        )

    def append(self, transition: SMDPTransition) -> List[NStepTransition]:
        if not isinstance(transition, SMDPTransition):
            raise TypeError("transition must be an SMDPTransition")
        self._queue.append(transition)
        emitted: List[NStepTransition] = []
        if transition.terminated or transition.truncated:
            while self._queue:
                emitted.append(self._aggregate(min(self.n_step, len(self._queue))))
                self._queue.popleft()
        elif len(self._queue) >= self.n_step:
            emitted.append(self._aggregate(self.n_step))
            self._queue.popleft()
        return emitted

    def flush(self) -> List[NStepTransition]:
        """Emit incomplete prefixes without changing their terminal flags."""

        emitted = []
        while self._queue:
            emitted.append(self._aggregate(min(self.n_step, len(self._queue))))
            self._queue.popleft()
        return emitted

    def state_dict(self) -> Dict[str, Any]:
        return {
            "version": self._STATE_VERSION,
            "n_step": self.n_step,
            "gamma_time": self.gamma_time,
            "queue": copy.deepcopy(list(self._queue)),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if int(state.get("version", -1)) != self._STATE_VERSION:
            raise ValueError("unsupported n-step accumulator state version")
        if int(state["n_step"]) != self.n_step:
            raise ValueError("n_step does not match checkpoint")
        if float(state["gamma_time"]) != self.gamma_time:
            raise ValueError("gamma_time does not match checkpoint")
        queue = list(state["queue"])
        if any(not isinstance(item, SMDPTransition) for item in queue):
            raise ValueError("checkpoint queue contains an invalid transition")
        if any(item.terminated or item.truncated for item in queue):
            raise ValueError("checkpoint queue cannot contain a completed boundary")
        if len(queue) >= self.n_step:
            raise ValueError("checkpoint queue is longer than an unflushed n-step prefix")
        self._queue = deque(copy.deepcopy(queue))


class EventBoundarySMDPAccumulator:
    """Propagate the next time-boundary return to every pending decision.

    PEAR may execute several scheduling transitions at ``delta_t == 0`` before
    the environment advances.  A fixed decision-count return can therefore
    stop before any completion or violation is observed.  This accumulator
    keeps those decisions pending until the first transition that advances
    time, then emits one return for every pending prefix.  The original
    one-step transition remains available through ``info`` so callers can keep
    the one-step DDQN loss alongside this auxiliary boundary loss.

    ``max_decisions`` is a defensive assertion.  If an environment does not
    advance time before the bound, training stops with evidence instead of
    silently changing the return definition.
    """

    _STATE_VERSION = 1

    def __init__(self, max_decisions: int, gamma_time: float) -> None:
        if max_decisions <= 0:
            raise ValueError("max_decisions must be positive")
        if not 0.0 <= gamma_time <= 1.0:
            raise ValueError("gamma_time must be in [0, 1]")
        self.max_decisions = int(max_decisions)
        self.gamma_time = float(gamma_time)
        self._queue: Deque[SMDPTransition] = deque()

    def __len__(self) -> int:
        return len(self._queue)

    def _aggregate(self, limit: int) -> NStepTransition:
        if not self._queue:
            raise RuntimeError("cannot aggregate an empty event-boundary queue")
        first = self._queue[0]
        reward = 0.0
        elapsed = 0
        used = 0
        final = first
        selected = []
        for transition in list(self._queue)[:limit]:
            selected.append(transition)
            reward += (self.gamma_time ** elapsed) * float(transition.reward)
            elapsed += int(transition.delta_t)
            final = transition
            used += 1
            if (transition.delta_t > 0 or transition.terminated
                    or transition.truncated):
                break
        return NStepTransition(
            state=first.state,
            action=first.action,
            reward=reward,
            next_state=final.next_state,
            delta_t=elapsed,
            terminated=final.terminated,
            truncated=final.truncated,
            info=_return_info(selected, self.gamma_time),
            discount=self.gamma_time ** elapsed,
            n_steps=used,
        )

    def append(self, transition: SMDPTransition) -> List[NStepTransition]:
        if not isinstance(transition, SMDPTransition):
            raise TypeError("transition must be an SMDPTransition")
        self._queue.append(transition)
        emitted: List[NStepTransition] = []
        boundary = (
            transition.delta_t > 0
            or transition.terminated
            or transition.truncated
        )
        if boundary:
            while self._queue:
                emitted.append(self._aggregate(len(self._queue)))
                self._queue.popleft()
        elif len(self._queue) >= self.max_decisions:
            raise RuntimeError(
                'event-boundary return exceeded max_decisions without '
                'advancing time')
        return emitted

    def flush(self) -> List[NStepTransition]:
        """Emit incomplete prefixes while preserving their boundary flags."""

        emitted = []
        while self._queue:
            emitted.append(self._aggregate(len(self._queue)))
            self._queue.popleft()
        return emitted

    def state_dict(self) -> Dict[str, Any]:
        return {
            "version": self._STATE_VERSION,
            "max_decisions": self.max_decisions,
            "gamma_time": self.gamma_time,
            "queue": copy.deepcopy(list(self._queue)),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if int(state.get("version", -1)) != self._STATE_VERSION:
            raise ValueError("unsupported event-boundary accumulator state version")
        if int(state["max_decisions"]) != self.max_decisions:
            raise ValueError("max_decisions does not match checkpoint")
        if float(state["gamma_time"]) != self.gamma_time:
            raise ValueError("gamma_time does not match checkpoint")
        queue = list(state["queue"])
        if any(not isinstance(item, SMDPTransition) for item in queue):
            raise ValueError("checkpoint queue contains an invalid transition")
        if any(item.delta_t > 0 or item.terminated or item.truncated
               for item in queue):
            raise ValueError(
                "checkpoint event-boundary queue contains a completed boundary")
        if len(queue) >= self.max_decisions:
            raise ValueError(
                "checkpoint event-boundary queue reached its emission bound")
        self._queue = deque(copy.deepcopy(queue))


def dqfd_margin_loss(
    q_values: Tensor,
    expert_actions: Tensor,
    *,
    is_demo: Optional[Tensor] = None,
    valid_mask: Optional[Tensor] = None,
    margin: float = 0.8,
    sample_weights: Optional[Tensor] = None,
    reduction: str = "mean",
) -> Tensor:
    """Large-margin supervised loss for demonstration transitions."""

    if q_values.ndim != 2:
        raise ValueError("q_values must have shape [batch, actions]")
    if margin < 0.0:
        raise ValueError("margin must be non-negative")
    batch_size, action_count = q_values.shape
    actions = torch.as_tensor(expert_actions, dtype=torch.long, device=q_values.device)
    if actions.shape != (batch_size,):
        raise ValueError("expert_actions must have shape [batch]")
    if torch.any(actions < 0) or torch.any(actions >= action_count):
        raise ValueError("expert action is out of range")

    if valid_mask is None:
        mask = torch.ones_like(q_values, dtype=torch.bool)
    else:
        mask = torch.as_tensor(valid_mask, dtype=torch.bool, device=q_values.device)
        if mask.shape != q_values.shape:
            raise ValueError("valid_mask must have the same shape as q_values")
    if torch.any(~mask.gather(1, actions.unsqueeze(1)).squeeze(1)):
        raise ValueError("expert action must be valid")

    if is_demo is None:
        demo_mask = torch.ones(batch_size, dtype=torch.bool, device=q_values.device)
    else:
        demo_mask = torch.as_tensor(is_demo, dtype=torch.bool, device=q_values.device)
        if demo_mask.shape != (batch_size,):
            raise ValueError("is_demo must have shape [batch]")

    margins = torch.full_like(q_values, float(margin))
    margins.scatter_(1, actions.unsqueeze(1), 0.0)
    competitors = (q_values + margins).masked_fill(~mask, -torch.inf)
    expert_q = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
    losses = (competitors.max(dim=1).values - expert_q).clamp_min(0.0)
    losses = torch.where(demo_mask, losses, torch.zeros_like(losses))

    if sample_weights is not None:
        weights = torch.as_tensor(sample_weights, dtype=q_values.dtype, device=q_values.device)
        if weights.shape != (batch_size,):
            raise ValueError("sample_weights must have shape [batch]")
        losses = losses * weights

    if reduction == "none":
        return losses
    if reduction == "sum":
        return losses.sum()
    if reduction != "mean":
        raise ValueError("reduction must be 'none', 'sum', or 'mean'")
    denominator = demo_mask.sum().clamp_min(1).to(q_values.dtype)
    return losses.sum() / denominator


def quantile_huber_loss(
    predicted_quantiles: Tensor,
    target_quantiles: Tensor,
    *,
    taus: Optional[Tensor] = None,
    kappa: float = 1.0,
    sample_weights: Optional[Tensor] = None,
    reduction: str = "mean",
) -> Tensor:
    """QR-DQN quantile Huber loss.

    The unreduced result has one value per batch item.  It averages over target
    quantiles and sums over predicted quantiles, matching the QR-DQN objective.
    """

    if predicted_quantiles.ndim != 2 or target_quantiles.ndim != 2:
        raise ValueError("quantiles must have shape [batch, num_quantiles]")
    if predicted_quantiles.shape[0] != target_quantiles.shape[0]:
        raise ValueError("predicted and target batch sizes must match")
    if kappa <= 0.0:
        raise ValueError("kappa must be positive")
    batch_size, num_predicted = predicted_quantiles.shape

    if taus is None:
        taus = (
            torch.arange(num_predicted, device=predicted_quantiles.device,
                         dtype=predicted_quantiles.dtype)
            + 0.5
        ) / num_predicted
    else:
        taus = torch.as_tensor(
            taus, dtype=predicted_quantiles.dtype, device=predicted_quantiles.device
        )
    if taus.shape == (num_predicted,):
        taus = taus.view(1, num_predicted, 1)
    elif taus.shape == (batch_size, num_predicted):
        taus = taus.unsqueeze(-1)
    else:
        raise ValueError("taus must have shape [N] or [batch, N]")

    delta = target_quantiles.unsqueeze(1) - predicted_quantiles.unsqueeze(2)
    abs_delta = delta.abs()
    huber = torch.where(
        abs_delta <= kappa,
        0.5 * delta.square(),
        kappa * (abs_delta - 0.5 * kappa),
    )
    quantile_weight = (taus - (delta.detach() < 0).to(taus.dtype)).abs()
    losses = (quantile_weight * huber / kappa).mean(dim=2).sum(dim=1)

    if sample_weights is not None:
        weights = torch.as_tensor(
            sample_weights, dtype=predicted_quantiles.dtype,
            device=predicted_quantiles.device,
        )
        if weights.shape != (batch_size,):
            raise ValueError("sample_weights must have shape [batch]")
        losses = losses * weights

    if reduction == "none":
        return losses
    if reduction == "sum":
        return losses.sum()
    if reduction == "mean":
        return losses.mean()
    raise ValueError("reduction must be 'none', 'sum', or 'mean'")


def double_q_target(
    rewards: Tensor,
    discounts: Tensor,
    terminated: Tensor,
    online_next: Tensor,
    target_next: Tensor,
    *,
    next_action_mask: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor]:
    """Build scalar or quantile Double-Q bootstrap targets.

    ``online_next`` and ``target_next`` are either ``[B, A]`` scalar Q values
    or ``[B, A, N]`` quantile distributions.  Online expectations select the
    action and the target network evaluates it.  Truncation is intentionally
    absent: time-limit transitions bootstrap; callers suppress bootstrapping
    only by setting ``terminated``.  Rows with no legal action also do not
    bootstrap and return selected action ``-1``.
    """

    if online_next.ndim not in (2, 3) or target_next.ndim != online_next.ndim:
        raise ValueError("next values must both have shape [B,A] or [B,A,N]")
    if online_next.shape != target_next.shape:
        raise ValueError("online and target next values must have matching shapes")
    batch_size, action_count = online_next.shape[:2]
    device = online_next.device
    dtype = online_next.dtype
    rewards = torch.as_tensor(rewards, dtype=dtype, device=device)
    discounts = torch.as_tensor(discounts, dtype=dtype, device=device)
    terminated = torch.as_tensor(terminated, dtype=torch.bool, device=device)
    if rewards.shape != (batch_size,) or discounts.shape != (batch_size,):
        raise ValueError("rewards and discounts must have shape [batch]")
    if terminated.shape != (batch_size,):
        raise ValueError("terminated must have shape [batch]")

    if next_action_mask is None:
        mask = torch.ones((batch_size, action_count), dtype=torch.bool, device=device)
    else:
        mask = torch.as_tensor(next_action_mask, dtype=torch.bool, device=device)
        if mask.shape != (batch_size, action_count):
            raise ValueError("next_action_mask must have shape [batch, actions]")

    online_expectation = online_next if online_next.ndim == 2 else online_next.mean(dim=-1)
    has_action = mask.any(dim=1)
    masked_expectation = online_expectation.masked_fill(~mask, -torch.inf)
    selected_actions = masked_expectation.argmax(dim=1)
    safe_actions = torch.where(has_action, selected_actions, torch.zeros_like(selected_actions))
    batch_indices = torch.arange(batch_size, device=device)
    selected_target = target_next[batch_indices, safe_actions]
    bootstrap = (~terminated & has_action).to(dtype)

    if online_next.ndim == 2:
        targets = rewards + discounts * bootstrap * selected_target
    else:
        targets = rewards.unsqueeze(1) + (
            discounts * bootstrap
        ).unsqueeze(1) * selected_target
    selected_actions = torch.where(
        has_action, selected_actions, torch.full_like(selected_actions, -1)
    )
    return targets, selected_actions


def double_component_q_target(
    job_rewards: Tensor,
    violation_rewards: Tensor,
    discounts: Tensor,
    terminated: Tensor,
    online_next: Tensor,
    target_next: Tensor,
    *,
    completion_reward_coef: float = 1.0,
    violation_coef: float = 1.0,
    next_action_mask: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor]:
    """Build Double-Q targets for coupled jobs/violations value heads.

    A single action is selected from the scalarized online value and that same
    action indexes both target heads. Rows without legal actions do not
    bootstrap and return selected action ``-1``.
    """

    if online_next.ndim != 3 or online_next.shape[-1] != 2:
        raise ValueError("component next values must have shape [B,A,2]")
    if target_next.shape != online_next.shape:
        raise ValueError("online and target component values must match")
    batch_size, action_count, _ = online_next.shape
    device = online_next.device
    dtype = online_next.dtype
    job_rewards = torch.as_tensor(job_rewards, dtype=dtype, device=device)
    violation_rewards = torch.as_tensor(
        violation_rewards, dtype=dtype, device=device)
    discounts = torch.as_tensor(discounts, dtype=dtype, device=device)
    terminated = torch.as_tensor(terminated, dtype=torch.bool, device=device)
    for name, values in (
        ("job_rewards", job_rewards),
        ("violation_rewards", violation_rewards),
        ("discounts", discounts),
        ("terminated", terminated),
    ):
        if values.shape != (batch_size,):
            raise ValueError(f"{name} must have shape [batch]")
    if next_action_mask is None:
        mask = torch.ones(
            (batch_size, action_count), dtype=torch.bool, device=device)
    else:
        mask = torch.as_tensor(
            next_action_mask, dtype=torch.bool, device=device)
        if mask.shape != (batch_size, action_count):
            raise ValueError("next_action_mask must have shape [batch, actions]")

    online_scalar = (
        float(completion_reward_coef) * online_next[..., 0]
        - float(violation_coef) * online_next[..., 1])
    has_action = mask.any(dim=1)
    selected_actions = online_scalar.masked_fill(~mask, -torch.inf).argmax(dim=1)
    safe_actions = torch.where(
        has_action, selected_actions, torch.zeros_like(selected_actions))
    batch_indices = torch.arange(batch_size, device=device)
    selected_target = target_next[batch_indices, safe_actions]
    bootstrap = (~terminated & has_action).to(dtype)
    component_rewards = torch.stack((job_rewards, violation_rewards), dim=1)
    targets = component_rewards + (
        discounts * bootstrap).unsqueeze(1) * selected_target
    selected_actions = torch.where(
        has_action, selected_actions, torch.full_like(selected_actions, -1))
    return targets, selected_actions


__all__ = [
    "NoisyLinear",
    "masked_dueling_aggregation",
    "ReplayKey",
    "ReplayBatch",
    "ReplayBuffer",
    "UniformReplayBuffer",
    "PrioritizedReplayBuffer",
    "SMDPTransition",
    "NStepTransition",
    "NStepSMDPAccumulator",
    "EventBoundarySMDPAccumulator",
    "dqfd_margin_loss",
    "quantile_huber_loss",
    "double_q_target",
    "double_component_q_target",
]
