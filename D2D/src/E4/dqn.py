"""Candidate-scoring DQN baselines for the exact E4 action contract.

This module intentionally implements only three controlled value-learning
variants: DQN, Double DQN, and Dueling Double DQN.  They share one feature
schema, network width, uniform replay, exploration schedule, loss, and target
update contract.  The transition discount is supplied by ``E4RLAdapter`` and
is never recomputed here.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import math
import random
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from src.DQN.rainbow_components import UniformReplayBuffer

from .pn_gat import E4PNGATConfig, E4PNGATCore, PNGraphTensorBatch
from .pn_graph import PNGraphProjector
from .pn_rl import (
    LearnedRLState,
    LearnedTensorBatch,
    batch_learned_states,
    compact_state_nbytes,
    encoder_contract,
    normalize_encoder,
    project_observation,
    project_transition_states,
    replay_memory_adjacent_reuse_estimate,
    replay_memory_upper_bound,
)
from .rl_adapter import RLObservation, RLStage, RLTransition
from .rl_features import (
    CANDIDATE_FEATURE_DIM,
    E4_RL_FEATURE_SCHEMA_SHA256,
    E4FeatureContext,
    PackedRLState,
    RaggedCandidateBatch,
    STATE_FEATURE_DIM,
    batch_packed_states,
    pack_observation,
)


E4_DQN_CHECKPOINT_FORMAT = "e4-candidate-dqn-checkpoint-v2"
E4_DQN_ALGORITHMS = ("dqn", "ddqn", "dueling-ddqn")


@dataclass(frozen=True)
class E4DQNConfig:
    """One-factor algorithm ladder with shared optimization settings."""

    algorithm: str = "dqn"
    encoder: str = "mlp"
    hidden_dim: int = 128
    replay_capacity: int = 100_000
    replay_memory_limit_bytes: int = 24 * 1024 ** 3
    batch_size: int = 64
    learning_starts: int = 1_000
    learning_rate: float = 3e-4
    huber_beta: float = 1.0
    max_grad_norm: float = 10.0
    target_update_interval: int = 1_000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_transitions: int = 100_000
    seed: int = 0

    def __post_init__(self) -> None:
        if self.algorithm not in E4_DQN_ALGORITHMS:
            raise ValueError(f"unsupported E4 DQN algorithm: {self.algorithm!r}")
        object.__setattr__(self, "encoder", normalize_encoder(self.encoder))
        for name in (
                "hidden_dim", "replay_capacity", "batch_size",
                "replay_memory_limit_bytes",
                "learning_starts", "target_update_interval",
                "epsilon_decay_transitions"):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.learning_starts > self.replay_capacity:
            raise ValueError("learning_starts must not exceed replay_capacity")
        if self.batch_size > self.replay_capacity:
            raise ValueError("batch_size must not exceed replay_capacity")
        for name in ("learning_rate", "huber_beta", "max_grad_norm"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("epsilon_start", "epsilon_end"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if int(self.seed) < 0:
            raise ValueError("seed must be non-negative")

    @property
    def double_q(self) -> bool:
        return self.algorithm in {"ddqn", "dueling-ddqn"}

    @property
    def dueling(self) -> bool:
        return self.algorithm == "dueling-ddqn"

    @property
    def factor_signature(self) -> tuple[bool, bool]:
        return self.double_q, self.dueling


@dataclass(frozen=True)
class DQNReplayTransition:
    """Identity-safe model payload with an opaque support digest for auditing."""

    state: LearnedRLState
    action: int
    reward: float
    next_state: LearnedRLState
    discount: float
    terminated: bool = False
    truncated: bool = False

    def __post_init__(self) -> None:
        action = int(self.action)
        reward = float(self.reward)
        discount = float(self.discount)
        if self.state.num_candidates <= 0:
            raise ValueError("a replayed decision state must have legal candidates")
        if not 0 <= action < self.state.num_candidates:
            raise ValueError("replay action is outside its ragged candidate segment")
        if not math.isfinite(reward):
            raise ValueError("replay reward must be finite")
        if not math.isfinite(discount) or not 0.0 <= discount <= 1.0:
            raise ValueError("adapter-supplied discount must be in [0, 1]")
        if self.terminated and self.truncated:
            raise ValueError("a replay transition cannot terminate and truncate")
        if (self.terminated or self.truncated) and discount != 0.0:
            raise ValueError("closed E4 transitions must carry zero bootstrap discount")
        object.__setattr__(self, "action", action)
        object.__setattr__(self, "reward", reward)
        object.__setattr__(self, "discount", discount)

    @classmethod
    def from_adapter(
            cls, transition: RLTransition,
            feature_context: E4FeatureContext, *, encoder: str = "mlp",
            pn_projector: PNGraphProjector | None = None) -> "DQNReplayTransition":
        if not transition.observation.controllable or not transition.actor_loss_mask:
            raise ValueError("DQN replay accepts controllable E4 decisions only")
        return cls(
            state=project_observation(
                transition.observation, feature_context,
                encoder=encoder, pn_projector=pn_projector),
            action=transition.action_index,
            reward=transition.reward,
            next_state=project_observation(
                transition.next_observation, feature_context,
                encoder=encoder, pn_projector=pn_projector),
            discount=transition.discount,
            terminated=transition.terminated,
            truncated=transition.truncated,
        )


@dataclass(frozen=True)
class E4DQNUpdate:
    update: int
    loss: float
    q_mean: float
    target_mean: float
    absolute_td_mean: float
    grad_norm: float


class E4CandidateQNetwork(nn.Module):
    """Shared state/candidate encoder producing one score per legal candidate."""

    def __init__(self, hidden_dim: int = 128, *, dueling: bool = False) -> None:
        super().__init__()
        hidden = int(hidden_dim)
        if hidden <= 0:
            raise ValueError("hidden_dim must be positive")
        self.hidden_dim = hidden
        self.dueling = bool(dueling)
        self.state_encoder = nn.Sequential(
            nn.Linear(STATE_FEATURE_DIM, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.candidate_encoder = nn.Sequential(
            nn.Linear(CANDIDATE_FEATURE_DIM, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.advantage_head = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.value_head: Optional[nn.Module]
        if self.dueling:
            self.value_head = nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, 1),
            )
        else:
            self.value_head = None

    def forward(self, batch: RaggedCandidateBatch) -> Tensor:
        states = self.state_encoder(batch.state_features)
        if batch.num_candidates == 0:
            return batch.candidate_features.new_empty((0,))
        if batch.candidate_owners.ndim != 1:
            raise ValueError("candidate_owners must be one-dimensional")
        if int(batch.candidate_owners.min()) < 0 or int(
                batch.candidate_owners.max()) >= batch.batch_size:
            raise ValueError("candidate owner index is outside the state batch")
        candidates = self.candidate_encoder(batch.candidate_features)
        owner_states = states.index_select(0, batch.candidate_owners)
        advantages = self.advantage_head(torch.cat(
            (owner_states, candidates), dim=-1)).squeeze(-1)
        if self.value_head is None:
            return advantages

        values = self.value_head(states).squeeze(-1)
        sums = advantages.new_zeros(batch.batch_size)
        counts = advantages.new_zeros(batch.batch_size)
        sums.index_add_(0, batch.candidate_owners, advantages)
        counts.index_add_(
            0, batch.candidate_owners, torch.ones_like(advantages))
        means = sums / counts.clamp_min(1.0)
        return (
            values.index_select(0, batch.candidate_owners)
            + advantages
            - means.index_select(0, batch.candidate_owners)
        )


class E4PNCandidateQNetwork(nn.Module):
    """PN-GAT Q scorer over the exact ragged candidate support."""

    def __init__(self, hidden_dim: int = 128, *, dueling: bool = False) -> None:
        super().__init__()
        hidden_dim = int(hidden_dim)
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        self.hidden_dim = hidden_dim
        self.dueling = bool(dueling)
        self.core = E4PNGATCore(E4PNGATConfig(
            hidden_dim=hidden_dim,
            latent_dim=hidden_dim,
            message_layers=2,
            candidate_hidden_dim=hidden_dim,
            value_hidden_dim=hidden_dim,
        ))

    @property
    def specification(self) -> dict[str, Any]:
        return {
            "format": "e4-pn-gat-candidate-q-v1",
            "encoder": "pn-gat",
            "hidden_dim": self.hidden_dim,
            "dueling": self.dueling,
            "pn_gat": self.core.checkpoint_spec(topology_sha256=None),
        }

    def forward(self, batch: PNGraphTensorBatch) -> Tensor:
        output = self.core(batch)
        advantages = output.candidate_logits
        if not self.dueling or not advantages.numel():
            return advantages
        sums = advantages.new_zeros(batch.batch_size)
        counts = advantages.new_zeros(batch.batch_size)
        sums.index_add_(0, batch.candidate_owners, advantages)
        counts.index_add_(
            0, batch.candidate_owners, torch.ones_like(advantages))
        means = sums / counts.clamp_min(1.0)
        return (
            output.state_values.index_select(0, batch.candidate_owners)
            + advantages
            - means.index_select(0, batch.candidate_owners))


def make_candidate_q_network(
        encoder: str, hidden_dim: int, *, dueling: bool
        ) -> E4CandidateQNetwork | E4PNCandidateQNetwork:
    return (
        E4PNCandidateQNetwork(hidden_dim, dueling=dueling)
        if normalize_encoder(encoder) == "pn-gat"
        else E4CandidateQNetwork(hidden_dim, dueling=dueling))


def ragged_selected_values(
        q_values: Tensor, offsets: Tensor,
        local_actions: Tensor) -> Tensor:
    """Gather one local action per non-empty ragged state with gradients."""

    if offsets.ndim != 1 or local_actions.ndim != 1:
        raise ValueError("offsets and local_actions must be one-dimensional")
    if offsets.numel() != local_actions.numel() + 1:
        raise ValueError("ragged offset count does not match action batch")
    selected = []
    for row, action_value in enumerate(local_actions.tolist()):
        start = int(offsets[row])
        end = int(offsets[row + 1])
        action = int(action_value)
        if not 0 <= action < end - start:
            raise ValueError("local action is outside its ragged candidate segment")
        selected.append(q_values[start + action])
    return torch.stack(selected)


def ragged_bootstrap_values(
        online_q: Tensor, target_q: Tensor, offsets: Tensor, *,
        double_q: bool) -> tuple[Tensor, Tensor]:
    """Return target values and local greedy actions, safely handling empty rows."""

    if online_q.ndim != 1 or target_q.shape != online_q.shape:
        raise ValueError("online and target Q values must be matching vectors")
    if offsets.ndim != 1 or offsets.numel() < 2:
        raise ValueError("offsets must delimit at least one state")
    if int(offsets[0]) != 0 or int(offsets[-1]) != online_q.numel():
        raise ValueError("offsets do not cover the concatenated Q values")
    source = online_q if bool(double_q) else target_q
    values = target_q.new_zeros(offsets.numel() - 1)
    actions = torch.full(
        (offsets.numel() - 1,), -1, dtype=torch.long,
        device=target_q.device)
    for row in range(offsets.numel() - 1):
        start = int(offsets[row])
        end = int(offsets[row + 1])
        if start == end:
            continue
        local = source[start:end].argmax()
        actions[row] = local
        values[row] = target_q[start + int(local)]
    return values, actions


def smdp_td_targets(
        rewards: Tensor, discounts: Tensor,
        bootstrap_values: Tensor) -> Tensor:
    """Apply the adapter-supplied total discount exactly once."""

    if rewards.shape != discounts.shape or rewards.shape != bootstrap_values.shape:
        raise ValueError("reward, discount, and bootstrap vectors must match")
    return rewards + discounts * bootstrap_values


class E4DQNTrainer:
    """Small, checkpointable value learner over exact E4 candidates."""

    def __init__(
            self, config: E4DQNConfig,
            feature_context: E4FeatureContext,
            device: torch.device | str = "cpu", *,
            topology_sha256: Sequence[str] = ()) -> None:
        self.config = config
        if not isinstance(feature_context, E4FeatureContext):
            raise TypeError("E4DQNTrainer requires an E4FeatureContext")
        self.feature_context = feature_context
        self.device = torch.device(device)
        self.encoder_contract = encoder_contract(
            config.encoder,
            topology_sha256=tuple(str(value) for value in topology_sha256))
        fork_devices = (
            list(range(torch.cuda.device_count()))
            if torch.cuda.is_available() else [])
        with torch.random.fork_rng(devices=fork_devices):
            torch.manual_seed(config.seed)
            online = make_candidate_q_network(
                config.encoder, config.hidden_dim, dueling=config.dueling)
        self.online = online.to(self.device)
        self.target = copy.deepcopy(self.online).to(self.device)
        self.target.eval()
        self.target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(
            self.online.parameters(), lr=config.learning_rate)
        self.replay = UniformReplayBuffer(
            config.replay_capacity, seed=config.seed + 97)
        self.exploration_rng = random.Random(config.seed + 17011)
        self.transitions_seen = 0
        self.updates = 0
        self._replay_tail_state: LearnedRLState | None = None
        self._replay_tail_digest: str | None = None
        self.maximum_state_nbytes = 0
        self.replay_memory_estimate_bytes = 0
        self.replay_memory_reuse_estimate_bytes = 0
        self.topology_nbytes_by_sha256: dict[str, int] = {}

    @property
    def epsilon(self) -> float:
        fraction = min(
            1.0,
            self.transitions_seen / float(self.config.epsilon_decay_transitions),
        )
        return self.config.epsilon_start + fraction * (
            self.config.epsilon_end - self.config.epsilon_start)

    def _random_hierarchical_action(self, observation: RLObservation) -> int:
        candidates = observation.candidates
        job_groups = sorted({candidate.job_group for candidate in candidates})
        if not job_groups or job_groups[0] < 0:
            raise ValueError("controllable candidates lack Job groups")
        job_group = self.exploration_rng.choice(job_groups)
        job_indices = [
            index for index, candidate in enumerate(candidates)
            if candidate.job_group == job_group]
        if observation.stage == RLStage.PLACEMENT:
            return self.exploration_rng.choice(job_indices)
        if observation.stage != RLStage.OPERATION:
            raise ValueError("DQN action selection requires a controllable stage")
        operation_groups = sorted({
            candidates[index].operation_group for index in job_indices})
        if not operation_groups or operation_groups[0] < 0:
            raise ValueError("operation candidates lack operation groups")
        operation_group = self.exploration_rng.choice(operation_groups)
        operation_indices = [
            index for index in job_indices
            if candidates[index].operation_group == operation_group]
        return self.exploration_rng.choice(operation_indices)

    @torch.no_grad()
    def q_values(
            self, observation: RLObservation, *,
            pn_projector: PNGraphProjector | None = None) -> np.ndarray:
        state = project_observation(
            observation, self.feature_context,
            encoder=self.config.encoder, pn_projector=pn_projector)
        if state.num_candidates <= 0:
            raise ValueError("DQN cannot score a non-controllable observation")
        batch = batch_learned_states((state,), self.device)
        was_training = self.online.training
        self.online.eval()
        values = self.online(batch).detach().cpu().numpy().copy()
        self.online.train(was_training)
        return values

    def select_action(
            self, observation: RLObservation, *,
            explore: bool = True,
            pn_projector: PNGraphProjector | None = None) -> int:
        """Select an exact candidate index without mutating E4 or replay."""

        if not observation.controllable:
            raise ValueError("DQN requires a placement or operation observation")
        values = self.q_values(observation, pn_projector=pn_projector)
        greedy = int(np.argmax(values))
        if explore and self.exploration_rng.random() < self.epsilon:
            return self._random_hierarchical_action(observation)
        return greedy

    def add_transition(
            self, transition: RLTransition, *,
            pn_projector: PNGraphProjector | None = None) -> DQNReplayTransition:
        if not transition.observation.controllable or not transition.actor_loss_mask:
            raise ValueError("DQN replay accepts controllable E4 decisions only")
        state, next_state = project_transition_states(
            transition, self.feature_context,
            encoder=self.config.encoder, pn_projector=pn_projector,
            previous_next_state=self._replay_tail_state,
            previous_next_digest=self._replay_tail_digest)
        packed = DQNReplayTransition(
            state=state,
            action=transition.action_index,
            reward=transition.reward,
            next_state=next_state,
            discount=transition.discount,
            terminated=transition.terminated,
            truncated=transition.truncated)
        self.add_packed_transition(packed)
        self._replay_tail_state = next_state
        self._replay_tail_digest = transition.next_observation.state_digest
        return packed

    def add_packed_transition(self, transition: DQNReplayTransition) -> None:
        if not isinstance(transition, DQNReplayTransition):
            raise TypeError("replay accepts DQNReplayTransition values")
        self.maximum_state_nbytes = max(
            self.maximum_state_nbytes,
            compact_state_nbytes(transition.state),
            compact_state_nbytes(transition.next_state))
        for row in (transition.state, transition.next_state):
            topology = getattr(row, "topology", None)
            if topology is not None:
                self.topology_nbytes_by_sha256[
                    str(topology.topology_sha256)] = int(row.topology_nbytes)
        estimate = replay_memory_upper_bound(
            replay_capacity=self.config.replay_capacity,
            maximum_state_nbytes=self.maximum_state_nbytes,
            topology_nbytes=sum(self.topology_nbytes_by_sha256.values()))
        if estimate > self.config.replay_memory_limit_bytes:
            raise MemoryError(
                "projected replay memory upper bound exceeds configured limit: "
                f"{estimate} > {self.config.replay_memory_limit_bytes}")
        self.replay_memory_estimate_bytes = estimate
        self.replay_memory_reuse_estimate_bytes = (
            replay_memory_adjacent_reuse_estimate(
                replay_capacity=self.config.replay_capacity,
                maximum_state_nbytes=self.maximum_state_nbytes,
                topology_nbytes=sum(
                    self.topology_nbytes_by_sha256.values())))
        self.replay.add(transition)
        self.transitions_seen += 1

    def _network_values(
            self, network: E4CandidateQNetwork | E4PNCandidateQNetwork,
            states: Sequence[LearnedRLState]
            ) -> tuple[Tensor, LearnedTensorBatch]:
        batch = batch_learned_states(tuple(states), self.device)
        return network(batch), batch

    def _loss(
            self, transitions: Sequence[DQNReplayTransition]
            ) -> tuple[Tensor, Tensor, Tensor]:
        states = [transition.state for transition in transitions]
        next_states = [transition.next_state for transition in transitions]
        actions = torch.as_tensor(
            [transition.action for transition in transitions],
            dtype=torch.long, device=self.device)
        rewards = torch.as_tensor(
            [transition.reward for transition in transitions],
            dtype=torch.float32, device=self.device)
        discounts = torch.as_tensor(
            [transition.discount for transition in transitions],
            dtype=torch.float32, device=self.device)

        current_all, current_batch = self._network_values(self.online, states)
        current = ragged_selected_values(
            current_all, current_batch.candidate_offsets, actions)
        next_batch = batch_learned_states(tuple(next_states), self.device)
        with torch.no_grad():
            target_next = self.target(next_batch)
            online_next = (
                self.online(next_batch)
                if self.config.double_q else target_next)
            bootstrap, _ = ragged_bootstrap_values(
                online_next, target_next, next_batch.candidate_offsets,
                double_q=self.config.double_q)
            targets = smdp_td_targets(rewards, discounts, bootstrap)
        loss = F.smooth_l1_loss(
            current, targets, beta=self.config.huber_beta, reduction="mean")
        return loss, current, targets

    def learn(self) -> Optional[E4DQNUpdate]:
        if len(self.replay) < max(
                self.config.learning_starts, self.config.batch_size):
            return None
        batch = self.replay.sample(self.config.batch_size)
        transitions = tuple(batch.transitions)
        if any(not isinstance(item, DQNReplayTransition) for item in transitions):
            raise TypeError("replay checkpoint contains a non-DQN transition")
        loss, current, targets = self._loss(transitions)
        if not torch.isfinite(loss):
            raise FloatingPointError("E4 DQN loss is non-finite")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.online.parameters(), self.config.max_grad_norm)
        if not bool(torch.isfinite(torch.as_tensor(grad_norm))):
            raise FloatingPointError("E4 DQN gradient norm is non-finite")
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.config.target_update_interval == 0:
            self.hard_update_target()
        absolute_td = (targets.detach() - current.detach()).abs()
        return E4DQNUpdate(
            update=self.updates,
            loss=float(loss.detach().item()),
            q_mean=float(current.detach().mean().item()),
            target_mean=float(targets.detach().mean().item()),
            absolute_td_mean=float(absolute_td.mean().item()),
            grad_norm=float(torch.as_tensor(grad_norm).detach().item()),
        )

    def hard_update_target(self) -> None:
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.target.requires_grad_(False)

    def state_dict(self) -> dict[str, Any]:
        return {
            "format": E4_DQN_CHECKPOINT_FORMAT,
            "config": asdict(self.config),
            "encoder_contract": self.encoder_contract,
            "network_specification": (
                self.online.specification
                if isinstance(self.online, E4PNCandidateQNetwork)
                else {
                    "format": "e4-mlp-candidate-q-v1",
                    "encoder": "mlp",
                    "hidden_dim": self.online.hidden_dim,
                    "dueling": self.online.dueling,
                }),
            "feature_schema_sha256": E4_RL_FEATURE_SCHEMA_SHA256,
            "feature_context_sha256": self.feature_context.semantic_sha256,
            "online": self.online.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "replay": self.replay.state_dict(),
            "transitions_seen": self.transitions_seen,
            "updates": self.updates,
            "replay_tail_state": self._replay_tail_state,
            "replay_tail_digest": self._replay_tail_digest,
            "maximum_state_nbytes": self.maximum_state_nbytes,
            "replay_memory_estimate_bytes": self.replay_memory_estimate_bytes,
            "replay_memory_reuse_estimate_bytes": (
                self.replay_memory_reuse_estimate_bytes),
            "topology_nbytes_by_sha256": dict(
                self.topology_nbytes_by_sha256),
            "exploration_rng_state": self.exploration_rng.getstate(),
            "torch_rng_state": torch.get_rng_state().clone(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("format") != E4_DQN_CHECKPOINT_FORMAT:
            raise ValueError("unsupported E4 DQN checkpoint format")
        if state.get("config") != asdict(self.config):
            raise ValueError("DQN checkpoint configuration mismatch")
        if state.get("encoder_contract") != self.encoder_contract:
            raise ValueError("DQN checkpoint encoder/topology contract mismatch")
        expected_network = (
            self.online.specification
            if isinstance(self.online, E4PNCandidateQNetwork)
            else {
                "format": "e4-mlp-candidate-q-v1",
                "encoder": "mlp",
                "hidden_dim": self.online.hidden_dim,
                "dueling": self.online.dueling,
            })
        if state.get("network_specification") != expected_network:
            raise ValueError("DQN checkpoint network specification mismatch")
        if state.get("feature_schema_sha256") != E4_RL_FEATURE_SCHEMA_SHA256:
            raise ValueError("DQN checkpoint feature schema mismatch")
        if state.get("feature_context_sha256") != self.feature_context.semantic_sha256:
            raise ValueError("DQN checkpoint DAG feature context mismatch")
        self.online.load_state_dict(state["online"])
        self.target.load_state_dict(state["target"])
        self.target.eval()
        self.target.requires_grad_(False)
        self.optimizer.load_state_dict(state["optimizer"])
        for optimizer_state in self.optimizer.state.values():
            for name, value in optimizer_state.items():
                if torch.is_tensor(value):
                    optimizer_state[name] = value.to(self.device)
        self.replay.load_state_dict(state["replay"])
        transitions_seen = int(state["transitions_seen"])
        updates = int(state["updates"])
        if transitions_seen < 0 or updates < 0:
            raise ValueError("DQN checkpoint counters must be non-negative")
        if transitions_seen < len(self.replay):
            raise ValueError("DQN checkpoint replay exceeds transition counter")
        self.transitions_seen = transitions_seen
        self.updates = updates
        self._replay_tail_state = state.get("replay_tail_state")
        self._replay_tail_digest = state.get("replay_tail_digest")
        self.maximum_state_nbytes = int(state.get("maximum_state_nbytes", -1))
        self.replay_memory_estimate_bytes = int(
            state.get("replay_memory_estimate_bytes", -1))
        self.replay_memory_reuse_estimate_bytes = int(
            state.get("replay_memory_reuse_estimate_bytes", -1))
        self.topology_nbytes_by_sha256 = {
            str(key): int(value) for key, value in dict(
                state.get("topology_nbytes_by_sha256", {})).items()}
        if min(
                self.maximum_state_nbytes,
                self.replay_memory_estimate_bytes,
                self.replay_memory_reuse_estimate_bytes) < 0:
            raise ValueError("DQN checkpoint replay memory accounting is invalid")
        if any(len(key) != 64 or value < 0 for key, value in
               self.topology_nbytes_by_sha256.items()):
            raise ValueError("DQN checkpoint topology memory accounting is invalid")
        if self.transitions_seen:
            expected_memory = replay_memory_upper_bound(
                replay_capacity=self.config.replay_capacity,
                maximum_state_nbytes=self.maximum_state_nbytes,
                topology_nbytes=sum(self.topology_nbytes_by_sha256.values()))
            if expected_memory != self.replay_memory_estimate_bytes:
                raise ValueError("DQN checkpoint replay memory estimate mismatch")
            expected_reuse = replay_memory_adjacent_reuse_estimate(
                replay_capacity=self.config.replay_capacity,
                maximum_state_nbytes=self.maximum_state_nbytes,
                topology_nbytes=sum(self.topology_nbytes_by_sha256.values()))
            if expected_reuse != self.replay_memory_reuse_estimate_bytes:
                raise ValueError("DQN checkpoint replay reuse estimate mismatch")
        if self.replay_memory_estimate_bytes > self.config.replay_memory_limit_bytes:
            raise ValueError("DQN checkpoint exceeds replay memory limit")
        self.exploration_rng.setstate(state["exploration_rng_state"])
        torch.set_rng_state(torch.as_tensor(
            state["torch_rng_state"], dtype=torch.uint8, device="cpu"))


__all__ = [
    "DQNReplayTransition",
    "E4CandidateQNetwork",
    "E4PNCandidateQNetwork",
    "E4DQNConfig",
    "E4DQNTrainer",
    "E4DQNUpdate",
    "E4_DQN_ALGORITHMS",
    "E4_DQN_CHECKPOINT_FORMAT",
    "ragged_bootstrap_values",
    "ragged_selected_values",
    "make_candidate_q_network",
    "smdp_td_targets",
]
