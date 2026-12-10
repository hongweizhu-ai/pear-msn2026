"""Persistent spawn workers for synchronous E4 rollout collection."""

from __future__ import annotations

import multiprocessing as mp
import os
import time
import traceback
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .actor_critic import OnPolicyRollout


PARALLEL_ROLLOUT_FORMAT = "e4-persistent-rollout-workers-v1"
PARALLEL_ROLLOUT_START_METHOD = "spawn"
WORKER_THREAD_ENVIRONMENT = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


class ParallelRolloutError(RuntimeError):
    """Raised when a persistent rollout worker violates its contract."""


def merge_on_policy_rollouts(
        rollouts: Sequence[OnPolicyRollout]) -> OnPolicyRollout:
    """Merge deterministic slot rollouts without joining trajectory groups."""
    rows = tuple(rollouts)
    if not rows:
        raise ValueError("at least one worker rollout is required")
    states: list[Any] = []
    supports: list[tuple[int, ...]] = []
    support_digests: list[str] = []
    env_indices: list[np.ndarray] = []
    env_offset = 0
    for rollout in rows:
        states.extend(rollout.states)
        supports.extend(rollout.support_indices)
        support_digests.extend(rollout.support_digests)
        env_indices.append(rollout.env_indices + env_offset)
        env_offset += len(rollout.last_values)

    def concatenate(name: str) -> np.ndarray:
        return np.concatenate([
            np.asarray(getattr(rollout, name)) for rollout in rows])

    return OnPolicyRollout(
        states=tuple(states),
        actions=concatenate("actions"),
        old_log_probs=concatenate("old_log_probs"),
        rewards=concatenate("rewards"),
        values=concatenate("values"),
        discounts=concatenate("discounts"),
        delta_t=concatenate("delta_t"),
        env_indices=np.concatenate(env_indices),
        last_values=concatenate("last_values"),
        actor_loss_masks=concatenate("actor_loss_masks"),
        anchor_actions=concatenate("anchor_actions"),
        support_indices=tuple(supports),
        support_digests=tuple(support_digests),
    )


def _error_payload(slot_id: int, command: str, exc: BaseException):
    return {
        "ok": False,
        "slot_id": int(slot_id),
        "command": str(command),
        "error_type": type(exc).__name__,
        "error": str(exc),
        "traceback": traceback.format_exc(),
    }


def _rollout_worker(
        connection: Any, slot_id: int,
        initializer: Callable[[int, Any], Any], init_payload: Any,
        handler: Callable[[Any, str, Any], Any], worker_threads: int) -> None:
    command = "START"
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        for name in WORKER_THREAD_ENVIRONMENT:
            os.environ[name] = str(worker_threads)
        import torch
        torch.set_num_threads(int(worker_threads))
        try:
            torch.set_num_interop_threads(int(worker_threads))
        except RuntimeError:
            if torch.get_num_interop_threads() != int(worker_threads):
                raise
        state = initializer(int(slot_id), init_payload)
        connection.send({
            "ok": True,
            "slot_id": int(slot_id),
            "command": command,
            "payload": {"pid": os.getpid()},
        })
        while True:
            command, payload = connection.recv()
            command = str(command)
            if command == "CLOSE":
                connection.send({
                    "ok": True,
                    "slot_id": int(slot_id),
                    "command": command,
                    "payload": None,
                })
                break
            response = handler(state, command, payload)
            connection.send({
                "ok": True,
                "slot_id": int(slot_id),
                "command": command,
                "payload": response,
            })
    except EOFError:
        pass
    except BaseException as exc:
        try:
            connection.send(_error_payload(slot_id, command, exc))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        connection.close()


class PersistentRolloutWorkers:
    """One persistent CPU process per deterministic rollout slot."""

    def __init__(
            self, initializer: Callable[[int, Any], Any],
            init_payloads: Sequence[Any],
            handler: Callable[[Any, str, Any], Any], *,
            start_method: str = PARALLEL_ROLLOUT_START_METHOD,
            request_timeout_seconds: float = 600.0,
            worker_threads: int = 1) -> None:
        payloads = tuple(init_payloads)
        if not payloads:
            raise ValueError("persistent rollout workers require at least one slot")
        if float(request_timeout_seconds) <= 0.0:
            raise ValueError("request_timeout_seconds must be positive")
        if int(worker_threads) <= 0:
            raise ValueError("worker_threads must be positive")
        self.initializer = initializer
        self.init_payloads = payloads
        self.handler = handler
        self.start_method = str(start_method)
        self.request_timeout_seconds = float(request_timeout_seconds)
        self.worker_threads = int(worker_threads)
        self.worker_count = len(payloads)
        self._context = mp.get_context(self.start_method)
        self._connections: list[Any] = []
        self.processes: list[Any] = []
        self.worker_pids: tuple[int, ...] = ()
        self._closed = False
        try:
            self._start()
        except BaseException:
            self.close(force=True)
            raise

    def _start(self) -> None:
        previous = {
            name: os.environ.get(name)
            for name in ("CUDA_VISIBLE_DEVICES", *WORKER_THREAD_ENVIRONMENT)
        }
        try:
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            for name in WORKER_THREAD_ENVIRONMENT:
                os.environ[name] = str(self.worker_threads)
            for slot_id, payload in enumerate(self.init_payloads):
                parent, child = self._context.Pipe(duplex=True)
                process = self._context.Process(
                    target=_rollout_worker,
                    args=(
                        child, slot_id, self.initializer, payload,
                        self.handler, self.worker_threads),
                    name=f"e4-rollout-{slot_id}", daemon=False)
                process.start()
                child.close()
                self._connections.append(parent)
                self.processes.append(process)
        finally:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
        started = self._receive(tuple(range(self.worker_count)), "START")
        self.worker_pids = tuple(int(row["pid"]) for row in started)
        if len(set(self.worker_pids)) != self.worker_count:
            raise ParallelRolloutError("persistent rollout worker PIDs are not unique")

    def _check_open(self) -> None:
        if self._closed:
            raise ParallelRolloutError("persistent rollout workers are closed")

    def _receive(self, slots: Sequence[int], command: str) -> tuple[Any, ...]:
        deadline = time.monotonic() + self.request_timeout_seconds
        rows = []
        for slot_id in slots:
            process = self.processes[slot_id]
            connection = self._connections[slot_id]
            remaining = deadline - time.monotonic()
            if remaining <= 0.0 or not connection.poll(remaining):
                raise ParallelRolloutError(
                    f"timed out waiting for rollout slot {slot_id} during {command}")
            try:
                response = connection.recv()
            except EOFError as exc:
                raise ParallelRolloutError(
                    f"rollout slot {slot_id} closed during {command}; "
                    f"exitcode={process.exitcode}") from exc
            if not isinstance(response, Mapping):
                raise ParallelRolloutError("rollout worker response is not a mapping")
            if int(response.get("slot_id", -1)) != int(slot_id):
                raise ParallelRolloutError("rollout worker slot identity changed")
            if response.get("command") != command:
                raise ParallelRolloutError("rollout worker command response changed")
            if not bool(response.get("ok")):
                raise ParallelRolloutError(
                    f"rollout slot {slot_id} failed during {command}: "
                    f"{response.get('error_type')}: {response.get('error')}\n"
                    f"{response.get('traceback', '')}")
            rows.append(response.get("payload"))
        return tuple(rows)

    def request(
            self, command: str, payloads: Sequence[Any]) -> tuple[Any, ...]:
        self._check_open()
        rows = tuple(payloads)
        if len(rows) != self.worker_count:
            raise ValueError("one payload is required per rollout worker")
        slots = tuple(range(self.worker_count))
        for slot_id, payload in zip(slots, rows):
            process = self.processes[slot_id]
            if not process.is_alive():
                raise ParallelRolloutError(
                    f"rollout slot {slot_id} exited with code {process.exitcode}")
            self._connections[slot_id].send((str(command), payload))
        return self._receive(slots, str(command))

    def execution_payload(self) -> dict[str, Any]:
        return {
            "format": PARALLEL_ROLLOUT_FORMAT,
            "mode": "persistent-dedicated-processes",
            "start_method": self.start_method,
            "worker_count": self.worker_count,
            "worker_threads": self.worker_threads,
            "worker_pids": list(self.worker_pids),
        }

    def close(self, *, force: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        if not force:
            live_slots = tuple(
                index for index, process in enumerate(self.processes)
                if process.is_alive())
            for slot_id in live_slots:
                try:
                    self._connections[slot_id].send(("CLOSE", None))
                except (BrokenPipeError, EOFError, OSError):
                    pass
            try:
                self._receive(live_slots, "CLOSE")
            except BaseException:
                force = True
        if not force:
            for process in self.processes:
                process.join(timeout=5.0)
        for process in self.processes:
            if process.is_alive():
                process.terminate()
        for process in self.processes:
            process.join(timeout=5.0)
        for process in self.processes:
            if process.is_alive() and hasattr(process, "kill"):
                process.kill()
                process.join(timeout=5.0)
        for connection in self._connections:
            connection.close()

    def __enter__(self) -> "PersistentRolloutWorkers":
        return self

    def __exit__(self, exc_type, exc, traceback_value) -> None:
        self.close(force=exc is not None)


__all__ = [
    "PARALLEL_ROLLOUT_FORMAT",
    "PARALLEL_ROLLOUT_START_METHOD",
    "ParallelRolloutError",
    "PersistentRolloutWorkers",
    "WORKER_THREAD_ENVIRONMENT",
    "merge_on_policy_rollouts",
]
