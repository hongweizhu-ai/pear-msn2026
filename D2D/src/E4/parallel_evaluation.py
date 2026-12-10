"""Spawn-based CPU process pool for independent E4 evaluation episodes."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import multiprocessing
import os
import time
from typing import Any, Callable, Mapping, Sequence


EVALUATION_EXECUTION_FORMAT = "e4-parallel-evaluation-v1"
EVALUATION_START_METHOD = "spawn"
EVALUATION_DEVICE = "cpu"
DEFAULT_EVALUATION_WORKERS = 8
POLICY_SEED_STRIDE = 1_000_003
THREAD_LIMITS = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}

_POOL_WORKER: Callable[["EvaluationTask"], Any] | None = None
_POOL_INITIALIZATION_ERROR: RuntimeError | None = None


@dataclass(frozen=True)
class EvaluationTask:
    task_index: int
    scenario_index: int
    environment_seed: int
    deployment: str
    policy_replicate: int | None = None
    policy_seed: int | None = None
    pairing_seed: int | None = None
    tape_spec_id: str | None = None

    def __post_init__(self) -> None:
        if self.task_index < 0 or self.scenario_index < 0:
            raise ValueError("evaluation task indices must be non-negative")
        if self.environment_seed < 0:
            raise ValueError("evaluation environment seed must be non-negative")
        if self.deployment not in {"greedy", "sample", "greedy-shadow"}:
            raise ValueError("unsupported evaluation deployment")
        sampled = self.deployment == "sample"
        if sampled != (self.policy_replicate is not None):
            raise ValueError("only sampled tasks may carry a policy replicate")
        if sampled != (self.policy_seed is not None):
            raise ValueError("only sampled tasks may carry a policy seed")
        if self.policy_replicate is not None and self.policy_replicate < 0:
            raise ValueError("policy replicate must be non-negative")
        if self.policy_seed is not None and self.policy_seed < 0:
            raise ValueError("policy seed must be non-negative")
        has_pairing = self.pairing_seed is not None
        has_tape = self.tape_spec_id is not None
        if has_pairing != has_tape:
            raise ValueError(
                "evaluation pairing seed and tape spec ID must be supplied "
                "together")
        if (self.pairing_seed is not None
                and (isinstance(self.pairing_seed, bool)
                     or not isinstance(self.pairing_seed, int)
                     or self.pairing_seed < 0)):
            raise ValueError(
                "evaluation pairing seed must be a non-negative integer")
        if (self.tape_spec_id is not None
                and (not isinstance(self.tape_spec_id, str)
                     or not self.tape_spec_id)):
            raise ValueError("evaluation tape spec ID must be a non-empty string")

    @property
    def identity_key(self) -> tuple[Any, ...]:
        """Return the aggregation key, including exact tape pairing identity."""

        return (
            self.scenario_index,
            self.environment_seed,
            self.pairing_seed,
            self.tape_spec_id,
            self.deployment,
            self.policy_replicate,
            self.policy_seed,
        )


@dataclass(frozen=True)
class ParallelEvaluationResult:
    rows: tuple[dict[str, Any], ...]
    execution: dict[str, Any]


def _initialize_pool_worker(
        worker: Callable[[EvaluationTask], Any],
        initializer: Callable[..., None], initargs: tuple[Any, ...]) -> None:
    global _POOL_WORKER
    global _POOL_INITIALIZATION_ERROR
    _POOL_WORKER = worker
    _POOL_INITIALIZATION_ERROR = None
    try:
        initializer(*initargs)
    except BaseException as exc:
        _POOL_INITIALIZATION_ERROR = RuntimeError(
            "evaluation worker initialization failed: "
            f"{type(exc).__name__}: {exc}")


def _run_pool_worker(task: EvaluationTask) -> Any:
    if _POOL_INITIALIZATION_ERROR is not None:
        raise _POOL_INITIALIZATION_ERROR
    if _POOL_WORKER is None:
        raise RuntimeError("evaluation pool worker was not initialized")
    try:
        return _POOL_WORKER(task)
    except Exception:
        raise
    except BaseException as exc:
        raise RuntimeError(
            "evaluation worker aborted: "
            f"{type(exc).__name__}: {exc}") from exc


def deterministic_tasks(
        scenario_count: int, episodes_per_scenario: int,
        evaluation_seed_start: int) -> tuple[EvaluationTask, ...]:
    return _tasks(
        scenario_count, episodes_per_scenario, evaluation_seed_start,
        policy_replicates=0, policy_seed_start=None,
        include_greedy=True, greedy_deployment="greedy")


def stochastic_tasks(
        scenario_count: int, episodes_per_scenario: int,
        evaluation_seed_start: int, *, policy_replicates: int,
        policy_seed_start: int, include_greedy_shadow: bool) -> tuple[
            EvaluationTask, ...]:
    return _tasks(
        scenario_count, episodes_per_scenario, evaluation_seed_start,
        policy_replicates=policy_replicates,
        policy_seed_start=policy_seed_start,
        include_greedy=include_greedy_shadow,
        greedy_deployment="greedy-shadow")


def _tasks(
        scenario_count: int, episodes_per_scenario: int,
        evaluation_seed_start: int, *, policy_replicates: int,
        policy_seed_start: int | None, include_greedy: bool,
        greedy_deployment: str) -> tuple[EvaluationTask, ...]:
    for name, value in (
            ("scenario_count", scenario_count),
            ("episodes_per_scenario", episodes_per_scenario)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if (isinstance(evaluation_seed_start, bool)
            or not isinstance(evaluation_seed_start, int)
            or evaluation_seed_start < 0):
        raise ValueError("evaluation_seed_start must be a non-negative integer")
    if (isinstance(policy_replicates, bool)
            or not isinstance(policy_replicates, int)
            or policy_replicates < 0):
        raise ValueError("policy_replicates must be a non-negative integer")
    if policy_replicates:
        if (isinstance(policy_seed_start, bool)
                or not isinstance(policy_seed_start, int)
                or policy_seed_start < 0):
            raise ValueError("sampled evaluation requires a policy seed start")
    elif policy_seed_start is not None:
        raise ValueError("deterministic evaluation cannot consume policy seeds")
    if not policy_replicates and not include_greedy:
        raise ValueError("evaluation task panel cannot be empty")

    tasks: list[EvaluationTask] = []
    for scenario_index in range(scenario_count):
        for episode in range(episodes_per_scenario):
            environment_seed = (
                evaluation_seed_start + scenario_index * 1000 + episode)
            for replicate in range(policy_replicates):
                tasks.append(EvaluationTask(
                    task_index=len(tasks),
                    scenario_index=scenario_index,
                    environment_seed=environment_seed,
                    deployment="sample",
                    policy_replicate=replicate,
                    policy_seed=(
                        int(policy_seed_start)
                        + replicate * POLICY_SEED_STRIDE),
                ))
            if include_greedy:
                tasks.append(EvaluationTask(
                    task_index=len(tasks),
                    scenario_index=scenario_index,
                    environment_seed=environment_seed,
                    deployment=greedy_deployment,
                ))
    return tuple(tasks)


def configure_worker_runtime() -> None:
    """Apply the frozen one-thread, CPU-only worker contract."""
    for name, value in THREAD_LIMITS.items():
        os.environ[name] = value
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("evaluation worker unexpectedly exposes CUDA devices")
    import torch
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        if torch.get_num_interop_threads() != 1:
            raise


@contextmanager
def cpu_spawn_environment():
    """Hide CUDA and freeze thread limits while CPU workers are spawned."""
    previous = {
        name: os.environ.get(name)
        for name in (*THREAD_LIMITS, "CUDA_VISIBLE_DEVICES")}
    try:
        for name, value in THREAD_LIMITS.items():
            os.environ[name] = value
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def run_parallel_evaluation(
        tasks: Sequence[EvaluationTask], worker: Callable[[EvaluationTask], Any],
        *, initializer: Callable[..., None], initargs: Sequence[Any],
        requested_workers: int) -> ParallelEvaluationResult:
    rows = tuple(tasks)
    if not rows:
        raise ValueError("parallel evaluation requires at least one task")
    if tuple(task.task_index for task in rows) != tuple(range(len(rows))):
        raise ValueError("evaluation tasks must have contiguous ordered indices")
    if (isinstance(requested_workers, bool)
            or not isinstance(requested_workers, int)
            or requested_workers <= 0):
        raise ValueError("evaluation workers must be a positive integer")
    actual_workers = min(requested_workers, len(rows))
    previous_environment = {
        name: os.environ.get(name)
        for name in (*THREAD_LIMITS, "CUDA_VISIBLE_DEVICES")}
    for name, value in THREAD_LIMITS.items():
        os.environ[name] = value
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    started = time.perf_counter()
    context = multiprocessing.get_context(EVALUATION_START_METHOD)
    pool = None
    results: dict[int, dict[str, Any]] = {}
    telemetry: dict[int, dict[str, Any]] = {}
    try:
        pool = context.Pool(
            processes=actual_workers,
            initializer=_initialize_pool_worker,
            initargs=(worker, initializer, tuple(initargs)),
        )
        for payload in pool.imap_unordered(
                _run_pool_worker, rows, chunksize=1):
            if not isinstance(payload, Mapping) or set(payload) != {
                    "task_index", "row", "worker_pid",
                    "episode_runtime_seconds"}:
                raise RuntimeError("evaluation worker returned an invalid payload")
            index = int(payload["task_index"])
            if index in results or not 0 <= index < len(rows):
                raise RuntimeError("evaluation worker returned a duplicate task")
            row = payload["row"]
            if not isinstance(row, dict):
                raise RuntimeError("evaluation worker row must be an object")
            task = rows[index]
            if task.tape_spec_id is not None and (
                    row.get("pairing_seed") != task.pairing_seed
                    or row.get("tape_spec_id") != task.tape_spec_id):
                raise RuntimeError(
                    "evaluation worker row lost exact tape pairing identity")
            worker_pid = int(payload["worker_pid"])
            runtime_seconds = float(payload["episode_runtime_seconds"])
            if worker_pid <= 0 or runtime_seconds < 0.0:
                raise RuntimeError("evaluation worker telemetry is invalid")
            results[index] = row
            task_telemetry = {
                "task_index": index,
                "scenario_index": task.scenario_index,
                "environment_seed": task.environment_seed,
                "deployment": task.deployment,
                "policy_replicate": task.policy_replicate,
                "policy_seed": task.policy_seed,
                "worker_pid": worker_pid,
                "episode_runtime_seconds": runtime_seconds,
            }
            if task.tape_spec_id is not None:
                task_telemetry.update({
                    "pairing_seed": task.pairing_seed,
                    "tape_spec_id": task.tape_spec_id,
                })
            telemetry[index] = task_telemetry
    except BaseException:
        if pool is not None:
            pool.terminate()
            pool.join()
        raise
    else:
        if pool is None:
            raise RuntimeError("parallel evaluation pool was not created")
        pool.close()
        pool.join()
    finally:
        for name, previous in previous_environment.items():
            if previous is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = previous

    if set(results) != set(range(len(rows))):
        raise RuntimeError("parallel evaluation returned an incomplete task panel")
    ordered_rows = tuple(results[index] for index in range(len(rows)))
    ordered_telemetry = tuple(telemetry[index] for index in range(len(rows)))
    worker_pids = sorted({row["worker_pid"] for row in ordered_telemetry})
    if not worker_pids or len(worker_pids) > actual_workers:
        raise RuntimeError("parallel evaluation worker identity contract failed")
    execution = {
        "format": EVALUATION_EXECUTION_FORMAT,
        "mode": "spawn-process-pool",
        "start_method": EVALUATION_START_METHOD,
        "evaluation_device": EVALUATION_DEVICE,
        "requested_workers": requested_workers,
        "actual_workers": actual_workers,
        "observed_workers": len(worker_pids),
        "task_count": len(rows),
        "worker_pids": worker_pids,
        "thread_limits": dict(THREAD_LIMITS),
        "runtime_seconds": time.perf_counter() - started,
        "tasks": list(ordered_telemetry),
    }
    return ParallelEvaluationResult(ordered_rows, execution)


def worker_payload(
        task: EvaluationTask, row: Mapping[str, Any],
        started: float) -> dict[str, Any]:
    result_row = dict(row)
    if task.tape_spec_id is not None:
        for name, expected in (
                ("pairing_seed", task.pairing_seed),
                ("tape_spec_id", task.tape_spec_id)):
            if name in result_row and result_row[name] != expected:
                raise ValueError(
                    f"evaluation row {name} conflicts with its exact task")
            result_row[name] = expected
    return {
        "task_index": task.task_index,
        "row": result_row,
        "worker_pid": os.getpid(),
        "episode_runtime_seconds": time.perf_counter() - started,
    }


__all__ = [
    "DEFAULT_EVALUATION_WORKERS",
    "EVALUATION_DEVICE",
    "EVALUATION_EXECUTION_FORMAT",
    "EVALUATION_START_METHOD",
    "EvaluationTask",
    "POLICY_SEED_STRIDE",
    "ParallelEvaluationResult",
    "THREAD_LIMITS",
    "configure_worker_runtime",
    "cpu_spawn_environment",
    "deterministic_tasks",
    "run_parallel_evaluation",
    "stochastic_tasks",
    "worker_payload",
]
