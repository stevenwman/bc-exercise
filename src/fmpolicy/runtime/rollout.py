"""Small, testable plan/execute boundary for receding-horizon rollouts."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from fmpolicy.contracts import resolve_exec_steps


@dataclass(frozen=True)
class ChunkExecution:
    observation: dict[str, Any]
    info: dict[str, Any]
    executed: int
    done: bool
    success: bool


def execute_chunk(
    env: Any,
    chunk: np.ndarray,
    exec_steps: int,
    to_env_action: Callable[[np.ndarray], np.ndarray],
    *,
    max_steps: int,
    on_step: Callable[[dict[str, Any], np.ndarray, dict[str, Any]], None] | None = None,
) -> ChunkExecution:
    """Execute K actions, stopping immediately on termination or the step guard."""
    chunk = np.asarray(chunk)
    if chunk.ndim != 2:
        raise ValueError(f"chunk must have shape [H, A], got {chunk.shape}")
    count = resolve_exec_steps(exec_steps, len(chunk))
    if max_steps <= 0:
        raise ValueError(f"max_steps must be positive, got {max_steps}")

    obs: dict[str, Any] = {}
    info: dict[str, Any] = {}
    for index, action in enumerate(chunk[:count]):
        env_action = to_env_action(action)
        obs, _, terminated, truncated, info = env.step(env_action)
        if on_step is not None:
            on_step(obs, env_action, info)
        executed = index + 1
        done = bool(terminated or truncated or executed >= max_steps)
        if done:
            return ChunkExecution(
                obs,
                info,
                executed,
                True,
                bool(info.get("succeed", False)),
            )
    return ChunkExecution(obs, info, count, False, False)
