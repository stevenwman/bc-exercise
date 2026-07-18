"""Explicit validation for the array, cache, and checkpoint contracts.

Keep these checks independent of JAX so malformed runs fail before expensive
model initialization.  Assertions are intentionally avoided: user/data errors
must still be caught when Python is run with ``-O``.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

SUPPORTED_ACTION_DIMS = {22: "single_arm", 44: "dual_arm"}
CHECKPOINT_SCHEMA_VERSION = 1


def positive_int(value: str) -> int:
    """Argparse type for strictly positive integer options."""
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}")
    return parsed


def nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError(f"expected a non-negative integer, got {value!r}")
    return parsed


def fraction(value: str) -> float:
    """Argparse type for fractions strictly between zero and one."""
    parsed = float(value)
    if not 0.0 < parsed < 1.0:
        raise argparse.ArgumentTypeError(f"expected a value in (0, 1), got {value!r}")
    return parsed


def unit_fraction(value: str) -> float:
    """Argparse type for a fractional position, including both endpoints."""
    parsed = float(value)
    if not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError(f"expected a value in [0, 1], got {value!r}")
    return parsed


def validate_euler_steps(n_steps: int) -> int:
    if not isinstance(n_steps, int) or isinstance(n_steps, bool) or n_steps <= 0:
        raise ValueError(f"n_steps must be a positive integer, got {n_steps!r}")
    return n_steps


def resolve_exec_steps(exec_steps: int | None, horizon: int) -> int:
    """Return the concrete K-of-H execution count after validating it."""
    if horizon <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}")
    resolved = horizon if exec_steps is None else exec_steps
    if not isinstance(resolved, int) or isinstance(resolved, bool):
        raise ValueError(f"exec_steps must be an integer or None, got {resolved!r}")
    if not 1 <= resolved <= horizon:
        raise ValueError(f"exec_steps must satisfy 1 <= K <= horizon ({horizon}), got {resolved}")
    return resolved


def action_layout(action_dim: int) -> str:
    try:
        return SUPPORTED_ACTION_DIMS[action_dim]
    except KeyError as exc:
        supported = ", ".join(str(x) for x in sorted(SUPPORTED_ACTION_DIMS))
        raise ValueError(f"unsupported action_dim {action_dim}; expected one of {supported}") from exc


def validate_vision_shape(horizon: int, unet_dims: Sequence[int]) -> tuple[int, int, int]:
    """Validate invariants imposed by two stride-2 UNet stages and GroupNorm."""
    if horizon <= 0 or horizon % 4:
        raise ValueError(f"vision horizon must be a positive multiple of 4, got {horizon}")
    dims = tuple(int(x) for x in unet_dims)
    if len(dims) != 3:
        raise ValueError(f"unet_dims must contain exactly three channel widths, got {dims}")
    if any(x <= 0 or x % 8 for x in dims):
        raise ValueError(f"every UNet width must be positive and divisible by 8, got {dims}")
    return dims  # type: ignore[return-value]


def validate_episode_ends(ends: np.ndarray, n_frames: int) -> np.ndarray:
    """Validate cumulative exclusive episode ends for a flat cache."""
    arr = np.asarray(ends)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("episode_ends must be a non-empty rank-1 array")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"episode_ends must have integer dtype, got {arr.dtype}")
    if arr[0] <= 0 or np.any(np.diff(arr) <= 0):
        raise ValueError("episode_ends must be strictly increasing and contain no empty episodes")
    if int(arr[-1]) != int(n_frames):
        raise ValueError(f"last episode end {int(arr[-1])} does not match frame count {n_frames}")
    return arr.astype(np.int64, copy=False)


def camera_permutation(source: Sequence[str], target: Sequence[str]) -> tuple[int, ...]:
    """Map a source camera axis into target order, rejecting semantic mismatch."""
    source = tuple(source)
    target = tuple(target)
    if len(source) != len(set(source)) or len(target) != len(set(target)):
        raise ValueError("camera names must be unique")
    if set(source) != set(target):
        raise ValueError(f"camera sets differ: source={source}, target={target}")
    return tuple(source.index(name) for name in target)


def validate_stats_dimensions(stats: Mapping[str, Any], expected: Mapping[str, int]) -> None:
    """Reject a stats file that cannot belong to the reconstructed model."""
    for name, dimension in expected.items():
        entry = stats.get(name)
        if not isinstance(entry, Mapping) or "min" not in entry or "max" not in entry:
            raise ValueError(f"stats entry {name!r} must contain min and max arrays")
        minimum = np.asarray(entry["min"])
        maximum = np.asarray(entry["max"])
        if minimum.shape != (dimension,) or maximum.shape != (dimension,):
            raise ValueError(
                f"stats entry {name!r} must have shape ({dimension},), got "
                f"{minimum.shape} and {maximum.shape}"
            )
        if not np.isfinite(minimum).all() or not np.isfinite(maximum).all():
            raise ValueError(f"stats entry {name!r} contains NaN or infinity")
        if np.any(maximum < minimum):
            raise ValueError(f"stats entry {name!r} has max values smaller than min values")


def validate_checkpoint_config(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a checkpoint config and return a normalized copy.

    Historical checkpoints have no schema marker. They remain loadable through
    explicit version-0 defaults here; new checkpoints must write schema version
    1 and all deployment-critical fields.
    """
    cfg = dict(raw)
    version = int(cfg.get("schema_version", 0))
    if version not in (0, CHECKPOINT_SCHEMA_VERSION):
        raise ValueError(f"unsupported checkpoint schema_version {version}")

    cfg.setdefault("model", "state")
    required = {"horizon", "policy"}
    if cfg["model"] == "vision_unet":
        required |= {"action_dim", "proprio_dim", "n_obs"}
        if version == 0:
            cfg.setdefault("env_name", "water_plant")
            cfg.setdefault(
                "cameras",
                ["observation.images.front", "observation.images.wrist"],
            )
            cfg.setdefault("res", 96)
            cfg.setdefault("unet_dims", [256, 512, 1024])
        else:
            required |= {
                "action_layout",
                "cameras",
                "crop",
                "env_name",
                "res",
                "unet_dims",
            }
    elif cfg["model"] == "state":
        if version == 0:
            cfg.setdefault("action_dim", 22)
            cfg.setdefault("state_dim", 38)
            cfg.setdefault("hidden", 512)
            cfg.setdefault("n_blocks", 3)
        else:
            required |= {"action_dim", "action_layout", "hidden", "n_blocks", "state_dim"}
    else:
        raise ValueError(f"unsupported model type {cfg['model']!r}")

    missing = sorted(required - cfg.keys())
    if missing:
        raise ValueError(f"checkpoint config missing required fields: {', '.join(missing)}")
    if int(cfg["horizon"]) <= 0:
        raise ValueError("checkpoint horizon must be positive")
    if cfg["policy"] not in {"fm", "regr"}:
        raise ValueError(f"unsupported policy objective {cfg['policy']!r}")

    layout = action_layout(int(cfg["action_dim"]))
    if version == CHECKPOINT_SCHEMA_VERSION and cfg["action_layout"] != layout:
        raise ValueError(
            f"action_layout {cfg['action_layout']!r} disagrees with action_dim "
            f"{cfg['action_dim']} ({layout!r})"
        )
    cfg["action_layout"] = layout

    if cfg["model"] == "vision_unet":
        cfg["unet_dims"] = list(validate_vision_shape(int(cfg["horizon"]), cfg["unet_dims"]))
        if int(cfg["n_obs"]) <= 0 or int(cfg["proprio_dim"]) <= 0 or int(cfg["res"]) <= 0:
            raise ValueError("n_obs, proprio_dim, and res must be positive")
        cameras = list(cfg["cameras"])
        if not cameras or len(cameras) != len(set(cameras)):
            raise ValueError("checkpoint cameras must be a non-empty unique list")
        crop = int(cfg.get("crop", 0))
        if crop < 0 or crop > int(cfg["res"]):
            raise ValueError(f"crop must be between 0 and res ({cfg['res']}), got {crop}")
    elif any(int(cfg[name]) <= 0 for name in ("action_dim", "state_dim", "hidden", "n_blocks")):
        raise ValueError("action_dim, state_dim, hidden, and n_blocks must be positive")

    cfg["schema_version"] = version
    return cfg
