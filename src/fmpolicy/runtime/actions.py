"""The normalized-policy to environment-action boundary."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.spatial.transform import Rotation

from fmpolicy.contracts import action_layout
from fmpolicy.data import unnormalize


def decode_action_chunk(chunk: np.ndarray, action_stats: dict) -> np.ndarray:
    """Clip normalized model output and convert it back to physical units."""
    chunk = np.asarray(chunk)
    if chunk.ndim != 2:
        raise ValueError(f"action chunk must have shape [H, A], got {chunk.shape}")
    expected = np.asarray(action_stats["min"]).shape
    if chunk.shape[-1:] != expected:
        raise ValueError(f"chunk action dimension {chunk.shape[-1:]} does not match stats {expected}")
    if not np.isfinite(chunk).all():
        raise ValueError("sampled action chunk contains NaN or infinity")
    return unnormalize(np.clip(chunk, -1.0, 1.0), action_stats)


def single_arm_to_env(action: np.ndarray) -> np.ndarray:
    """[xyz, rotvec, hand16] (22) -> [xyz, scalar-first quaternion, hand16] (23)."""
    action = np.asarray(action)
    if action.shape != (22,):
        raise ValueError(f"single-arm action must have shape (22,), got {action.shape}")
    xyz, rotvec, hand = action[:3], action[3:6], action[6:]
    quat = Rotation.from_rotvec(rotvec).as_quat(scalar_first=True)
    return np.concatenate([xyz, quat, hand])


def dual_arm_to_env(action: np.ndarray) -> np.ndarray:
    """Convert two 22-d rotvec arms to DexJoCo's 46-d quaternion layout."""
    action = np.asarray(action)
    if action.shape != (44,):
        raise ValueError(f"dual-arm action must have shape (44,), got {action.shape}")
    r_xyz, r_rv, r_hand = action[:3], action[3:6], action[6:22]
    l_xyz, l_rv, l_hand = action[22:25], action[25:28], action[28:]
    r_quat = Rotation.from_rotvec(r_rv).as_quat(scalar_first=True)
    l_quat = Rotation.from_rotvec(l_rv).as_quat(scalar_first=True)
    return np.concatenate([r_xyz, r_quat, l_xyz, l_quat, r_hand, l_hand])


def action_adapter(action_dim: int) -> Callable[[np.ndarray], np.ndarray]:
    layout = action_layout(action_dim)
    return single_arm_to_env if layout == "single_arm" else dual_arm_to_env
