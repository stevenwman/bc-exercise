"""Canonical deployment preprocessing for vision observations.

The cache builder and live runtime both use libswscale through PyAV. Merely
requesting "bilinear" from different libraries is not pixel-equivalent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import av
import numpy as np

from fmpolicy.data import normalize


def resize_rgb(image: np.ndarray, res: int = 96) -> np.ndarray:
    """Resize an RGB uint8 image with the same PyAV path used by cache creation."""
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
        raise ValueError(f"expected uint8 RGB image [H,W,3], got {image.shape} {image.dtype}")
    if res <= 0:
        raise ValueError(f"res must be positive, got {res}")
    frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(image), format="rgb24")
    return frame.reformat(res, res, interpolation="BILINEAR").to_ndarray()


def center_crop(image: np.ndarray, size: int) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim < 2:
        raise ValueError(f"image must have at least two dimensions, got {image.shape}")
    height, width = image.shape[:2]
    if size <= 0 or size > min(height, width):
        raise ValueError(f"crop size must be in [1, {min(height, width)}], got {size}")
    top = (height - size) // 2
    left = (width - size) // 2
    return image[top : top + size, left : left + size]


def env_camera_keys(cameras: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    keys = tuple(name.rsplit(".", 1)[-1] for name in cameras)
    if len(keys) != len(set(keys)):
        raise ValueError(f"camera feature names collapse to duplicate env keys: {keys}")
    return keys


@dataclass(frozen=True)
class VisionObservationProcessor:
    """Convert one simulator observation into the checkpoint's frame contract."""

    cameras: tuple[str, ...]
    res: int
    crop: int
    proprio_dim: int
    state_stats: dict

    @classmethod
    def from_config(cls, cfg: dict[str, Any], state_stats: dict) -> VisionObservationProcessor:
        return cls(
            cameras=env_camera_keys(tuple(cfg["cameras"])),
            res=int(cfg["res"]),
            crop=int(cfg.get("crop", 0)),
            proprio_dim=int(cfg["proprio_dim"]),
            state_stats=state_stats,
        )

    @property
    def image_size(self) -> int:
        return self.crop or self.res

    def __call__(self, obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        missing = [key for key in (*self.cameras, "state") if key not in obs]
        if missing:
            raise KeyError(f"environment observation missing keys: {', '.join(missing)}")
        frames = np.stack([resize_rgb(np.asarray(obs[key]), self.res) for key in self.cameras])
        if self.crop:
            frames = np.stack([center_crop(frame, self.crop) for frame in frames])

        state = np.asarray(obs["state"], dtype=np.float32).reshape(-1)
        if state.size < self.proprio_dim:
            raise ValueError(
                f"observation state has {state.size} values, expected at least {self.proprio_dim}"
            )
        proprio = normalize(state[: self.proprio_dim], self.state_stats).astype(np.float32)
        if not np.isfinite(proprio).all():
            raise ValueError("normalized proprio contains NaN or infinity")
        return frames, proprio
