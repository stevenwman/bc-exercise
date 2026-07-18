"""Pure episode-local index construction for observations and action chunks.

This module is deliberately NumPy-only: the boundary policy is easier to learn
and test when it is not embedded in a dataset loader or training loop.
"""

from __future__ import annotations

import numpy as np


def episode_window_indices(length: int, horizon: int, n_obs: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Return observation-history and future-action indices for one episode.

    Observation history is left-padded with frame 0. Action chunks are
    right-padded with the final action. Both outputs are local to the episode.
    """
    if length <= 0:
        raise ValueError(f"episode length must be positive, got {length}")
    if horizon <= 0 or n_obs <= 0:
        raise ValueError(f"horizon and n_obs must be positive, got {horizon}, {n_obs}")

    frame = np.arange(length)[:, None]
    history_offsets = np.arange(n_obs - 1, -1, -1)[None, :]
    future_offsets = np.arange(horizon)[None, :]
    obs_idx = np.maximum(frame - history_offsets, 0)
    chunk_idx = np.minimum(frame + future_offsets, length - 1)
    return obs_idx, chunk_idx
