import numpy as np
import pytest

from fmpolicy.train_vision import Config, WindowDataset


def shared_arrays(ends=(2, 5)):
    return (
        np.zeros((5, 2, 8, 8, 3), dtype=np.uint8),
        np.arange(5 * 3, dtype=np.float32).reshape(5, 3),
        np.arange(5 * 2, dtype=np.float32).reshape(5, 2),
        np.asarray(ends, dtype=np.int64),
    )


def test_train_and_val_windows_cover_frames_without_crossing_episodes():
    cfg = Config(horizon=4, n_obs=2, crop=0, val_frac=0.5)
    shared = shared_arrays()
    train = WindowDataset("unused", cfg, train=True, shared=shared)
    val = WindowDataset("unused", cfg, train=False, shared=shared)

    assert len(train) + len(val) == 5
    for dataset in (train, val):
        for obs_row, chunk_row in zip(dataset.obs_idx, dataset.chunk_idx):
            episode = 0 if obs_row[-1] < 2 else 1
            lo, hi = ((0, 2) if episode == 0 else (2, 5))
            assert np.all((lo <= obs_row) & (obs_row < hi))
            assert np.all((lo <= chunk_row) & (chunk_row < hi))


def test_cache_contract_rejects_bad_episode_ends():
    with pytest.raises(ValueError, match="frame count"):
        WindowDataset(
            "unused",
            Config(horizon=4, n_obs=2),
            train=True,
            shared=shared_arrays(ends=(2, 4)),
        )
