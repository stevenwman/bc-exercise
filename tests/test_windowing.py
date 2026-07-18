import numpy as np
import pytest

from fmpolicy.windowing import episode_window_indices


def test_trace_for_six_frame_episode_is_explicit():
    obs, chunks = episode_window_indices(length=6, horizon=4, n_obs=2)
    np.testing.assert_array_equal(
        obs,
        [
            [0, 0],
            [0, 1],
            [1, 2],
            [2, 3],
            [3, 4],
            [4, 5],
        ],
    )
    np.testing.assert_array_equal(
        chunks,
        [
            [0, 1, 2, 3],
            [1, 2, 3, 4],
            [2, 3, 4, 5],
            [3, 4, 5, 5],
            [4, 5, 5, 5],
            [5, 5, 5, 5],
        ],
    )


@pytest.mark.parametrize("length,horizon,n_obs", [(0, 4, 2), (4, 0, 2), (4, 2, 0)])
def test_invalid_window_dimensions_fail_at_the_boundary(length, horizon, n_obs):
    with pytest.raises(ValueError):
        episode_window_indices(length, horizon, n_obs)
