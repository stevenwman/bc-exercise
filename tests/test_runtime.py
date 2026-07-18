import av
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fmpolicy.policy import euler_sample, timestep_embedding
from fmpolicy.runtime.actions import (
    action_adapter,
    decode_action_chunk,
    dual_arm_to_env,
    single_arm_to_env,
)
from fmpolicy.runtime.preprocessing import center_crop, env_camera_keys, resize_rgb
from fmpolicy.runtime.rollout import execute_chunk


def test_runtime_resize_matches_cache_pyav_path_exactly():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    expected = (
        av.VideoFrame.from_ndarray(image, format="rgb24")
        .reformat(24, 24, interpolation="BILINEAR")
        .to_ndarray()
    )
    np.testing.assert_array_equal(resize_rgb(image, 24), expected)


def test_center_crop_handles_rectangular_images_and_validates_size():
    image = np.arange(6 * 8).reshape(6, 8)
    np.testing.assert_array_equal(center_crop(image, 4), image[1:5, 2:6])
    with pytest.raises(ValueError):
        center_crop(image, 9)


def test_camera_key_collapse_is_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        env_camera_keys(["observation.images.front", "other.front"])


def test_action_converters_validate_and_preserve_sentinel_layouts():
    single = np.zeros(22)
    single[:3] = [1, 2, 3]
    single[6:] = np.arange(16) + 10
    env_single = single_arm_to_env(single)
    np.testing.assert_array_equal(env_single[:3], [1, 2, 3])
    np.testing.assert_allclose(env_single[3:7], [1, 0, 0, 0])
    np.testing.assert_array_equal(env_single[7:], np.arange(16) + 10)

    dual = np.concatenate([single, single + 100])
    dual[25:28] = 0
    env_dual = dual_arm_to_env(dual)
    np.testing.assert_array_equal(env_dual[:3], [1, 2, 3])
    np.testing.assert_array_equal(env_dual[7:10], [101, 102, 103])
    np.testing.assert_array_equal(env_dual[14:30], np.arange(16) + 10)
    np.testing.assert_array_equal(env_dual[30:], np.arange(16) + 110)

    with pytest.raises(ValueError):
        single_arm_to_env(np.zeros(23))
    with pytest.raises(ValueError):
        action_adapter(23)


def test_decode_action_chunk_clips_and_uses_matching_stats():
    stats = {"min": np.array([0.0, 10.0]), "max": np.array([2.0, 14.0])}
    decoded = decode_action_chunk(np.array([[-2.0, 2.0], [0.0, 0.0]]), stats)
    np.testing.assert_allclose(decoded, [[0.0, 14.0], [1.0, 12.0]])
    with pytest.raises(ValueError, match="dimension"):
        decode_action_chunk(np.zeros((2, 3)), stats)


def test_public_sampler_rejects_nonpositive_steps_instead_of_returning_noise():
    field = lambda params, x, t, cond: jnp.zeros_like(x)
    for bad in (0, -1):
        with pytest.raises(ValueError, match="positive integer"):
            euler_sample(field, None, jax.random.PRNGKey(0), None, (1, 2), bad)


def test_timestep_embedding_rejects_odd_or_tiny_dimensions():
    for bad in (0, 1, 3):
        with pytest.raises(ValueError, match="even integer"):
            timestep_embedding(jnp.zeros(1), bad)


class FakeEnv:
    def __init__(self, terminate_at=None):
        self.terminate_at = terminate_at
        self.actions = []

    def step(self, action):
        self.actions.append(np.asarray(action))
        n = len(self.actions)
        terminated = n == self.terminate_at
        return {"state": np.array([n])}, 0.0, terminated, False, {"succeed": terminated}


def test_execute_chunk_updates_each_step_and_interrupts_on_termination():
    env = FakeEnv(terminate_at=2)
    seen = []
    result = execute_chunk(
        env,
        np.arange(8).reshape(4, 2),
        4,
        lambda action: action,
        max_steps=10,
        on_step=lambda obs, action, info: seen.append((obs["state"].item(), action.copy())),
    )
    assert result.executed == 2
    assert result.done and result.success
    assert [item[0] for item in seen] == [1, 2]


def test_execute_chunk_respects_external_step_guard():
    result = execute_chunk(
        FakeEnv(),
        np.zeros((4, 2)),
        4,
        lambda action: action,
        max_steps=1,
    )
    assert result.executed == 1 and result.done
