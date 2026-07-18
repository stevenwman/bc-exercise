import argparse

import numpy as np
import pytest

from fmpolicy.contracts import (
    action_layout,
    camera_permutation,
    resolve_exec_steps,
    unit_fraction,
    validate_checkpoint_config,
    validate_episode_ends,
    validate_euler_steps,
    validate_stats_dimensions,
    validate_vision_shape,
)


@pytest.mark.parametrize("bad", [0, -1, -20, 1.5, True])
def test_euler_steps_reject_invalid_values(bad):
    with pytest.raises(ValueError):
        validate_euler_steps(bad)


def test_exec_steps_resolves_all_and_rejects_non_progress():
    assert resolve_exec_steps(None, 16) == 16
    assert resolve_exec_steps(8, 16) == 8
    for bad in (0, -1, 17):
        with pytest.raises(ValueError):
            resolve_exec_steps(bad, 16)


def test_probe_fraction_accepts_endpoints_and_rejects_outside_interval():
    assert unit_fraction("0") == 0.0
    assert unit_fraction("1") == 1.0
    for bad in ("-0.01", "1.01"):
        with pytest.raises(argparse.ArgumentTypeError):
            unit_fraction(bad)


def test_vision_shape_explains_unet_invariants_early():
    assert validate_vision_shape(16, (256, 512, 1024)) == (256, 512, 1024)
    with pytest.raises(ValueError, match="multiple of 4"):
        validate_vision_shape(18, (256, 512, 1024))
    with pytest.raises(ValueError, match="exactly three"):
        validate_vision_shape(16, (256, 512))
    with pytest.raises(ValueError, match="divisible by 8"):
        validate_vision_shape(16, (255, 512, 1024))


def test_episode_ends_are_a_strict_cache_boundary_contract():
    np.testing.assert_array_equal(validate_episode_ends(np.array([2, 5]), 5), [2, 5])
    for ends, n in ((np.array([2, 2]), 2), (np.array([2, 6]), 5), (np.array([], int), 0)):
        with pytest.raises(ValueError):
            validate_episode_ends(ends, n)


def test_normalization_contract_rejects_bad_dimensions_and_nonfinite_values():
    from fmpolicy.data import normalize

    stats = {"min": np.zeros(2), "max": np.ones(2)}
    with pytest.raises(ValueError, match="trailing dimension"):
        normalize(np.zeros(3), stats)
    with pytest.raises(ValueError, match="finite"):
        normalize(np.array([0.0, np.nan]), stats)


def test_camera_permutation_reorders_equal_sets_and_rejects_mismatch():
    assert camera_permutation(["wrist", "front"], ["front", "wrist"]) == (1, 0)
    with pytest.raises(ValueError, match="camera sets differ"):
        camera_permutation(["ego", "wrist"], ["front", "wrist"])


def test_action_layout_is_not_inferred_as_dual_for_arbitrary_dimensions():
    assert action_layout(22) == "single_arm"
    assert action_layout(44) == "dual_arm"
    with pytest.raises(ValueError, match="unsupported action_dim"):
        action_layout(23)


def test_checkpoint_stats_must_match_model_dimensions():
    stats = {
        "state": {"min": np.zeros(3), "max": np.ones(3)},
        "action": {"min": np.zeros(2), "max": np.ones(2)},
    }
    validate_stats_dimensions(stats, {"state": 3, "action": 2})
    with pytest.raises(ValueError, match=r"shape \(4,\)"):
        validate_stats_dimensions(stats, {"state": 4, "action": 2})
    stats["action"]["max"][0] = -1
    with pytest.raises(ValueError, match="smaller"):
        validate_stats_dimensions(stats, {"state": 3, "action": 2})


def test_new_state_checkpoint_requires_reconstruction_fields():
    cfg = {
        "schema_version": 1,
        "model": "state",
        "policy": "fm",
        "horizon": 4,
        "action_dim": 22,
        "action_layout": "single_arm",
        "state_dim": 38,
        "hidden": 512,
        "n_blocks": 3,
    }
    assert validate_checkpoint_config(cfg)["state_dim"] == 38
    del cfg["hidden"]
    with pytest.raises(ValueError, match="hidden"):
        validate_checkpoint_config(cfg)


def test_new_vision_checkpoint_requires_deployment_fields():
    cfg = {
        "schema_version": 1,
        "model": "vision_unet",
        "policy": "fm",
        "horizon": 16,
        "action_dim": 22,
        "proprio_dim": 23,
        "n_obs": 2,
        "env_name": "water_plant",
        "cameras": ["observation.images.front", "observation.images.wrist"],
        "res": 96,
        "crop": 0,
        "unet_dims": [256, 512, 1024],
        "action_layout": "single_arm",
    }
    assert validate_checkpoint_config(cfg)["schema_version"] == 1
    del cfg["cameras"]
    with pytest.raises(ValueError, match="cameras"):
        validate_checkpoint_config(cfg)


def test_legacy_vision_checkpoint_defaults_are_isolated_in_migration():
    cfg = validate_checkpoint_config(
        {
            "model": "vision_unet",
            "policy": "fm",
            "horizon": 16,
            "action_dim": 22,
            "proprio_dim": 23,
            "n_obs": 2,
        }
    )
    assert cfg["schema_version"] == 0
    assert cfg["res"] == 96
    assert cfg["action_layout"] == "single_arm"
