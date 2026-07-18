"""Versioned checkpoint reconstruction shared by evaluation and probes."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
from flax import serialization

from fmpolicy.contracts import validate_checkpoint_config, validate_stats_dimensions
from fmpolicy.data import load_stats
from fmpolicy.policy import RegressionMLP, VelocityMLP


@dataclass(frozen=True)
class PolicyBundle:
    root: Path
    config: dict[str, Any]
    stats: dict
    model: Any
    params: Any
    params_path: Path

    @property
    def model_type(self) -> str:
        return str(self.config["model"])

    @property
    def horizon(self) -> int:
        return int(self.config["horizon"])

    @property
    def action_dim(self) -> int:
        return int(self.config.get("action_dim", 22))


def load_policy_bundle(root: Path, params_path: Path | None = None) -> PolicyBundle:
    """Load config, stats, model, and parameters as one validated unit."""
    root = Path(root)
    cfg_path = root / "config.json"
    stats_path = root / "stats.json"
    if not cfg_path.is_file() or not stats_path.is_file():
        raise FileNotFoundError(f"checkpoint must contain config.json and stats.json: {root}")
    cfg = validate_checkpoint_config(json.loads(cfg_path.read_text()))
    stats = load_stats(stats_path)

    horizon = int(cfg["horizon"])
    action_dim = int(cfg.get("action_dim", 22))
    state_stat_dim = (
        int(cfg["proprio_dim"])
        if cfg["model"] == "vision_unet"
        else int(cfg.get("state_dim", 38))
    )
    validate_stats_dimensions(stats, {"state": state_stat_dim, "action": action_dim})
    if cfg["model"] == "vision_unet":
        from fmpolicy.vision import VisionVelocityNet

        model = VisionVelocityNet(unet_dims=tuple(cfg["unet_dims"]))
        image_size = int(cfg.get("crop", 0)) or int(cfg["res"])
        dummy = {
            "imgs": jnp.zeros(
                (1, int(cfg["n_obs"]), len(cfg["cameras"]), image_size, image_size, 3),
                dtype=jnp.uint8,
            ),
            "proprio": jnp.zeros((1, int(cfg["n_obs"]), int(cfg["proprio_dim"]))),
        }
        template = model.init(
            jax.random.PRNGKey(0),
            jnp.zeros((1, horizon, action_dim)),
            jnp.zeros(1),
            dummy,
        )
    else:
        hidden = int(cfg.get("hidden", 512))
        n_blocks = int(cfg.get("n_blocks", 3))
        state_dim = int(cfg.get("state_dim", 38))
        if cfg["policy"] == "fm":
            model = VelocityMLP(hidden=hidden, n_blocks=n_blocks)
            dummy_args = (
                jnp.zeros((1, horizon, action_dim)),
                jnp.zeros(1),
                jnp.zeros((1, state_dim)),
            )
        else:
            model = RegressionMLP(
                horizon=horizon,
                action_dim=action_dim,
                hidden=hidden,
                n_blocks=n_blocks,
            )
            dummy_args = (jnp.zeros((1, state_dim)),)
        template = model.init(jax.random.PRNGKey(0), *dummy_args)

    selected_path = Path(params_path) if params_path is not None else root / "params.msgpack"
    if not selected_path.is_file():
        raise FileNotFoundError(f"checkpoint parameter file does not exist: {selected_path}")
    params = serialization.from_bytes(template, selected_path.read_bytes())
    return PolicyBundle(root, cfg, stats, model, params, selected_path)
