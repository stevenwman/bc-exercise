"""Instrumented training loop for the flow-matching policy (and L2 baseline).

The full algorithm = policy.py (math + nets) + this file (data flow + loop).

Usage:
    uv run python -m fmpolicy.train <dataset_root>                      # full FM run
    uv run python -m fmpolicy.train <dataset_root> --policy regr        # L2 baseline
    uv run python -m fmpolicy.train <dataset_root> --overfit            # 1 episode
    uv run python -m fmpolicy.train <dataset_root> --overfit-batch      # 1 fixed batch

Closed-loop evaluation lives in eval_sim.py (runs under the dexjoco conda env):
    python -m fmpolicy.eval_sim checkpoints/fm_run0 --episodes 50
"""

import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # allow concurrent runs

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization

from fmpolicy import policy as P
from fmpolicy.contracts import CHECKPOINT_SCHEMA_VERSION, action_layout, positive_int
from fmpolicy.data import (
    build_arrays,
    compute_stats,
    load_episodes,
    save_stats,
    split_episodes,
    unnormalize,
)
from fmpolicy.policy import RegressionMLP, VelocityMLP

# ======================================================================
# Configuration — every knob that matters, and what it does mechanistically.
# Nothing here is tuned automatically.
# ======================================================================


@dataclass
class Config:
    # --- problem definition [CORRECTNESS-CRITICAL: must match data + eval] ---
    horizon: int = 4          # chunk length H. Longer = smoother open-loop motion,
                              #   slower reaction (replan every H env steps at eval).
                              #   Must equal the horizon used in eval_sim rollout.
    action_dim: int = 22      # xyz(3)+rotvec(3)+hand(16). Fixed by the dataset.
    state_dim: int = 38       # proprio 23 + episode context 15. Fixed by the dataset.

    # --- optimization [TUNABLE] ---
    steps: int = 20_000       # gradient steps. Dataset ~25k samples; 20k steps at
                              #   batch 256 = ~200 epochs. More = better fit until
                              #   val sampler-MSE flattens/rises.
    batch: int = 256          # samples/step. Bigger = less gradient noise, more
                              #   compute/step. 256 is far below 5090 limits.
    lr: float = 1e-4          # AdamW peak learning rate. Too high = loss spikes /
                              #   NaN; too low = slow convergence.
    warmup: int = 500         # linear lr ramp steps. Protects the zero-init head
                              #   from large early updates.
    ema_decay: float = 0.999  # eval-weights smoothing: ema <- d*ema + (1-d)*params.
                              #   Effective averaging window ~ 1/(1-d) = 1000 steps.
                              #   Sampling from EMA weights is visibly less noisy.

    # --- flow matching [TUNABLE unless marked] ---
    n_euler_steps: int = 10   # sampler integration steps at eval. Accuracy vs
                              #   latency; 10 is enough on near-straight paths.
    # t ~ U(0,1) and the linear path are fixed in policy.py [CORRECTNESS-CRITICAL].

    # --- robustness / capacity [TUNABLE] ---
    obs_noise: float = 0.0    # std of gaussian added to NORMALIZED obs during
                              #   training only. Teaches "slightly-off state ->
                              #   same corrective action": the closed-loop rollout
                              #   visits states near (not on) demo states, and this
                              #   makes the policy defined there. 0 = off.
    hidden: int = 512         # velocity-net width.
    n_blocks: int = 3         # velocity-net depth.

    # --- bookkeeping ---
    seed: int = 0             # one seed for data split, init, noise, batching.
    val_frac: float = 0.1     # episodes held out for sampler-MSE validation.
    eval_every: int = 1_000
    eval_batch: int = 512
    log_every: int = 100
    n_ckpts: int = 5


# ======================================================================
# Instrumentation helpers
# ======================================================================


def check_normalization(name: str, x: np.ndarray) -> None:
    """Hard guarantees the model input space relies on. [CORRECTNESS-CRITICAL]"""
    if not np.isfinite(x).all():
        raise ValueError(f"{name}: NaN or infinity after normalization")
    if x.min() < -1.001 or x.max() > 1.001:
        raise ValueError(
            f"{name}: outside [-1,1] -> stats mismatch "
            f"(min {x.min():.3f}, max {x.max():.3f})"
        )
    print(f"  {name}: shape {x.shape}, per-dim |mean| max "
          f"{np.abs(x.mean(0)).max():.3f}, std mean {x.std(0).mean():.3f}")


def sampled_action_report(pred_norm: np.ndarray, data_norm: np.ndarray) -> str:
    """Compare sampled chunk statistics against data statistics (normalized space).

    Healthy: sampled mean/std track data mean/std; clamp fraction ~ 0.
    Collapsed model: std much smaller than data std.
    Diverged sampler: large clamp fraction / huge std.
    """
    clamp_frac = float(np.mean(np.abs(pred_norm) > 1.0))
    return (f"sampled: mean {pred_norm.mean():+.3f} std {pred_norm.std():.3f} | "
            f"data: mean {data_norm.mean():+.3f} std {data_norm.std():.3f} | "
            f"clamp>1: {100 * clamp_frac:.2f}%")


# ======================================================================
# Training
# ======================================================================


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--policy", choices=["fm", "regr"], default="fm")
    p.add_argument("--overfit", action="store_true", help="train on episode 0 only")
    p.add_argument("--overfit-batch", action="store_true",
                   help="memorize ONE fixed batch — fastest correctness check")
    p.add_argument("--steps", type=positive_int, default=None)
    p.add_argument("--horizon", type=positive_int, default=None,
                   help="action chunk length H (changes the learned distribution: retrain)")
    p.add_argument("--obs-noise", type=float, default=None,
                   help="train-time gaussian std on normalized obs (robustness to drift)")
    p.add_argument("--hidden", type=positive_int, default=None)
    p.add_argument("--blocks", type=positive_int, default=None)
    p.add_argument("--n-ckpts", type=positive_int, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--overwrite", action="store_true",
                   help="allow replacing files in an explicitly selected output directory")
    args = p.parse_args()

    cfg = Config()
    if args.steps is not None:
        cfg.steps = args.steps
    if args.horizon is not None:
        cfg.horizon = args.horizon
    if args.obs_noise is not None:
        cfg.obs_noise = args.obs_noise
    if args.hidden is not None:
        cfg.hidden = args.hidden
    if args.blocks is not None:
        cfg.n_blocks = args.blocks
    if args.n_ckpts is not None:
        cfg.n_ckpts = args.n_ckpts
    if args.out is None:
        from datetime import datetime

        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        out = Path(f"checkpoints/{stamp}_{args.policy}")
    else:
        out = args.out
    if out.exists() and not args.overwrite:
        raise FileExistsError(f"output already exists: {out} (pass --overwrite to replace files)")

    # ------------------------------------------------------------ data
    episodes = load_episodes(args.root)
    train_eps, val_eps = split_episodes(episodes, val_frac=cfg.val_frac, seed=cfg.seed)
    if args.overfit or args.overfit_batch:
        train_eps, val_eps = train_eps[:1], train_eps[:1]
    stats = compute_stats(train_eps)   # [CRITICAL] train split only; saved for eval

    # obs [N, 38] normalized state; chunks [N, H, 22] normalized action windows
    obs_np, chunks_np = build_arrays(train_eps, stats, horizon=cfg.horizon)
    val_obs, val_chunks = build_arrays(val_eps, stats, horizon=cfg.horizon)

    print("normalization check (train arrays):")
    check_normalization("obs", obs_np)
    check_normalization("chunks", chunks_np)
    if obs_np.shape[1] != cfg.state_dim or chunks_np.shape[1:] != (
        cfg.horizon,
        cfg.action_dim,
    ):
        raise ValueError(
            f"training arrays have shapes {obs_np.shape}/{chunks_np.shape}; expected "
            f"state dim {cfg.state_dim} and chunks ({cfg.horizon}, {cfg.action_dim})"
        )

    obs, chunks = jnp.asarray(obs_np), jnp.asarray(chunks_np)
    print(f"train {obs.shape[0]} samples / val {val_obs.shape[0]} samples")

    # fixed eval batch: constant shapes -> one jit compile, comparable across evals
    ev_rng = np.random.default_rng(cfg.seed)
    ev_idx = ev_rng.integers(0, val_obs.shape[0], size=min(cfg.eval_batch, val_obs.shape[0]))
    ev_obs = jnp.asarray(val_obs[ev_idx])                       # [Be, 38]
    ev_chunks_norm = val_chunks[ev_idx]                         # [Be, H, 22] normalized
    ev_target = unnormalize(ev_chunks_norm, stats["action"])    # [Be, H, 22] real units

    # one fixed training batch for --overfit-batch
    fixed_idx = ev_rng.integers(0, obs.shape[0], size=min(cfg.batch, obs.shape[0]))

    # ------------------------------------------------------------ model/opt
    key = jax.random.PRNGKey(cfg.seed)
    key, k_init = jax.random.split(key)
    if args.policy == "fm":
        model = VelocityMLP(hidden=cfg.hidden, n_blocks=cfg.n_blocks)
        dummy = (jnp.zeros((1, cfg.horizon, cfg.action_dim)), jnp.zeros(1),
                 jnp.zeros((1, cfg.state_dim)))
    else:
        model = RegressionMLP(horizon=cfg.horizon, action_dim=cfg.action_dim,
                              hidden=cfg.hidden, n_blocks=cfg.n_blocks)
        dummy = (jnp.zeros((1, cfg.state_dim)),)
    params = model.init(k_init, *dummy)
    print(f"policy={args.policy}  {sum(x.size for x in jax.tree.leaves(params)):,} params")

    schedule = optax.warmup_cosine_decay_schedule(
        0.0, cfg.lr, warmup_steps=min(cfg.warmup, cfg.steps // 10), decay_steps=cfg.steps)
    tx = optax.adamw(schedule)
    opt_state = tx.init(params)
    ema = params

    # ------------------------------------------------------------ jitted steps
    @jax.jit
    def train_step(params, ema, opt_state, key, batch_obs, batch_chunks):
        key, k_noise = jax.random.split(key)
        if cfg.obs_noise > 0:
            # training-only corruption of the conditioning; targets NEVER noised
            batch_obs = batch_obs + cfg.obs_noise * jax.random.normal(k_noise, batch_obs.shape)
        if args.policy == "fm":
            loss_fn = lambda p: P.fm_loss(model.apply, p, key, batch_chunks, batch_obs)
        else:
            loss_fn = lambda p: jnp.mean((model.apply(p, batch_obs) - batch_chunks) ** 2)
        loss, grads = jax.value_and_grad(loss_fn)(params)
        gnorm = optax.global_norm(grads)                # scalar: gradient health
        updates, opt_state = tx.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        ema = jax.tree.map(lambda e, q: cfg.ema_decay * e + (1 - cfg.ema_decay) * q,
                           ema, params)
        return params, ema, opt_state, loss, gnorm

    @jax.jit
    def loss_at_t(params, key, batch_obs, batch_chunks, t_value):
        """FM loss diagnostic at a FIXED time, for velocity prediction v*=x1-x0.

        Mechanistic expectation (verified empirically on overfit-batch):
        - t->0: x_t ~= x0 (known); error comes from predicting x1 from cond.
          With informative cond and near-deterministic data -> LOW loss.
          High loss here = conditioning problem.
        - t->1: x0 is almost erased from x_t (weight 1-t) but v* still needs
          it -> irreducible noise-recovery error -> loss stays HIGH even for
          a perfect model. Rising loss toward t=1 is normal; only compare
          across checkpoints, not across t."""
        x1 = batch_chunks
        x0 = jax.random.normal(key, x1.shape)
        t = jnp.full((x1.shape[0],), t_value)
        v_pred = model.apply(params, P.sample_xt(x1, x0, t), t, batch_obs)
        return jnp.mean((v_pred - (x1 - x0)) ** 2)

    @jax.jit
    def sample_chunks(params, key, cond):
        if args.policy == "fm":
            return P.euler_sample(model.apply, params, key, cond,
                                  (cond.shape[0], cfg.horizon, cfg.action_dim),
                                  n_steps=cfg.n_euler_steps)
        return model.apply(params, cond)

    def evaluate(params, key) -> tuple[str, dict]:
        pred_norm = np.asarray(sample_chunks(params, key, ev_obs))   # [Be, H, 22]
        report = sampled_action_report(pred_norm, ev_chunks_norm)
        pred = unnormalize(np.clip(pred_norm, -1, 1), stats["action"])
        mse = float(np.mean((pred - ev_target) ** 2))
        vals = {"sampler_mse": mse, "sampled_std": float(pred_norm.std()),
                "clamp_frac": float(np.mean(np.abs(pred_norm) > 1.0))}
        return f"sampler MSE (unnorm, EMA) {mse:.6f} | {report}", vals

    # ------------------------------------------------------------ loop
    out.mkdir(parents=True, exist_ok=args.overwrite)
    run_cfg = {
        **asdict(cfg),
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "policy": args.policy,
        "model": "state",
        "action_layout": action_layout(cfg.action_dim),
        "overfit": args.overfit,
        "overfit_batch": args.overfit_batch,
    }
    save_stats(stats, out / "stats.json")
    (out / "config.json").write_text(json.dumps(run_cfg, indent=2))
    log_path = out / "train_log.csv"
    log_path.write_text("step,fm_loss,grad_norm,sampler_mse,sampled_std,clamp_frac\n")

    idx_rng = np.random.default_rng(cfg.seed + 1)
    for step in range(1, cfg.steps + 1):
        idx = fixed_idx if args.overfit_batch else idx_rng.integers(0, obs.shape[0], cfg.batch)
        key, k_step = jax.random.split(key)
        params, ema, opt_state, loss, gnorm = train_step(
            params, ema, opt_state, k_step, obs[idx], chunks[idx])

        if step % cfg.log_every == 0:
            if not np.isfinite(float(loss)):
                raise FloatingPointError(f"loss NaN/inf at step {step}")
            print(f"step {step:6d}  loss {float(loss):.5f}  grad_norm {float(gnorm):.3f}")
            with log_path.open("a") as f:
                f.write(f"{step},{float(loss):.6f},{float(gnorm):.4f},,,\n")

        if step % cfg.eval_every == 0 or step == cfg.steps:
            key, k_e = jax.random.split(key)
            line, vals = evaluate(ema, k_e)
            print(f"step {step:6d}  {line}")
            with log_path.open("a") as f:
                f.write(f"{step},{float(loss):.6f},{float(gnorm):.4f},"
                        f"{vals['sampler_mse']:.6f},{vals['sampled_std']:.4f},"
                        f"{vals['clamp_frac']:.4f}\n")
            if args.policy == "fm":
                key, k_t = jax.random.split(key)
                per_t = {tv: float(loss_at_t(ema, k_t, ev_obs,
                                             jnp.asarray(ev_chunks_norm), tv))
                         for tv in (0.0, 0.5, 0.9)}
                print(f"step {step:6d}  loss@t " +
                      "  ".join(f"t={tv}: {v:.4f}" for tv, v in per_t.items()))

            (out / "params.msgpack").write_bytes(serialization.to_bytes(ema))
            (out / "params_raw.msgpack").write_bytes(serialization.to_bytes(params))

        snap_every = max(1, cfg.steps // cfg.n_ckpts)
        if step % snap_every == 0:
            (out / f"params_{step:06d}.msgpack").write_bytes(serialization.to_bytes(ema))
            (out / f"params_raw_{step:06d}.msgpack").write_bytes(
                serialization.to_bytes(params)
            )

    # ------------------------------------------------------------ save
    (out / "params.msgpack").write_bytes(serialization.to_bytes(ema))
    (out / "params_raw.msgpack").write_bytes(serialization.to_bytes(params))
    save_stats(stats, out / "stats.json")
    (out / "config.json").write_text(json.dumps(run_cfg, indent=2))
    print(f"saved to {out}/")


if __name__ == "__main__":
    main()
