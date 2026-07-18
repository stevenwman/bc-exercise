"""Train the vision flow-matching policy (ResNet18 + FiLM-UNet, vision.py).

    uv run python -m fmpolicy.train_vision datasets/cache/water_plant_96 \
        --out checkpoints/vis_fm

Data path: cache_vision.py zarr (per-frame) -> windows assembled here:
    obs   = {"imgs": [B, n_obs=2, 2cams, 96, 96, 3] u8, "proprio": [B, 2, 23]}
    chunk = normalized action [B, 16, 22]
fm math: policy.fm_loss / policy.euler_sample, unchanged from v1.

Reference recipe (dit4djc flow@8 = 93 on water): n_obs=2, horizon 16, exec 8
at eval, EMA 0.9999, crop neutral on water (flag available), Euler K=50 eval.
"""

import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np
import optax
import zarr
from flax import serialization

from fmpolicy import policy as P
from fmpolicy.contracts import (
    CHECKPOINT_SCHEMA_VERSION,
    action_layout,
    nonnegative_int,
    positive_int,
    validate_episode_ends,
    validate_vision_shape,
)
from fmpolicy.data import normalize, save_stats, unnormalize
from fmpolicy.vision import VisionVelocityNet
from fmpolicy.windowing import episode_window_indices


@dataclass
class Config:
    # --- problem definition [CORRECTNESS-CRITICAL: must match cache + eval] ---
    horizon: int = 16         # predicted chunk length (exec count is an eval knob)
    n_obs: int = 2            # stacked obs frames (k-1, k)
    action_dim: int = 0       # 0 = inferred from cache (22 single-arm, 44 bimanual)
    proprio_dim: int = 0      # 0 = inferred from cache (23 single-arm, 46 bimanual)

    # --- optimization [TUNABLE] ---
    steps: int = 100_000      # reference trained ~500 epochs (~200k steps at B=64);
                              #   start at 100k, extend if val still falling
    batch: int = 64           # 57M params + 4 ResNet views: memory-sane default
    lr: float = 1e-4
    warmup: int = 1_000
    ema_decay: float = 0.9999 # reference value; window ~10k steps

    # --- augmentation [TUNABLE] ---
    unet_dims: tuple = (256, 512, 1024)  # UNet channel ladder [capacity knob;
                              #   v1 lesson: capacity x steps is a joint lever]
    rich_aug: bool = False    # GPU-side domain-rand suite (gpu_aug.rich_aug_gpu):
                              #   crop0.9+resize-back, rot ±5°, gamma, reflectance,
                              #   hue/sat/val, salt&pepper. Mutually exclusive with
                              #   crop (encoder sees full 96px; eval uses raw frames).
    crop: int = 0             # 0 = off; 76 = random-crop 96->76 (train) +
                              #   center-crop (eval). Translation robustness;
                              #   reference: neutral on water, dominant on fine-manip.

    # --- bookkeeping ---
    seed: int = 0
    val_frac: float = 0.1
    eval_every: int = 2_000
    eval_batch: int = 128
    log_every: int = 100
    n_ckpts: int = 5          # persistent snapshots, evenly spaced over the run
                              #   (params_040000.msgpack, ...). Rolling latest
                              #   params.msgpack is always ALSO kept. Enables
                              #   SR-vs-training-step curves after the fact.


# ---------------------------------------------------------------- data


class WindowDataset:
    """Assembles (obs window, action chunk) samples from the per-frame cache.

    Frames near episode START repeat the first frame (obs history clamp);
    chunks near episode END repeat the last action (same clamp trick as v1).
    """

    def __init__(self, cache: Path, cfg: Config, train: bool, shared=None):
        # share the big image array between train/val instances: it can be
        # several GB and this machine has 30GB RAM — never load it twice
        if shared is not None:
            self.imgs, state, action, ends = shared
        else:
            z = zarr.open(str(cache), mode="r")
            self.imgs = z["imgs"][:]                   # [N, n_cams, R, R, 3] u8, in RAM
            state = z["state"][:]
            action = z["action"][:]
            ends = z["episode_ends"][:]
        n_frames = len(self.imgs)
        if len(state) != n_frames or len(action) != n_frames:
            raise ValueError(
                f"cache array lengths disagree: imgs={n_frames}, state={len(state)}, "
                f"action={len(action)}"
            )
        ends = validate_episode_ends(ends, n_frames)
        if len(ends) < 2:
            raise ValueError("vision training requires at least two episodes for train/val split")
        if not 0.0 < cfg.val_frac < 1.0:
            raise ValueError(f"val_frac must be in (0, 1), got {cfg.val_frac}")
        if self.imgs.ndim != 5 or self.imgs.shape[-1] != 3 or self.imgs.dtype != np.uint8:
            raise ValueError(f"imgs must be uint8 [N,C,R,R,3], got {self.imgs.shape} {self.imgs.dtype}")
        if state.ndim != 2 or action.ndim != 2:
            raise ValueError(f"state/action must be rank 2, got {state.shape} and {action.shape}")
        if cfg.crop < 0 or cfg.crop > min(self.imgs.shape[-3:-1]):
            raise ValueError(f"crop {cfg.crop} is incompatible with image shape {self.imgs.shape[-3:-1]}")
        self._shared = (self.imgs, state, action, ends)
        starts = np.concatenate([[0], ends[:-1]])

        # episode-level split, seeded — same protocol as v1
        rng = np.random.default_rng(cfg.seed)
        perm = rng.permutation(len(ends))
        n_val = max(1, int(len(ends) * cfg.val_frac))
        keep = set(perm[n_val:]) if train else set(perm[:n_val])

        self.state, self.action = state, action
        self.obs_idx, self.chunk_idx = [], []
        H, n_obs = cfg.horizon, cfg.n_obs
        for e, (s, t) in enumerate(zip(starts, ends)):
            if e not in keep:
                continue
            T = t - s
            obs_w, chunk_w = episode_window_indices(T, H, n_obs)
            self.obs_idx.append(obs_w + s)
            self.chunk_idx.append(chunk_w + s)
        self.obs_idx = np.concatenate(self.obs_idx)     # [M, n_obs]
        self.chunk_idx = np.concatenate(self.chunk_idx)  # [M, H]

    def __len__(self):
        return len(self.obs_idx)

    def batch(self, idx: np.ndarray, stats: dict, crop: int, rng: np.random.Generator | None):
        """idx [B] -> (obs dict, chunks [B, H, 22] normalized). rng!=None => random crop."""
        oi, ci = self.obs_idx[idx], self.chunk_idx[idx]
        imgs = self.imgs[oi]                            # [B, n_obs, n_cams, R, R, 3]
        if crop:
            B = len(idx)
            res = imgs.shape[-2]
            if rng is not None:                         # train: random offsets per sample
                ox = rng.integers(0, res - crop + 1, size=B)
                oy = rng.integers(0, res - crop + 1, size=B)
            else:                                       # eval: center crop
                ox = oy = np.full(B, (res - crop) // 2)
            out = np.empty((B, *imgs.shape[1:3], crop, crop, 3), dtype=np.uint8)
            for b in range(B):
                out[b] = imgs[b, :, :, oy[b]:oy[b] + crop, ox[b]:ox[b] + crop]
            imgs = out
        proprio = normalize(self.state[oi], stats["state"])          # [B, n_obs, 23]
        chunks = normalize(self.action[ci], stats["action"])         # [B, H, 22]
        return {"imgs": imgs, "proprio": proprio.astype(np.float32)}, chunks.astype(np.float32)


def make_datasets(cache: Path, cfg: Config):
    train = WindowDataset(cache, cfg, train=True)
    val = WindowDataset(cache, cfg, train=False, shared=train._shared)
    # stats must come from the TRAIN split only
    tr_state = train.state[np.unique(train.obs_idx)]
    tr_action = train.action[np.unique(train.chunk_idx)]
    stats = {
        "state": {"min": tr_state.min(0), "max": tr_state.max(0)},
        "action": {"min": tr_action.min(0), "max": tr_action.max(0)},
    }
    return train, val, stats


# ---------------------------------------------------------------- main


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("--steps", type=positive_int, default=None)
    p.add_argument("--crop", type=nonnegative_int, default=None)
    p.add_argument("--batch", type=positive_int, default=None)
    p.add_argument("--horizon", type=positive_int, default=None)
    p.add_argument("--n-obs", type=positive_int, default=None, dest="n_obs")
    p.add_argument("--unet-dims", type=str, default=None,
                   help="comma-separated channel ladder, e.g. 384,768,1536")
    p.add_argument("--rich-aug", action="store_true")
    p.add_argument("--n-ckpts", type=positive_int, default=None, dest="n_ckpts")
    p.add_argument("--out", type=Path, default=Path("checkpoints/vis_fm"))
    p.add_argument("--wandb", action="store_true", help="log metrics to wandb (project flow-exercise)")
    args = p.parse_args()

    # timestamp prefix: every run gets a fresh dir, nothing ever overwritten
    from datetime import datetime
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    args.out = args.out.with_name(f"{stamp}_{args.out.name}")
    print(f"run dir: {args.out}")

    cfg = Config()
    for k in ("steps", "crop", "batch", "horizon", "n_obs", "n_ckpts"):
        v = getattr(args, k)
        if v is not None:
            setattr(cfg, k, v)
    if args.unet_dims is not None:
        cfg.unet_dims = tuple(int(x) for x in args.unet_dims.split(","))
    if args.rich_aug:
        cfg.rich_aug = True
        if cfg.crop:
            raise ValueError("rich_aug replaces crop; do not combine")
    cfg.unet_dims = validate_vision_shape(cfg.horizon, cfg.unet_dims)

    train, val, stats = make_datasets(args.cache, cfg)
    cfg.action_dim = cfg.action_dim or train.action.shape[1]
    cfg.proprio_dim = cfg.proprio_dim or train.state.shape[1]
    print(f"train {len(train)} samples / val {len(val)} samples  "
          f"(action {cfg.action_dim}d, proprio {cfg.proprio_dim}d)")

    # run_cfg is built AFTER dim inference — it becomes config.json, which eval
    # uses to rebuild the network. Zeros here would brick the checkpoint.
    cache_attrs = zarr.open(str(args.cache), mode="r").attrs
    run_cfg = {**asdict(cfg), "schema_version": CHECKPOINT_SCHEMA_VERSION,
               "policy": "fm", "model": "vision_unet",
               "action_layout": action_layout(cfg.action_dim),
               "res": int(cache_attrs.get("res", 96)),
               "env_name": cache_attrs.get("task", args.cache.name),
               "cameras": list(cache_attrs.get("cameras",
                   ["observation.images.front", "observation.images.wrist"]))}
    wb = None
    if args.wandb:
        import wandb as wb
        wb.init(project="flow-exercise", name=args.out.name, config=run_cfg)

    # fixed eval batch (constant shapes)
    ev_rng = np.random.default_rng(cfg.seed)
    ev_idx = ev_rng.integers(0, len(val), size=min(cfg.eval_batch, len(val)))
    ev_obs_np, ev_chunks = val.batch(ev_idx, stats, cfg.crop, rng=None)
    ev_obs = {k: jnp.asarray(v) for k, v in ev_obs_np.items()}
    ev_target = unnormalize(ev_chunks, stats["action"])

    model = VisionVelocityNet(unet_dims=tuple(cfg.unet_dims))
    key = jax.random.PRNGKey(cfg.seed)
    key, k_init = jax.random.split(key)
    dummy_obs = {k: jnp.asarray(v[:1]) for k, v in ev_obs_np.items()}
    params = model.init(k_init, jnp.zeros((1, cfg.horizon, cfg.action_dim)),
                        jnp.zeros(1), dummy_obs)
    print(f"{sum(x.size for x in jax.tree.leaves(params)):,} params")

    schedule = optax.warmup_cosine_decay_schedule(
        0.0, cfg.lr, warmup_steps=min(cfg.warmup, cfg.steps // 10), decay_steps=cfg.steps)
    tx = optax.adamw(schedule)
    opt_state = tx.init(params)
    ema = params

    @jax.jit
    def train_step(params, ema, opt_state, key, obs, chunks):
        if cfg.rich_aug:
            from fmpolicy.gpu_aug import rich_aug_gpu
            key, k_aug = jax.random.split(key)
            obs = {**obs, "imgs": rich_aug_gpu(obs["imgs"], k_aug)}  # float [0,255]; model /255 handles it
        loss_fn = lambda p: P.fm_loss(model.apply, p, key, chunks, obs)
        loss, grads = jax.value_and_grad(loss_fn)(params)
        gnorm = optax.global_norm(grads)
        updates, opt_state = tx.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        ema = jax.tree.map(lambda e, q: cfg.ema_decay * e + (1 - cfg.ema_decay) * q,
                           ema, params)
        return params, ema, opt_state, loss, gnorm

    @jax.jit
    def val_loss(params, key):
        # FM loss on the fixed val batch, FIXED key -> same (x0, t) draws every
        # eval, so the number is comparable across steps. Train-vs-val gap on
        # the SAME objective = the direct overfit signal (v1's fm_long lesson:
        # sampler MSE caught it late; this catches it as it opens).
        return P.fm_loss(model.apply, params, key, jnp.asarray(ev_chunks), ev_obs)

    @jax.jit
    def sample_chunks(params, key, obs):
        return P.euler_sample(model.apply, params, key, obs,
                              (obs["proprio"].shape[0], cfg.horizon, cfg.action_dim),
                              n_steps=20)

    def evaluate(params, key):
        pred_norm = np.asarray(sample_chunks(params, key, ev_obs))
        pred = unnormalize(np.clip(pred_norm, -1, 1), stats["action"])
        mse = float(np.mean((pred - ev_target) ** 2))
        clamp = float(np.mean(np.abs(pred_norm) > 1.0))
        return mse, float(pred_norm.std()), clamp

    args.out.mkdir(parents=True, exist_ok=False)
    # config + stats written UP FRONT so mid-run evals work off rolling checkpoints
    save_stats(stats, args.out / "stats.json")
    (args.out / "config.json").write_text(json.dumps(run_cfg, indent=2))
    log_path = args.out / "train_log.csv"
    log_path.write_text("step,fm_loss,grad_norm,val_loss,sampler_mse,sampled_std,clamp_frac\n")
    k_val = jax.random.PRNGKey(cfg.seed + 3)   # fixed forever, see val_loss

    idx_rng = np.random.default_rng(cfg.seed + 1)
    aug_rng = np.random.default_rng(cfg.seed + 2)
    for step in range(1, cfg.steps + 1):
        idx = idx_rng.integers(0, len(train), size=cfg.batch)
        obs_np, chunks_np = train.batch(idx, stats, cfg.crop, rng=aug_rng)
        obs = {k: jnp.asarray(v) for k, v in obs_np.items()}
        key, k_step = jax.random.split(key)
        params, ema, opt_state, loss, gnorm = train_step(
            params, ema, opt_state, k_step, obs, jnp.asarray(chunks_np))

        if step % cfg.log_every == 0:
            if not np.isfinite(float(loss)):
                raise FloatingPointError(f"loss NaN/inf at step {step}")
            print(f"step {step:6d}  loss {float(loss):.5f}  grad_norm {float(gnorm):.3f}",
                  flush=True)
            with log_path.open("a") as f:
                f.write(f"{step},{float(loss):.6f},{float(gnorm):.4f},,,,\n")
            if wb:
                wb.log({"fm_loss": float(loss), "grad_norm": float(gnorm)}, step=step)

        if step % cfg.eval_every == 0 or step == cfg.steps:
            key, k_e = jax.random.split(key)
            vloss = float(val_loss(ema, k_val))
            mse, sstd, clamp = evaluate(ema, k_e)
            print(f"step {step:6d}  val_loss {vloss:.5f}  sampler MSE {mse:.6f}  "
                  f"sampled_std {sstd:.3f}  clamp>1 {100*clamp:.2f}%", flush=True)
            with log_path.open("a") as f:
                f.write(f"{step},{float(loss):.6f},{float(gnorm):.4f},{vloss:.6f},"
                        f"{mse:.6f},{sstd:.4f},{clamp:.4f}\n")
            if wb:
                wb.log({"val_loss": vloss, "sampler_mse": mse, "sampled_std": sstd,
                        "clamp_frac": clamp}, step=step)
            # rolling checkpoint each eval: crash-safe + enables mid-run curves
            # (params.msgpack = EMA; params_raw.msgpack = un-averaged weights —
            #  reference repo graded raw, and EMA 0.9999 lags ~10k steps)
            (args.out / "params.msgpack").write_bytes(serialization.to_bytes(ema))
            (args.out / "params_raw.msgpack").write_bytes(serialization.to_bytes(params))

        snap_every = max(1, cfg.steps // cfg.n_ckpts)
        if step % snap_every == 0:
            (args.out / f"params_{step:06d}.msgpack").write_bytes(
                serialization.to_bytes(ema))
            (args.out / f"params_raw_{step:06d}.msgpack").write_bytes(
                serialization.to_bytes(params))

    (args.out / "params.msgpack").write_bytes(serialization.to_bytes(ema))
    (args.out / "params_raw.msgpack").write_bytes(serialization.to_bytes(params))
    save_stats(stats, args.out / "stats.json")
    (args.out / "config.json").write_text(json.dumps(run_cfg, indent=2))
    if wb:
        wb.finish()
    print(f"saved to {args.out}/")


if __name__ == "__main__":
    main()
