"""Rollout probe: record ego frames + action-sample spread per step.

Stage 1 of the side-by-side uncertainty video. Runs under the dexjoco env:

    python -m fmpolicy.probes.spread_probe <ckpt> --seed 26 --exec-steps 8 --n-steps 30

Writes <ckpt>/probe_seed<S>_<stamp>.npz  (frames [T,H,W,3] u8, std_all [T], std_xyz [T],
success, steps). Render with probes/spread_video.py (training env).
"""
import argparse
import json
import os
from collections import deque
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from fmpolicy.data import load_stats, normalize, unnormalize
from fmpolicy.policy import euler_sample
from fmpolicy.vision import VisionVelocityNet
from fmpolicy.eval_sim import resize96, center_crop, rotvec_to_env_action, rotvec_to_env_action_dual

N_SPREAD = 16   # chunks sampled per replan for the spread estimate


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("ckpt", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--n-steps", type=int, default=30)
    p.add_argument("--exec-steps", type=int, default=8)
    args = p.parse_args()

    cfg = json.loads((args.ckpt / "config.json").read_text())
    stats = load_stats(args.ckpt / "stats.json")
    H, A, P_, n_obs = cfg["horizon"], cfg["action_dim"], cfg["proprio_dim"], cfg["n_obs"]
    crop = cfg.get("crop", 0)
    S = crop if crop else 96
    cam_keys = [c.split(".")[-1] for c in cfg["cameras"]]
    to_env = rotvec_to_env_action if A == 22 else rotvec_to_env_action_dual

    model = VisionVelocityNet(unet_dims=tuple(cfg.get("unet_dims", (256, 512, 1024))))
    dummy = {"imgs": jnp.zeros((1, n_obs, len(cam_keys), S, S, 3), dtype=jnp.uint8),
             "proprio": jnp.zeros((1, n_obs, P_))}
    params = serialization.from_bytes(
        model.init(jax.random.PRNGKey(0), jnp.zeros((1, H, A)), jnp.zeros(1), dummy),
        (args.ckpt / "params.msgpack").read_bytes())

    @jax.jit
    def sample_many(params, key, obs):
        obs_rep = {k: jnp.repeat(v, N_SPREAD, axis=0) for k, v in obs.items()}
        return euler_sample(model.apply, params, key, obs_rep,
                            (N_SPREAD, H, A), n_steps=args.n_steps)

    import sys
    sys.path = [q for q in sys.path if q not in ("", str(Path.cwd()))]
    from dexjoco.tasks import CONFIG_MAPPING
    env = CONFIG_MAPPING[cfg["env_name"]]().get_environment(
        policy_mode=True, render_mode="rgb_array", randomize=False, seed=0)
    env.unwrapped.hz = 10**9

    def make_frame(obs):
        f = np.stack([resize96(np.asarray(obs[k])) for k in cam_keys])
        if crop:
            f = np.stack([center_crop(x, crop) for x in f])
        pr = np.asarray(obs["state"], dtype=np.float32).squeeze()[:P_]
        return f, normalize(pr, stats["state"]).astype(np.float32)

    np.random.seed(args.seed)
    import random as pyr; pyr.seed(args.seed)
    key = jax.random.PRNGKey(args.seed)
    obs, _ = env.reset()
    buf = deque([make_frame(obs)] * n_obs, maxlen=n_obs)

    frames, std_all, std_xyz, actions_log = [], [], [], []
    qpos_log, qvel_log = [], []
    raw = env.unwrapped
    xyz_dims = [0, 1, 2] + ([22, 23, 24] if A == 44 else [])
    success, steps, done = False, 0, False

    while steps < 2000 and not done:
        key, k = jax.random.split(key)
        pobs = {"imgs": jnp.asarray(np.stack([f for f, _ in buf])[None]),
                "proprio": jnp.asarray(np.stack([p for _, p in buf])[None])}
        chunks = np.asarray(sample_many(params, k, pobs))        # [N_SPREAD, H, A] normalized
        per_step_std = chunks.std(axis=0)                        # [H, A] spread across samples
        # execute sample #0 — an ordinary policy draw; the other 15 are measurement only
        exec_chunk = unnormalize(np.clip(chunks[0], -1, 1), stats["action"])
        for j in range(min(args.exec_steps, H)):
            env_a = to_env(exec_chunk[j])
            actions_log.append(env_a)
            obs, _, term, trunc, info = env.step(env_a)
            qpos_log.append(raw._data.qpos.copy())
            qvel_log.append(raw._data.qvel.copy())
            buf.append(make_frame(obs))
            frames.append(np.asarray(obs[cam_keys[0]])[::2, ::2])   # ego at 320x320
            std_all.append(float(per_step_std[j].mean()))
            std_xyz.append(float(per_step_std[j][xyz_dims].mean()))
            steps += 1
            if term or trunc or steps >= 2000:
                success = bool(info.get("succeed", False))
                done = True
                break

    from datetime import datetime
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = args.ckpt / f"probe_seed{args.seed}_{stamp}.npz"
    np.savez_compressed(out, frames=np.stack(frames), std_all=np.array(std_all),
                        std_xyz=np.array(std_xyz), success=success, steps=steps,
                        env_actions=np.stack(actions_log), seed=args.seed,
                        env_name=cfg["env_name"],
                        qpos=np.stack(qpos_log), qvel=np.stack(qvel_log))
    print(f"{'success' if success else 'failure'} ({steps} steps) -> {out}")


if __name__ == "__main__":
    main()
