"""Rollout probe: record ego frames + action-sample spread per step.

Stage 1 of the side-by-side uncertainty video. Runs under the dexjoco env:

    python -m fmpolicy.probes.spread_probe <ckpt> --seed 26 --exec-steps 8 --n-steps 30

Writes <ckpt>/probe_seed<S>_<stamp>.npz  (frames [T,H,W,3] u8, std_all [T], std_xyz [T],
success, steps). Render with probes/spread_video.py (training env).
"""
import argparse
import os
import random
from collections import deque
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np

from fmpolicy.contracts import positive_int, resolve_exec_steps
from fmpolicy.policy import euler_sample
from fmpolicy.runtime.actions import action_adapter, decode_action_chunk
from fmpolicy.runtime.checkpoint import load_policy_bundle
from fmpolicy.runtime.preprocessing import VisionObservationProcessor

N_SPREAD = 16   # chunks sampled per replan for the spread estimate


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("ckpt", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--n-steps", type=positive_int, default=30)
    p.add_argument("--exec-steps", type=positive_int, default=8)
    args = p.parse_args()

    bundle = load_policy_bundle(args.ckpt)
    if bundle.model_type != "vision_unet":
        raise ValueError("spread probe requires a vision checkpoint")
    cfg, stats = bundle.config, bundle.stats
    H, A, n_obs = cfg["horizon"], cfg["action_dim"], cfg["n_obs"]
    exec_steps = resolve_exec_steps(args.exec_steps, H)
    to_env = action_adapter(A)
    processor = VisionObservationProcessor.from_config(cfg, stats["state"])
    model, params = bundle.model, bundle.params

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

    make_frame = processor

    np.random.seed(args.seed)
    random.seed(args.seed)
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
        exec_chunk = decode_action_chunk(chunks[0], stats["action"])
        for j in range(exec_steps):
            env_a = to_env(exec_chunk[j])
            actions_log.append(env_a)
            obs, _, term, trunc, info = env.step(env_a)
            qpos_log.append(raw._data.qpos.copy())
            qvel_log.append(raw._data.qvel.copy())
            buf.append(make_frame(obs))
            frames.append(np.asarray(obs[processor.cameras[0]])[::2, ::2])   # ego at 320x320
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
