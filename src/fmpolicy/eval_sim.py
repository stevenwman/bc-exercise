"""Roll out a trained policy (state MLP or vision UNet) in DexJoCo, report SR.

Runs under the `dexjoco` conda env:

    python -m fmpolicy.eval_sim checkpoints/fm_h8_noise_big --episodes 50 --n-steps 20 --exec-steps 4
    python -m fmpolicy.eval_sim checkpoints/vis_fm --episodes 50 --n-steps 50 --exec-steps 8

Policy family is auto-detected from the checkpoint's config.json ("model" key).
Vision checkpoints force camera rendering on (they need the pixels).
"""

import argparse
import json
import os
from collections import deque
from pathlib import Path

# Must be set before jax import: without it XLA grabs 75% of VRAM per process,
# which forbids concurrent evals (and starves training).
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization
from scipy.spatial.transform import Rotation as R

from fmpolicy.data import load_stats, normalize, unnormalize
from fmpolicy.policy import RegressionMLP, VelocityMLP, euler_sample

ACTION_DIM = 22
MAX_STEPS = 2000  # guard: env terminates itself at 1000


def rotvec_to_env_action(action: np.ndarray) -> np.ndarray:
    """Single-arm: [xyz, rotvec, hand16](22) -> [xyz, quat(sf), hand16](23)."""
    xyz, rotvec, hand = action[:3], action[3:6], action[6:22]
    quat = R.from_rotvec(rotvec).as_quat(scalar_first=True)
    return np.concatenate([xyz, quat, hand])


def rotvec_to_env_action_dual(action: np.ndarray) -> np.ndarray:
    """Dual-arm: [r_xyz, r_rv, r_hand16, l_xyz, l_rv, l_hand16](44)
    -> [r_xyz, r_quat, l_xyz, l_quat, r_hand16, l_hand16](46).
    NOTE the layout change: hand blocks move to the END (mirrors upstream
    DexJoCoOpenPIEnv._process_action)."""
    r_xyz, r_rv, r_hand = action[:3], action[3:6], action[6:22]
    l_xyz, l_rv, l_hand = action[22:25], action[25:28], action[28:44]
    r_quat = R.from_rotvec(r_rv).as_quat(scalar_first=True)
    l_quat = R.from_rotvec(l_rv).as_quat(scalar_first=True)
    return np.concatenate([r_xyz, r_quat, l_xyz, l_quat, r_hand, l_hand])


def resize96(img: np.ndarray, res: int = 96) -> np.ndarray:
    """[640, 640, 3] uint8 -> [res, res, 3] uint8 (PIL bilinear, matches cache)."""
    from PIL import Image
    return np.asarray(Image.fromarray(img).resize((res, res), Image.BILINEAR))


def center_crop(img: np.ndarray, size: int) -> np.ndarray:
    o = (img.shape[0] - size) // 2
    return img[o:o + size, o:o + size]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("ckpt", type=Path)
    p.add_argument("--env-name", default=None,
                   help="default: env recorded in the checkpoint's config.json")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-steps", type=int, default=10, help="Euler steps")
    p.add_argument("--exec-steps", type=int, default=None,
                   help="execute first K of the predicted H actions (default: all)")
    p.add_argument("--render", action="store_true",
                   help="force camera rendering on (vision ckpts force it anyway)")
    p.add_argument("--gui", action="store_true",
                   help="interactive MuJoCo viewer at realtime speed")
    p.add_argument("--replay-seed", type=int, default=None,
                   help="re-run exactly one episode by its recorded seed")
    p.add_argument("--params", type=Path, default=None,
                   help="specific snapshot file (e.g. params_040000.msgpack); "
                        "default: <ckpt>/params.msgpack")
    args = p.parse_args()

    cfg = json.loads((args.ckpt / "config.json").read_text())
    if args.env_name is None:
        args.env_name = cfg.get("env_name", "water_plant")
        print(f"env from checkpoint config: {args.env_name}")
    model_type = cfg.get("model", "state")
    horizon = cfg["horizon"]
    act_dim = cfg.get("action_dim") or ACTION_DIM   # 22 single-arm, 44 bimanual
    to_env_action = rotvec_to_env_action if act_dim == 22 else rotvec_to_env_action_dual
    stats = load_stats(args.ckpt / "stats.json")

    # ---------------------------------------------------------------- model
    if model_type == "vision_unet":
        from fmpolicy.vision import VisionVelocityNet
        n_obs = cfg["n_obs"]
        crop = cfg.get("crop", 0)
        res = cfg.get("res", 96)
        img_size = crop if crop else res
        model = VisionVelocityNet(unet_dims=tuple(cfg.get("unet_dims", (256, 512, 1024))))
        cam_keys = [c.split(".")[-1] for c in cfg.get(
            "cameras", ["observation.images.front", "observation.images.wrist"])]
        dummy_obs = {"imgs": jnp.zeros((1, n_obs, len(cam_keys), img_size, img_size, 3),
                                       dtype=jnp.uint8),
                     "proprio": jnp.zeros((1, n_obs, cfg["proprio_dim"]))}
        template = model.init(jax.random.PRNGKey(0),
                              jnp.zeros((1, horizon, act_dim)), jnp.zeros(1), dummy_obs)
        need_cameras = True
    else:
        policy = cfg["policy"]
        hidden, n_blocks = cfg.get("hidden", 512), cfg.get("n_blocks", 3)
        state_dim = cfg.get("state_dim", 38)
        if policy == "fm":
            model = VelocityMLP(hidden=hidden, n_blocks=n_blocks)
            dummy = (jnp.zeros((1, horizon, act_dim)), jnp.zeros(1), jnp.zeros((1, state_dim)))
        else:
            model = RegressionMLP(horizon=horizon, action_dim=act_dim,
                                  hidden=hidden, n_blocks=n_blocks)
            dummy = (jnp.zeros((1, state_dim)),)
        template = model.init(jax.random.PRNGKey(0), *dummy)
        need_cameras = args.render

    params_path = args.params or (args.ckpt / "params.msgpack")
    params = serialization.from_bytes(template, params_path.read_bytes())

    @jax.jit
    def sample_chunk(params, key, cond):
        if model_type == "state" and cfg["policy"] == "regr":
            return model.apply(params, cond)
        return euler_sample(model.apply, params, key, cond,
                            (1, horizon, act_dim), n_steps=args.n_steps)

    # ---------------------------------------------------------------- env
    # The flow_exercise repo root contains a `dexjoco/` clone that shadows the
    # installed package when cwd is on sys.path. Drop cwd before importing.
    import sys
    sys.path = [q for q in sys.path if q not in ("", str(Path.cwd()))]
    from dexjoco.tasks import CONFIG_MAPPING

    render_mode = ("human" if args.gui
                   else ("rgb_array" if (need_cameras or args.render) else "none"))
    env = CONFIG_MAPPING[args.env_name]().get_environment(
        policy_mode=True,
        render_mode=render_mode,
        randomize=False,  # rand_obj regime: object/table randomization only
        seed=args.seed,
    )
    if not args.gui:
        # env.step() sleeps to hold 30 Hz realtime pacing; kill it for headless eval
        env.unwrapped.hz = 10**9

    # ---------------------------------------------------------------- obs -> plan
    if model_type == "vision_unet":
        def make_frame(obs) -> tuple[np.ndarray, np.ndarray]:
            """env obs -> ([2cams, S, S, 3] u8, [23] f32 normalized proprio)."""
            frame = np.stack([resize96(np.asarray(obs[k]), res) for k in cam_keys])
            if crop:
                frame = np.stack([center_crop(f, crop) for f in frame])
            proprio = np.asarray(obs["state"], dtype=np.float32).squeeze()[:cfg["proprio_dim"]]
            return frame, normalize(proprio, stats["state"]).astype(np.float32)

        def plan(key, buf) -> np.ndarray:
            imgs = jnp.asarray(np.stack([f for f, _ in buf])[None])      # [1, n_obs, 2, S, S, 3]
            proprio = jnp.asarray(np.stack([p for _, p in buf])[None])   # [1, n_obs, 23]
            chunk = np.asarray(sample_chunk(params, key, {"imgs": imgs, "proprio": proprio}))[0]
            return unnormalize(np.clip(chunk, -1, 1), stats["action"])
    else:
        def plan_state(key, state_vec) -> np.ndarray:
            cond = jnp.asarray(normalize(state_vec, stats["state"])[None])
            chunk = np.asarray(sample_chunk(params, key, cond))[0]
            return unnormalize(np.clip(chunk, -1, 1), stats["action"])

    # ---------------------------------------------------------------- episodes
    if args.replay_seed is not None:
        ep_seeds = [args.replay_seed]
    else:
        ep_seeds = [args.seed * 10_000 + ep for ep in range(args.episodes)]

    results = []
    num_success = 0
    for ep, ep_seed in enumerate(ep_seeds):
        np.random.seed(ep_seed)              # deterministic reset randomization
        import random as _pyrandom
        _pyrandom.seed(ep_seed)              # visual rand (rand_full only)
        key = jax.random.PRNGKey(ep_seed)    # deterministic policy noise
        obs, _ = env.reset()
        success, steps = False, 0

        if model_type == "vision_unet":
            f0 = make_frame(obs)
            buf = deque([f0] * n_obs, maxlen=n_obs)   # seed history with first frame

        while steps < MAX_STEPS:
            key, k_plan = jax.random.split(key)
            if model_type == "vision_unet":
                chunk = plan(k_plan, buf)
            else:
                state = np.asarray(obs["state"], dtype=np.float32).squeeze()
                chunk = plan_state(k_plan, state)

            done = False
            for act in chunk[:args.exec_steps]:
                obs, _, terminated, truncated, info = env.step(to_env_action(act))
                steps += 1
                if model_type == "vision_unet":
                    buf.append(make_frame(obs))       # history updates EVERY step
                if terminated or truncated or steps >= MAX_STEPS:
                    success = bool(info.get("succeed", False))
                    done = True
                    break
            if done:
                break

        num_success += success
        results.append({"episode": ep, "seed": ep_seed,
                        "success": bool(success), "steps": steps})
        print(f"episode {ep + 1:3d}/{len(ep_seeds)}  seed {ep_seed}  "
              f"{'success' if success else 'failure'}  ({steps} steps)  "
              f"running rate {num_success}/{ep + 1}")

    n = len(ep_seeds)
    rate = num_success / n
    print(f"\n{model_type} success rate: {num_success}/{n} ({100 * rate:.1f}%)")
    if args.replay_seed is None:
        from datetime import datetime
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        report = {"env": args.env_name, "model": model_type, "base_seed": args.seed,
                  "n_euler_steps": args.n_steps, "exec_steps": args.exec_steps,
                  "params_file": params_path.name, "datetime": stamp,
                  "success_rate": rate, "episodes": results}
        exec_tag = args.exec_steps if args.exec_steps is not None else "all"
        # snapshot tag + timestamp: no two evals can ever share a filename
        ptag = "final" if params_path.name == "params.msgpack" else \
            params_path.stem.replace("params_", "s")
        out = (args.ckpt / f"eval_{args.env_name}_{ptag}_n{args.n_steps}_exec{exec_tag}"
                           f"_seed{args.seed}_{num_success}of{n}_{stamp}.json")
        out.write_text(json.dumps(report, indent=2))
        print(f"per-episode seeds saved to {out}")


if __name__ == "__main__":
    main()
