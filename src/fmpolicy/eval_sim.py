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

from fmpolicy.contracts import positive_int, resolve_exec_steps
from fmpolicy.data import normalize
from fmpolicy.policy import euler_sample
from fmpolicy.runtime.actions import (
    action_adapter,
    decode_action_chunk,
    dual_arm_to_env,
    single_arm_to_env,
)
from fmpolicy.runtime.checkpoint import load_policy_bundle
from fmpolicy.runtime.preprocessing import VisionObservationProcessor, resize_rgb
from fmpolicy.runtime.rollout import execute_chunk

MAX_STEPS = 2000  # guard: env terminates itself at 1000


def rotvec_to_env_action(action: np.ndarray) -> np.ndarray:
    """Single-arm: [xyz, rotvec, hand16](22) -> [xyz, quat(sf), hand16](23)."""
    return single_arm_to_env(action)


def rotvec_to_env_action_dual(action: np.ndarray) -> np.ndarray:
    """Dual-arm: [r_xyz, r_rv, r_hand16, l_xyz, l_rv, l_hand16](44)
    -> [r_xyz, r_quat, l_xyz, l_quat, r_hand16, l_hand16](46).
    NOTE the layout change: hand blocks move to the END (mirrors upstream
    DexJoCoOpenPIEnv._process_action)."""
    return dual_arm_to_env(action)


def resize96(img: np.ndarray, res: int = 96) -> np.ndarray:
    """Backward-compatible name for canonical PyAV/libswscale resizing."""
    return resize_rgb(img, res)


def center_crop(img: np.ndarray, size: int) -> np.ndarray:
    """Backward-compatible re-export for older probe imports."""
    from fmpolicy.runtime.preprocessing import center_crop as canonical_center_crop

    return canonical_center_crop(img, size)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("ckpt", type=Path)
    p.add_argument("--env-name", default=None,
                   help="default: env recorded in the checkpoint's config.json")
    p.add_argument("--episodes", type=positive_int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-steps", type=positive_int, default=10, help="Euler steps")
    p.add_argument("--exec-steps", type=positive_int, default=None,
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

    bundle = load_policy_bundle(args.ckpt, args.params)
    cfg, stats = bundle.config, bundle.stats
    if args.env_name is None:
        args.env_name = cfg.get("env_name", "water_plant")
        print(f"env from checkpoint config: {args.env_name}")
    model_type = bundle.model_type
    horizon = bundle.horizon
    act_dim = bundle.action_dim
    exec_steps = resolve_exec_steps(args.exec_steps, horizon)
    to_env_action = action_adapter(act_dim)

    # ---------------------------------------------------------------- model
    if model_type == "vision_unet":
        n_obs = cfg["n_obs"]
        processor = VisionObservationProcessor.from_config(cfg, stats["state"])
        need_cameras = True
    else:
        need_cameras = args.render

    model, params, params_path = bundle.model, bundle.params, bundle.params_path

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
        make_frame = processor

        def plan(key, buf) -> np.ndarray:
            imgs = jnp.asarray(np.stack([f for f, _ in buf])[None])      # [1, n_obs, 2, S, S, 3]
            proprio = jnp.asarray(np.stack([p for _, p in buf])[None])   # [1, n_obs, 23]
            chunk = np.asarray(sample_chunk(params, key, {"imgs": imgs, "proprio": proprio}))[0]
            return decode_action_chunk(chunk, stats["action"])
    else:
        def plan_state(key, state_vec) -> np.ndarray:
            cond = jnp.asarray(normalize(state_vec, stats["state"])[None])
            chunk = np.asarray(sample_chunk(params, key, cond))[0]
            return decode_action_chunk(chunk, stats["action"])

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

            def update_history(new_obs, _env_action, _info, history=buf, preprocess=make_frame):
                history.append(preprocess(new_obs))
        else:
            update_history = None

        while steps < MAX_STEPS:
            key, k_plan = jax.random.split(key)
            if model_type == "vision_unet":
                chunk = plan(k_plan, buf)
            else:
                state = np.asarray(obs["state"], dtype=np.float32).squeeze()
                chunk = plan_state(k_plan, state)

            execution = execute_chunk(
                env,
                chunk,
                exec_steps,
                to_env_action,
                max_steps=MAX_STEPS - steps,
                on_step=update_history,  # vision history updates after EVERY env step
            )
            obs = execution.observation
            steps += execution.executed
            if execution.done:
                success = execution.success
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
                  "n_euler_steps": args.n_steps, "exec_steps": exec_steps,
                  "params_file": params_path.name, "datetime": stamp,
                  "success_rate": rate, "episodes": results}
        exec_tag = exec_steps
        # snapshot tag + timestamp: no two evals can ever share a filename
        ptag = "final" if params_path.name == "params.msgpack" else \
            params_path.stem.replace("params_", "s")
        out = (args.ckpt / f"eval_{args.env_name}_{ptag}_n{args.n_steps}_exec{exec_tag}"
                           f"_seed{args.seed}_{num_success}of{n}_{stamp}.json")
        out.write_text(json.dumps(report, indent=2))
        print(f"per-episode seeds saved to {out}")


if __name__ == "__main__":
    main()
