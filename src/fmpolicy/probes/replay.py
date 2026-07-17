"""Exact replay of a recorded rollout, two modes:

  state   (default) — kinematic playback: set recorded qpos per frame, mj_forward,
          render. Pure visualization; no physics re-executed; scrub-safe.
  actions — re-step the env with the recorded action sequence (deterministic
          given seed+actions); doubles as a determinism check against the
          recorded qpos trajectory.

Runs under the dexjoco env:
    python -m fmpolicy.probes.replay <npz> --gui              # watch, state mode
    python -m fmpolicy.probes.replay <npz> --mode actions      # headless verify
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("npz", type=Path)
    p.add_argument("--mode", choices=["state", "actions"], default="state")
    p.add_argument("--gui", action="store_true")
    p.add_argument("--fps", type=float, default=30.0)
    args = p.parse_args()

    d = np.load(args.npz, allow_pickle=True)
    seed, env_name = int(d["seed"]), str(d["env_name"])
    print(f"recording: {len(d['qpos'])} steps, seed {seed}, env {env_name}, "
          f"outcome {'success' if d['success'] else 'failure'}")

    sys.path = [q for q in sys.path if q not in ("", str(Path.cwd()))]
    from dexjoco.tasks import CONFIG_MAPPING
    env = CONFIG_MAPPING[env_name]().get_environment(
        policy_mode=True, render_mode="none" if not args.gui or args.mode == "state"
        else "human", randomize=False, seed=0)
    env.unwrapped.hz = 10**9
    raw = env.unwrapped

    np.random.seed(seed)
    import random as pyr; pyr.seed(seed)
    env.reset()

    if args.mode == "state":
        import mujoco
        qpos, qvel = d["qpos"], d["qvel"]
        viewer = None
        if args.gui:
            import mujoco.viewer
            viewer = mujoco.viewer.launch_passive(raw._model, raw._data)
        for t in range(len(qpos)):
            raw._data.qpos[:] = qpos[t]
            raw._data.qvel[:] = qvel[t]
            mujoco.mj_forward(raw._model, raw._data)
            if viewer is not None:
                viewer.sync()
                time.sleep(1.0 / args.fps)
        if viewer is not None:
            viewer.close()
        print("state playback done (bit-faithful by construction)")
    else:
        actions = d["env_actions"]
        qpos_rec = d["qpos"]
        max_dev, success = 0.0, False
        for i, a in enumerate(actions):
            _, _, term, trunc, info = env.step(a)
            max_dev = max(max_dev, float(np.abs(raw._data.qpos - qpos_rec[i]).max()))
            if term or trunc:
                success = bool(info.get("succeed", False))
                break
        print(f"action replay: outcome {'success' if success else 'failure'} "
              f"(recorded {'success' if d['success'] else 'failure'}), "
              f"max |qpos deviation| vs recording = {max_dev:.2e}")


if __name__ == "__main__":
    main()
