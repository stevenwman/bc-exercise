"""H5: lock-in probe — handover from the policy's OWN recorded rollouts.

For each recorded FAILED rollout (spread_probe npz): reproduce its episode via
seeded reset, replay its own recorded env-actions to fraction X (bit-exact),
then hand control back to the policy with FRESH sampling noise. Measures where
along its own failing trajectories the episode becomes unrecoverable.

    python -m fmpolicy.probes.lockin_probe <ckpt> --fracs 0.25 0.5 0.75
"""
import argparse
import json
import os
import random
from collections import deque
from datetime import datetime
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np

from fmpolicy.contracts import positive_int, resolve_exec_steps, unit_fraction
from fmpolicy.policy import euler_sample
from fmpolicy.runtime.actions import action_adapter, decode_action_chunk
from fmpolicy.runtime.checkpoint import load_policy_bundle
from fmpolicy.runtime.preprocessing import VisionObservationProcessor


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("ckpt", type=Path)
    p.add_argument("--fracs", type=unit_fraction, nargs="+", default=[0.25, 0.5, 0.75])
    p.add_argument("--exec-steps", type=positive_int, default=8)
    p.add_argument("--n-steps", type=positive_int, default=30)
    p.add_argument("--max-steps", type=positive_int, default=1500)
    args = p.parse_args()

    bundle = load_policy_bundle(args.ckpt)
    if bundle.model_type != "vision_unet":
        raise ValueError("lock-in probe requires a vision checkpoint")
    cfg, stats = bundle.config, bundle.stats
    H, A, n_obs = cfg["horizon"], cfg["action_dim"], cfg["n_obs"]
    exec_steps = resolve_exec_steps(args.exec_steps, H)
    to_env = action_adapter(A)
    processor = VisionObservationProcessor.from_config(cfg, stats["state"])
    model, params = bundle.model, bundle.params

    @jax.jit
    def sample_chunk(params, key, obs):
        return euler_sample(model.apply, params, key, obs, (1, H, A), n_steps=args.n_steps)

    import sys
    sys.path = [q for q in sys.path if q not in ("", str(Path.cwd()))]
    from dexjoco.tasks import CONFIG_MAPPING

    make_frame = processor

    recs = sorted(args.ckpt.glob("probe_seed*.npz"))
    env = None
    results = []
    for rec_path in recs:
        d = np.load(rec_path, allow_pickle=True)
        if bool(d["success"]):
            continue                                    # only failed rollouts
        seed = int(d["seed"])
        env_name = str(d["env_name"])
        acts = d["env_actions"]
        T = len(acts)
        if env is None:
            env = CONFIG_MAPPING[env_name]().get_environment(
                policy_mode=True, render_mode="rgb_array", randomize=False, seed=0)
            env.unwrapped.hz = 10**9
        for frac in args.fracs:
            t_hand = int(T * frac)
            np.random.seed(seed)
            random.seed(seed)
            obs, _ = env.reset()
            dead = False
            for t in range(t_hand):                     # replay own actions (bit-exact)
                obs, _, term, trunc, info = env.step(acts[t])
                if term or trunc:
                    dead = True
                    break
            if dead:
                results.append({"rec": rec_path.name, "frac": frac,
                                "success": False, "note": "terminated_during_replay"})
                continue
            key = jax.random.PRNGKey(seed * 7919 + int(frac * 100))   # FRESH noise stream
            buf = deque([make_frame(obs)] * n_obs, maxlen=n_obs)
            success, steps, done = False, t_hand, False
            while steps < args.max_steps and not done:
                key, k = jax.random.split(key)
                pobs = {"imgs": jnp.asarray(np.stack([f for f, _ in buf])[None]),
                        "proprio": jnp.asarray(np.stack([pr for _, pr in buf])[None])}
                chunk = np.asarray(sample_chunk(params, k, pobs))[0]
                chunk = decode_action_chunk(chunk, stats["action"])
                for j in range(exec_steps):
                    obs, _, term, trunc, info = env.step(to_env(chunk[j]))
                    buf.append(make_frame(obs))
                    steps += 1
                    if term or trunc or steps >= args.max_steps:
                        success = bool(info.get("succeed", False))
                        done = True
                        break
            results.append({"rec": rec_path.name, "frac": frac,
                            "success": bool(success), "steps": steps})
            print(f"{rec_path.name} f={frac}: {'SUCCESS' if success else 'failure'} ({steps})")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = args.ckpt / f"lockin_probe_{stamp}.json"
    out.write_text(json.dumps({"fracs": args.fracs, "results": results}, indent=2))
    for frac in args.fracs:
        rs = [r for r in results if r["frac"] == frac and "note" not in r]
        if rs:
            print(f"frac {frac}: {sum(r['success'] for r in rs)}/{len(rs)}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
