"""H1: counterfactual-handover probe (bimanual_assembly).

Restore a demo's initial object placement (raw dataset privileged state), replay
the demo's recorded actions to a fraction of the episode (deterministic), then
hand control to the policy. Success-from-handover localizes the failure:
terminal-skill gap (fails even from 90%) vs compounding drift (fails only from
early handover).

    python -m fmpolicy.probes.handover_probe <ckpt> \
        --raw datasets/raw/dexjoco_raw_datasets/bimanual_assembly \
        --fracs 0.5 0.9 --n-demos 10 --exec-steps 8 --n-steps 30
"""
import argparse
import json
import os
from collections import deque
from datetime import datetime
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from fmpolicy.data import load_stats, normalize, unnormalize
from fmpolicy.policy import euler_sample
from fmpolicy.vision import VisionVelocityNet
from fmpolicy.eval_sim import resize96, center_crop, rotvec_to_env_action_dual

# raw assembly state layout (panda_bimanual_assembly_env.py obs space):
# 0:14 tcp(r7+l7) | 14:46 hands(r16+l16) | 46:53 socket_ori | 53:60 peg_ori | 60 delta_h
SOCKET_SL, PEG_SL, DH_IDX = slice(46, 53), slice(53, 60), 60


def restore_initial(env, s0: np.ndarray) -> None:
    """Mirror env.reset()'s placement surgery with recorded values."""
    raw = env.unwrapped
    import mujoco
    env.reset()  # full reset first (counters, mocap, homes); then override placement
    dh = float(s0[DH_IDX])
    raw.delta_h = np.float64(dh)
    table_pos = raw._model.body("table").pos
    table_pos[2] = dh + raw._table_z
    raw._model.body("table").pos = table_pos
    for gid in raw._table_leg_geom_ids:
        raw._model.geom_size[gid, 1] = raw._table_leg_half_len0[gid] + dh
    sock, peg = s0[SOCKET_SL], s0[PEG_SL]
    raw._set_free_joint_pose(raw._socket_qpos_adr, raw._socket_qvel_adr,
                             sock[:3].astype(np.float64), sock[3:].astype(np.float64))
    raw._set_free_joint_pose(raw._peg_qpos_adr, raw._peg_qvel_adr,
                             peg[:3].astype(np.float64), peg[3:].astype(np.float64))
    raw._socket_ori_pose = sock.astype(np.float64).copy()
    raw._peg_ori_pose = peg.astype(np.float64).copy()
    mujoco.mj_forward(raw._model, raw._data)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("ckpt", type=Path)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--fracs", type=float, nargs="+", default=[0.5, 0.9])
    p.add_argument("--n-demos", type=int, default=10)
    p.add_argument("--exec-steps", type=int, default=8)
    p.add_argument("--n-steps", type=int, default=30)
    p.add_argument("--zero-action", action="store_true",
                   help="control: after replay-to-X, hold current pose instead of running "
                        "the policy (measures controller-momentum trivial successes)")
    args = p.parse_args()

    cfg = json.loads((args.ckpt / "config.json").read_text())
    stats = load_stats(args.ckpt / "stats.json")
    H, A, P_, n_obs = cfg["horizon"], cfg["action_dim"], cfg["proprio_dim"], cfg["n_obs"]
    crop = cfg.get("crop", 0)
    S = crop if crop else 96
    cam_keys = [c.split(".")[-1] for c in cfg["cameras"]]
    assert A == 44, "assembly probe expects dual-arm ckpt"

    model = VisionVelocityNet(unet_dims=tuple(cfg.get("unet_dims", (256, 512, 1024))))
    dummy = {"imgs": jnp.zeros((1, n_obs, len(cam_keys), S, S, 3), dtype=jnp.uint8),
             "proprio": jnp.zeros((1, n_obs, P_))}
    params = serialization.from_bytes(
        model.init(jax.random.PRNGKey(0), jnp.zeros((1, H, A)), jnp.zeros(1), dummy),
        (args.ckpt / "params.msgpack").read_bytes())

    @jax.jit
    def sample_chunk(params, key, obs):
        return euler_sample(model.apply, params, key, obs, (1, H, A), n_steps=args.n_steps)

    import sys
    sys.path = [q for q in sys.path if q not in ("", str(Path.cwd()))]
    from dexjoco.tasks import CONFIG_MAPPING
    env = CONFIG_MAPPING["bimanual_assembly"]().get_environment(
        policy_mode=True, render_mode="rgb_array", randomize=False, seed=0)
    env.unwrapped.hz = 10**9

    def make_frame(obs):
        f = np.stack([resize96(np.asarray(obs[k])) for k in cam_keys])
        if crop:
            f = np.stack([center_crop(x, crop) for x in f])
        pr = np.asarray(obs["state"], dtype=np.float32).squeeze()[:P_]
        return f, normalize(pr, stats["state"]).astype(np.float32)

    demos = np.load(args.raw, allow_pickle=True)   # prepared npz (see docs/experiments)
    n_avail = int(demos["n"])
    results = []
    key = jax.random.PRNGKey(0)
    for i in range(min(args.n_demos, n_avail)):
        name = str(demos[f"ep{i}_name"])
        s0 = demos[f"ep{i}_state0"]
        states_rec = demos[f"ep{i}_states"]
        acts = demos[f"ep{i}_actions"].astype(np.float64)   # [T, 44]
        T = len(acts)
        for frac in args.fracs:
            t_hand = int(T * frac)
            restore_initial(env, s0)
            # frac=0: one hold-pose step (action = restored pose) to obtain a
            # wrapper-shaped obs; single physics tick, negligible state change
            hold = np.concatenate([s0[0:3], s0[3:7], s0[7:10], s0[10:14], s0[14:30], s0[30:46]])
            obs, _, term, trunc, info = env.step(hold)
            # replay demo actions to handover (deterministic given actions)
            for t in range(t_hand):
                obs, _, term, trunc, info = env.step(rotvec_to_env_action_dual(acts[t]))
                if term:
                    break
            if term:   # demo replay itself finished the task before handover
                results.append({"demo": name, "frac": frac, "handover_dev": 0.0,
                                "success": True, "note": "replay_completed", "steps": t})
                print(f"{name} f={frac}: replay completed task pre-handover")
                continue
            # replay-fidelity check: tcp positions vs recorded state at t_hand
            s_rec = states_rec[min(t_hand, T - 1)]
            s_now = np.asarray(obs["state"]).squeeze()
            dev = float(max(np.abs(s_now[0:3] - s_rec[0:3]).max(),
                            np.abs(s_now[7:10] - s_rec[7:10]).max()))
            # policy takeover (or zero-action hold control)
            if args.zero_action:
                s_now0 = np.asarray(obs["state"]).squeeze()
                hold_a = np.concatenate([s_now0[0:3], s_now0[3:7], s_now0[7:10],
                                         s_now0[10:14], s_now0[14:30], s_now0[30:46]])
                success, steps = False, t_hand
                while steps < 1500:
                    obs, _, term, trunc, info = env.step(hold_a)
                    steps += 1
                    if term or trunc:
                        success = bool(info.get("succeed", False))
                        break
                results.append({"demo": name, "frac": frac, "handover_dev": round(dev, 4),
                                "success": bool(success), "steps": steps, "mode": "zero_action"})
                print(f"{name} f={frac} [ZERO-ACTION]: {'SUCCESS' if success else 'failure'} ({steps})")
                continue
            buf = deque([make_frame(obs)] * n_obs, maxlen=n_obs)
            success, steps, done = False, t_hand, False
            while steps < 1500 and not done:
                key, k = jax.random.split(key)
                pobs = {"imgs": jnp.asarray(np.stack([f for f, _ in buf])[None]),
                        "proprio": jnp.asarray(np.stack([pr for _, pr in buf])[None])}
                chunk = np.asarray(sample_chunk(params, k, pobs))[0]
                chunk = unnormalize(np.clip(chunk, -1, 1), stats["action"])
                for j in range(min(args.exec_steps, H)):
                    obs, _, term, trunc, info = env.step(rotvec_to_env_action_dual(chunk[j]))
                    buf.append(make_frame(obs))
                    steps += 1
                    if term or trunc or steps >= 1500:
                        success = bool(info.get("succeed", False))
                        done = True
                        break
            results.append({"demo": name, "frac": frac, "handover_dev": round(dev, 4),
                            "success": bool(success), "steps": steps})
            print(f"{name} f={frac}: dev={dev:.3f} {'SUCCESS' if success else 'failure'} ({steps})")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = args.ckpt / f"handover_probe_{stamp}.json"
    out.write_text(json.dumps({"fracs": args.fracs, "results": results}, indent=2))
    for frac in args.fracs:
        rs = [r for r in results if r["frac"] == frac]
        print(f"frac {frac}: {sum(r['success'] for r in rs)}/{len(rs)} "
              f"(mean handover_dev {np.mean([r.get('handover_dev', 0) for r in rs]):.3f})")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
