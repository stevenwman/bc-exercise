# State-Only Flow-Matching Policy for DexJoCo water_plant — Design Spec

**Date:** 2026-07-09 (updated: JAX/Flax stack)
**Status:** approved design, guidance-based implementation (Steven writes the code, Claude provides per-milestone specs/pointers/fragments)

**Framework:** JAX + Flax (linen API) + optax. Numpy for data loading.

## Goal

Implement a flow-matching (FM) policy from scratch as a learning exercise, on the
DexJoCo `water_plant` task. Version ladder:

- **v1 (this spec):** state-only MLP policy — no vision, minimal moving parts,
  FM math fully exposed.
- **v2:** add scratch-CNN vision encoders (LeRobot dataset, 23-d proprio + 2 cameras).
- **v3:** DiT-style velocity network with adaLN-Zero conditioning.

The FM core (`fm.py`) is written once in v1 and survives all versions.

## Definition of Done (v1)

Policy trained on 100 raw demos rolls out in the DexJoCo simulator
(`rand_obj` regime) and achieves a nonzero success rate over 50 episodes.
Intermediate milestones each have their own pass criteria (see Milestones).

## Data

**Source:** `DexJoCo/DexJoCo-Datasets-Raw` (HF), `water_plant` task only,
`replay.zarr` arrays only (no videos):

```bash
hf download DexJoCo/DexJoCo-Datasets-Raw --repo-type=dataset \
  --include "dexjoco_raw_datasets/water_plant/*/replay.zarr/**" \
  --local-dir ./datasets/raw
```

**Per-episode arrays** (verified against HF repo, episode `water_plant_demo_10_2026-02-05_19-50-27_886249`):

| array | shape | dtype | use |
|---|---|---|---|
| `data/state` | [T, 1, 38] | f32 | observation (squeeze axis 1) |
| `data/action_rotvec` | [T, 22] | f64 | training target |
| `data/action` | [T, 23] | f64 | ignored (quaternion layout) |
| `data/timestamp` | [T] | f64 | ignored (30 fps uniform) |

T ≈ 300 per episode, 100 episodes, whole dataset fits in RAM.

**State layout (38-d)** — verified against
`dexjoco/dexjoco/dexjoco/sim/envs/panda_water_plant_env.py` (obs space at
L214-236, reset-time sampling at L417-438):

| dims | field | time-varying? |
|---|---|---|
| 0:7 | `tcp_pose` (pos 3 + quat 4) | per step |
| 7:23 | `gripper_pose` (16 hand joints) | per step |
| 23:30 | `spray_ori_pose` — spray can **initial** pose | constant per episode |
| 30:37 | `plant_ori_pose` — plant **initial** pose | constant per episode |
| 37:38 | `table_delta_height` | constant per episode |

The last 15 dims are the privileged episode context. They are required for a
state-only policy because object placement and table height are randomized per
episode (`rand_obj` regime); without them the task is unobservable. The
converter strips these dims from the LeRobot release (`state: [null, 23]`),
which is why v1 uses the raw dataset.

**Action layout (22-d rotvec):** TCP position 3 + TCP rotation-vector 3 +
16 hand joints. This matches what the DexJoCo policy-mode env consumes after
its internal rotvec→quat conversion (README "Data Format" section).

## Problem Formulation

Behavior cloning with action chunking:

- Observation `o_t` = 38-d state at step t, normalized.
- Target `A_t` = actions `[t : t+4]` from `action_rotvec`, normalized,
  flattened to 88-d. At episode end, pad by repeating the final action.
- Execution: predict 4 actions, execute all 4, replan (H_pred = H_exec = 4).

## Flow Matching (linear-path CFM)

Single convention used everywhere:

- `t = 0` is noise, `t = 1` is data.
- `x_0 ~ N(0, I)` in R^88, `x_1` = normalized flattened action chunk.
- Interpolation: `x_t = (1 - t) * x_0 + t * x_1`.
- Target velocity: `v* = x_1 - x_0` (constant along the path).
- Loss: `E_{t~U(0,1), x_0, (o,x_1)~D} || v_theta(x_t, t, o) - v* ||^2`.
- Sampling: Euler integration, 10 steps: start `x ~ N(0,I)` at `t=0`,
  repeat `x <- x + (1/10) * v_theta(x, t, o)`, `t <- t + 1/10`.

Knobs deliberately deferred: Beta-skewed t-sampling (pi0-style), higher-order
integrators, guidance. Note π0's published convention runs time in the
opposite direction; ours is self-consistent, do not mix sources.

## Normalization

- Per-dim min/max over the training split → scale to [-1, 1], for both state
  (38) and action (22, applied per-step before flattening).
- Guard against zero-range dims (constant channels): if `max - min < eps`,
  map to 0.
- Stats computed once from training episodes, saved to JSON alongside
  checkpoints; eval must load the same stats. Quaternion dims get no special
  treatment in v1 (demos come from one hemisphere; revisit only if it bites).

## Model (v1 velocity network)

Concat-MLP:

```
inputs:  x_t flat (88) | cond = normalized state (38) | t_emb (128)
t_emb:   sinusoidal embedding of t -> 2-layer MLP -> 128
body:    concat -> Linear(254 -> 512) -> 3x residual blocks
         [LayerNorm -> Linear -> SiLU -> Linear, skip connection], width 512
head:    Linear(512 -> 88) -> reshape [4, 22]
```

~1M params. No adaLN, no attention — conditioning via plain concat is the v1
point of comparison for v2/v3.

## Training

- optax.adamw, lr 1e-4, cosine decay, batch 256, ~20k steps (dataset is tiny;
  adjust on evidence).
- EMA of params (decay 0.999, jax.tree.map or optax.ema) used for eval.
- Checkpoints: params serialized with flax.serialization (or orbax) — no
  torch dependency anywhere.
- Split: 90/10 train/val **by episode**.
- Val metrics: (a) FM loss on val set; (b) full-sampler action MSE — run the
  10-step Euler sampler on val observations, compare to ground-truth chunks in
  unnormalized action space. (b) is the metric that tracks real quality.
- Logging: local (matplotlib/CSV or tensorboard, implementer's choice).
- Seeded RNG for reproducibility.

## Evaluation (sim rollout)

- Runs in the `dexjoco` conda env (`environment-dexjoco.yaml`) with CPU jax +
  flax pip-installed into it (inference on 88-d chunks needs no GPU); the
  fmpolicy package must import without training-only deps.
- Instantiate the water_plant env directly with `policy_mode=True,
  render_mode="rgb_array"` via `TaskConfig.get_environment` (README "Headless
  Rendering"), same `rand_obj` regime as demos.
- Per step: build 38-d state vector from the env obs dict in training order
  (`tcp_pose, gripper_pose, spray_ori_pose, plant_ori_pose,
  table_delta_height`), normalize with saved stats, Euler-sample a chunk,
  unnormalize, execute 4 actions sequentially, replan.
- Action interface detail (rotvec 22-d vs env-native quat 23-d conversion) is
  resolved at milestone 5 by reading `docs/custom_policy_integration.md` and
  `dexjoco_openpi_client/dexjoco_openpi_env.py` — not assumed here.
- Success: env's own success signal, 50 episodes, report success rate.
- Known caveat: privileged-state policy is not comparable to the paper's
  image-based baselines. Accepted — the goal is FM practice, not benchmark
  entries.

## Repo Layout

```
flow_exercise/
├── src/fmpolicy/
│   ├── config.py        # single dataclass: dims, H, lr, paths, seed
│   ├── fm.py            # interpolate / loss / euler_sample — pure tensor fns
│   ├── data.py          # zarr -> numpy loading, normalization, Dataset
│   ├── model.py         # t-embedding, residual MLP velocity net
│   ├── train.py         # training loop, EMA, val, checkpointing
│   └── eval_sim.py      # DexJoCo rollout (run under dexjoco conda env)
├── datasets/            # raw download (gitignored)
├── docs/superpowers/specs/   # this spec
└── test.ipynb           # scratch exploration
```

`fm.py` depends only on jax — pure functions taking `apply_fn`/`params`,
testable standalone (milestone 1).

## Milestones (guidance-based: spec + API pointers + fragments per milestone; Steven implements)

| # | deliverable | pass criteria |
|---|---|---|
| 1 | `fm.py` + toy 2D two-moons experiment | Euler-sampled points visually match two-moons; FM loss decreases |
| 2 | `data.py` loader + normalization + chunking | shape/padding/roundtrip asserts pass; episode boundaries respected |
| 3 | `model.py` + `train.py`, overfit 1 episode | sampler action-MSE ≈ 0 on the memorized episode |
| 4 | full training run, 100 episodes | val action-MSE plateaus; curves look sane |
| 5 | `eval_sim.py` rollout in DexJoCo | ≥ 1 success in 50 episodes (nonzero success rate) |

Each milestone gates the next. Debugging happens at the milestone where the
bug is introduced — that is the point of the ladder.

## Risks / Open Questions

- **Env API details** (obs dict exact keys at runtime, action dim expected by
  policy-mode env, success signal name) — verified at milestone 5, not before.
- **H=4 short horizon**: replan every ~133 ms; if rollouts jitter or stall,
  raising H is a config change, revisit after milestone 5.
- **lerobot/py3.13 friction**: irrelevant to v1 (no lerobot dep); resurfaces
  only in v2.
