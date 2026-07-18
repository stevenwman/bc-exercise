# flow_exercise — Project Overview

**Written:** 2026-07-12 ~17:45 (file/line references valid as of this time; repo has
no git history yet, so treat line numbers as approximate anchors and prefer the
named functions).

**What this repo is:** a from-scratch flow-matching (FM) behavior-cloning stack for
DexJoCo manipulation tasks, built as a learning ladder:

- **v1 — state-only MLP policy** (privileged 38-d state, no vision) → 70% SR on water_plant
- **v2 — vision policy** (ResNet18 ×2 cams + FiLM-conditioned 1-D UNet) → 84% on water_plant
- **v3 (planned)** — DiT-style transformer head with adaLN-Zero, same FM core

The FM math (`src/fmpolicy/policy.py`) is shared unchanged across all versions —
that invariance is the design point. Stack: JAX / flax-linen / optax. Full design
spec: `docs/superpowers/specs/2026-07-09-state-fm-policy-design.md`.

---

## 1. Data: sources and processing

Two distinct DexJoCo dataset releases are used. Both live on HuggingFace.

### 1.1 Raw dataset (used by v1, state-only)

`DexJoCo/DexJoCo-Datasets-Raw` → `datasets/raw/dexjoco_raw_datasets/<task>/`
Episode dirs (`<task>_demo_*/replay.zarr/data/`) contain:

| array | shape | notes |
|---|---|---|
| `state` | [T, 1, 38] f32 | squeeze axis 1. Layout: tcp_pose(7) + hand(16) = proprio 23, then **privileged**: spray init pose(7) + plant init pose(7) + table Δh(1) |
| `action_rotvec` | [T, 22] f64 | training target: xyz(3)+rotvec(3)+hand(16). Cast f32 |
| `action` | [T, 23] f64 | quaternion layout — ignored |

Key facts (verified against `dexjoco/dexjoco/dexjoco/sim/envs/panda_water_plant_env.py`,
reset code ~L417-438): the 15 privileged dims are **episode-constant reset snapshots**,
not live object tracking. The LeRobot release strips them (`state: [null, 23]` slice) —
a state-only policy therefore REQUIRES the raw release. Object randomization (rand_obj)
is small: ±2.5cm object xy, 0–5cm table height.

Loader: `src/fmpolicy/data.py :: load_episodes` (zarr → numpy), `split_episodes`
(by-episode, seeded), `compute_stats`/`normalize`/`unnormalize` (per-dim min/max →
[-1,1], zero-range guard). **Stats come from the train split only and are saved to
each checkpoint's `stats.json`; eval must use the same file.**

### 1.2 LeRobot v3 dataset (used by v2, vision)

`DexJoCo/DexJoCo-Datasets-LeRobot` → `datasets/dexjoco_lerobot_datasets/<task>/`
LeRobot **v3.0** layout: `data/chunk-*/file-*.parquet` (concatenated episodes),
`videos/<camera>/chunk-*/file-*.mp4` (AV1, 640×640, 30fps, multiple episodes per
file), `meta/episodes/…parquet` (per-episode row ranges `dataset_from/to_index` +
per-camera `from/to_timestamp` windows).

**One-time cache** (`src/fmpolicy/cache_vision.py`) converts this to flat training
arrays — run per task:

```
uv run python -m fmpolicy.cache_vision datasets/dexjoco_lerobot_datasets/<task> datasets/cache/<task>_96
```

Output zarr: `imgs [N, 2cams(front,wrist), 96, 96, 3] uint8`, `state [N, 23] f32`
(proprio only), `action [N, 22] f32`, `episode_ends [E]`. Decode is streaming
(pyav, per-frame resize to 96px, asserts per-episode frame counts against metadata).

**Conventions (deliberate, deployment-relevant):**
- images stored 96px **uint8**; `/255` happens ONCE, inside the model
  (`vision.py :: VisionVelocityNet.__call__`). Never normalize twice.
- actions/proprio normalized to [-1,1] via `stats.json` (train-split min/max).
- obs windows (n_obs=2 frames) and action chunks (horizon 16) are assembled at
  sample time from the per-frame cache (`train_vision.py :: WindowDataset`),
  clamped at episode boundaries (first frame repeated / last action repeated).

Caches built so far: `water_plant_96` (27,745 frames), `fold_glasses_96` (53,632 frames).

---

## 2. Results to date (all water_plant, rand_obj regime, paired episode seeds)

### v1 state-only sweep (50 episodes each; attribution fully factorial)

| config | SR | takeaway |
|---|---|---|
| 512/3 MLP, 20k steps | 10% | baseline |
| + obs-noise 0.05 | 12% | noise alone: nothing |
| 512/3, 60k steps | 6% | steps alone: overfits |
| 1024/4, 60k | 40% | capacity×steps is JOINT |
| 1024/4, 60k + noise | 60% | robustness pays only on strong models |
| + H=8 pred / exec 4 | **70%** | predict-long/execute-short |
| L2 regression baseline | 0% | multimodality is real |

v1 ceiling diagnosis: episode-constant object info = no in-flight grasp correction.

### v2 vision (ResNet18+FiLM-UNet, 100k steps, no crop, ckpt `checkpoints/20260712-153626_vis_fm`)

Matched 50-episode headline: **42/50 (84%)** at n_steps=50, exec 8 for both the
archived checkpoint and a fresh `codex-audit` reproduction. The earlier 10/10
cell and exec/Euler sweep below used smaller samples (15 paired episodes each,
evaluated 2026-07-12 ~17:10-17:35; JSONs in the checkpoint directory):

| exec steps (of 16 predicted) | Euler N | SR |
|---|---|---|
| 16 | 15 | 14/15 |
| 16 | 30 | 14/15 |
| **8** | **15** | **15/15** |
| 4 | 15 | 13/15 |
| 4 | 25 | 11/15 |
| 4 | 50 | 11/15 |
| 2 | 15 | 9/15 |

Reading (n=15 ⇒ ±1-2 episodes is noise): plateau for exec ∈ {8,16}; degradation at
exec ≤ 4 — replanning too often *hurts* here (each replan re-rolls sampler noise;
no inter-chunk blending is implemented, so short exec = more discontinuities).
Euler N is inert above ~15, consistent with near-straight rectified paths.
v1→v2 on the same task and FM core: 70% → 84% — confirms the information-
constraint diagnosis, not an algorithm change.

### v2 fold_glasses — crop ablation (evaluated 2026-07-12 ~23:00-23:59; 15 paired eps/cell)

Two checkpoints, identical except `--crop 76`: `20260712-180128_fold_nocrop`,
`20260712-224646_fold_crop76` (both 100k steps).

| exec, Euler N | nocrop | crop76 |
|---|---|---|
| 16, 30 | 2/15 (13%) | **12/15 (80%)** |
| 8, 30  | 3/15 | 9/15 |
| 4, 30  | 5/15 | 8/15 |
| 2, 30  | 2/15 | 10/15 |
| 4, 50  | 5/15 | 4/15 |

Findings: (1) crop is decisive on fine-manipulation — pooled 23% → 57%, best cell
13% → 80%. On water_plant crop was neutral — augmentation pays in proportion to
how binding the precision constraint is. **Cross-repo comparison caveat
(2026-07-14): the reference repo caps episodes at 500 steps (single-arm; 900
dual); our evals run to the env's native limit (fold: 1200). 20 of our 39
confirmed successes finish after step 500 — under a matched 500-step protocol our
78% is 38%, i.e. PARITY with their 43%, not an improvement. Always match episode
caps before comparing SR across codebases.** (2) With good features the
exec ordering FLIPS: nocrop peaked at exec 4 (reactivity compensating for weak
localization), crop peaks at exec 16 (commitment). Knob verdicts are
regime-conditional. (3) Middle crop cells and the N30-vs-N50 gap are within n=15
noise. Headline cell CONFIRMED at 50 episodes (2026-07-13): **39/50 = 78%**
(crop76, exec 16, Euler 30).

---

## 3. Evaluation protocol (applies to every number above)

`src/fmpolicy/eval_sim.py`, run in the `dexjoco` conda env:

- **Paired seeds**: episode i uses seed `base_seed*10000 + i`; the seed pins env
  randomization (global `np.random`), python `random`, and policy noise (jax key).
  Any two evals with the same base seed face identical episode layouts. GPU
  kernels and simulator numerics are not guaranteed bit-exact across processes,
  so borderline outcomes can still flip; use larger samples or repeats for close
  comparisons.
- Every run writes a self-describing JSON (`eval_<env>_n<N>_exec<K>_seed<S>_<succ>of<n>.json`)
  with per-episode seed/success/steps + the params snapshot filename.
- **Replay**: `--replay-seed <s>` reruns one episode exactly; `--gui` watches it
  at realtime 30Hz. `--params` grades a specific training snapshot.
- Episode termination (water_plant): success = spray-can ref point inside r=0.2m
  cylinder around plant while trigger pulled for 30 consecutive steps; instant fail
  on trigger-pull outside the zone; timeout at 1000 env steps. `steps` field in the
  JSON classifies failures (1000 = timeout, <1000 = premature trigger).
- Headless speed: camera rendering disabled unless needed (`render_mode="none"`),
  realtime sleep throttle disabled (`env.unwrapped.hz = 10**9`) → ~4s/episode.

### v2 bimanual family (assembly + hanoi) — floor diagnosed (2026-07-14..17)

Both bimanual tasks sit at a ~5-10% floor under the recipe that gets 78-100%
single-arm. Exhaustive knob campaign (capacity/H/steps/K/raw-EMA/snapshots/
crop/rich-aug/n_obs/resolution/2x-demos): only capacity moved anything (0 →
floor); 2x demos HALVED val loss with zero closed-loop change. Counterfactual
probes (demo-prefix handover with zero-action controls; own-prefix lock-in
re-rolls) localize the failure to OPENING-PHASE compounding drift on both
tasks. One local optimum found: hanoi exec-K=16 → 17/50 (34%, ~3x default).
Full trail: docs/experiments/2026-07-17-overnight-bimanual.md; distilled
takeaways: docs/LESSONS.md.

## 3.5 Sim setup (dexjoco is NOT in this repo)

The DexJoCo simulator is consumed as an external clone (gitignored; 307MB), pinned
by recipe rather than submodule:

```bash
git clone https://github.com/brave-eai/dexjoco.git
git -C dexjoco checkout 8d23b0fab23b17a58c4b55f3942e17013aaf8267   # commit used throughout this project
git -C dexjoco apply ../patches/dexjoco-numpy2-compat.patch        # numpy-2 compat (28 int()/.item() sites, 11 env files)
conda env create -f dexjoco/environment-dexjoco.yaml
conda run -n dexjoco pip install "numpy>=2" "jax[cuda12]" flax av scipy  # runtime deps; see landmines below
conda run -n dexjoco pip install -e <this repo> --no-deps
```

Only needed for sim evaluation; training and real-robot deployment do not import it.

## 4. Environment / install landmines (cost us real time)

- `dexjoco` conda env was patched to **numpy 2 + CUDA jax**: 28 call sites in the
  dexjoco clone changed `int(model.joint(n).qposadr)`-style calls to `.item()`
  form (numpy 2 forbids int() on 1-elem arrays). See `git diff` inside the clone.
- The repo root contains the `dexjoco/` clone, which **shadows** the installed
  package if cwd is on sys.path — eval_sim strips cwd before importing.
- `conda run -n dexjoco python` resolves to an active venv's python if one is
  stacked; use the absolute env python (`~/anaconda3/envs/dexjoco/bin/python`).
- LeRobot v3 ≠ v2 layouts; this repo hand-parses v3 (no lerobot dependency).
- `XLA_PYTHON_CLIENT_PREALLOCATE=false` is set in train/eval entrypoints so
  multiple jobs share the GPU.

## 5. Repo map

```
src/fmpolicy/
├── policy.py        # FM math (sample_xt / fm_loss / euler_sample) + v1 nets. Selftest: python -m fmpolicy.policy
├── vision.py        # v2: ResNet18 encoder, FiLMResBlock1D, ConditionalUNet1D, VisionVelocityNet. Shape test: python -m fmpolicy.vision
├── data.py          # raw-zarr loading, normalization (stats.json owner), chunk windowing. Selftest: python -m fmpolicy.data <root>
├── cache_vision.py  # LeRobot v3 -> 96px uint8 zarr cache (one-time per task)
├── train.py         # v1 training loop (instrumented: grad norm, loss@t, sampler MSE)
├── train_vision.py  # v2 training loop (+ wandb, val_loss, crop aug, timestamped run dirs, N spaced snapshots)
└── eval_sim.py      # sim rollouts: state + vision policies, seeds/replay/GUI/snapshot grading
docs/
├── OVERVIEW.md              # this file
├── FM_POLICY.md             # algorithm + architecture + deployment contract
├── jax_numpy_cheatsheet.md  # idioms used throughout
└── superpowers/specs/       # original v1 design spec
```

## 6. Toward the real robot

The deployment-facing contract (what any runtime — including a non-DexJoCo real
robot stack — must reproduce to run these checkpoints) is specified in
`docs/FM_POLICY.md §5`. Short version: reproduce the obs assembly (2×96px uint8
frames + normalized proprio window), pair the checkpoint with its own
`stats.json`, execute K-of-H chunks with the same K used at validation, and keep
every convention (t-direction, /255-in-model, [-1,1] action space) identical
between training and inference.
