# FM Policy — Algorithm, Architecture, Deployment Contract

**Written:** 2026-07-12 ~17:50. Companion to `docs/OVERVIEW.md`. Audience: an agent
or engineer porting this policy to new data or to a real robot. File references are
to this repo at time of writing.

---

## 1. Flow-matching core (`src/fmpolicy/policy.py`)

One convention, used everywhere — **do not mix with papers that print the reverse**
(π0 does):

- `t = 0` → pure noise `x0 ~ N(0, I)`;  `t = 1` → data `x1`
- Path: `x_t = t·x1 + (1−t)·x0` (linear / rectified)
- Velocity target: `v* = x1 − x0` (constant along the path)
- Loss: `E_{t~U(0,1), x0} ‖v_θ(x_t, t, cond) − v*‖²` — per-sample t of shape [B]
  (a scalar-per-batch t is a classic bug: huge gradient variance)
- Sampler: forward Euler, left-endpoint grid `t_i = i/N`:
  `x ← x + (1/N)·v_θ(x, t_i, cond)` from noise to data

Functions: `sample_xt`, `fm_loss`, `euler_sample` — pure, network-agnostic; the
network is just `apply_fn(params, x_t, t, cond)` and `cond` passes through opaquely
(v1 passes a flat vector, v2 passes a dict — fm code is identical).
`python -m fmpolicy.policy` runs the selftest (endpoint/midpoint identities,
zero-model loss ≈ 2, key determinism, Euler exactness on constant fields).

**x1 is always the NORMALIZED action chunk** `[B, H, 22]`, values in [-1,1].
The sampler output is clipped to [-1,1] then unnormalized before hitting any robot.

Empirical properties established here:
- Euler N is inert above ~10-15 (near-straight learned paths); N=50 costs little.
- Training loss plateaus at the irreducible pairing variance — model quality is
  measured by SAMPLING (val sampler-MSE), never by the FM loss value.
- FM-loss-at-fixed-t diagnostic: high loss at t→1 is irreducible noise-recovery
  (velocity parametrization), NOT a defect; compare across checkpoints at fixed t.

## 2. Networks

### v1 state-only (`policy.py :: VelocityMLP`)
`[flatten(x_t), cond(38), t_emb(128)] → Dense(512..1024) → 3-4 pre-norm residual
blocks → zero-init head → [H, 22]`. Conditioning = concat-once. `RegressionMLP` =
same trunk minus time, L2 objective — the deterministic baseline (scored 0%:
conditional-mean actions blend demo modes into invalid trajectories).

### v2 vision (`src/fmpolicy/vision.py`)

```
imgs [B, n_obs=2, n_cams=2, 96, 96, 3] uint8 ── /255 ── fold to [B*4,96,96,3]
  ── shared ResNet18 (GroupNorm, GAP) ── [B, 4·512]  ┐
proprio [B, 2, 23] (normalized) ── flatten ─────────── ├─ g
t ── sinusoidal(128) ── Dense+SiLU ── temb ──────────┤
                                        cond = [temb, g]   [B, 2222]
x_t [B, 16, 22] ── ConditionalUNet1D ── velocity [B, 16, 22]
```

- **ResNet18**: scratch-init, GroupNorm instead of BatchNorm (batch-size-independent,
  no train/eval mode split — matters for batch-1 robot inference). ONE encoder
  shared across all (frame, camera) slots via batch folding; slot identity is
  positional in `g`.
- **ConditionalUNet1D**: 1-D convs along the CHUNK TIME axis (16 → 8 → 4 → 8 → 16;
  channels 256/512/1024; skip concats). Lineage: image-diffusion UNet → Diffuser →
  Diffusion Policy. Inductive bias = temporal smoothness of actions — right for
  pose-target action spaces, wrong for high-frequency ones (velocity commands);
  DP paper's own caveat.
- **FiLM conditioning** (`FiLMResBlock1D`): cond → zero-init Dense → per-channel
  (scale, shift); `h·(1+scale)+shift` between the two convs of every resblock.
  Conditioning is re-injected at every block and scale (vs concat-once in v1).
  adaLN-Zero (planned DiT head) = FiLM + pre-LayerNorm + gated residual.
- Zero-init output head: velocity starts exactly 0 → first gradients informative.
- 57.7M params total (11.2M ResNet + 46.5M UNet).

## 3. Training recipes (`train.py` v1, `train_vision.py` v2)

Shared skeleton: AdamW + warmup-cosine, jitted step, **EMA params for all
evaluation and checkpointing** (v1 decay 0.999, v2 0.9999), fixed eval batch,
`train_log.csv` in every run dir, run dirs timestamped, `--n-ckpts` evenly-spaced
persistent snapshots + rolling latest.

v2 specifics: batch 64, lr 1e-4, 100k steps ≈ 250 epochs on water (extend on
val-loss/eval-MSE evidence, not vibes); `--crop 76` = random-crop 96→76 at train,
center-crop at eval (translation robustness; reference repo: decisive on
fine-manip, neutral on water); optional obs-noise (v1 flag) adds gaussian to the
NORMALIZED proprio during training only.

Offline metric panel (all logged; none individually sufficient):
- `val_loss` — FM loss on a fixed val batch with FIXED rng key (comparable
  across evals); train/val gap = overfit signal
- `sampler_mse` — full Euler sample vs ground-truth chunk, unnormalized;
  end-to-end pipeline health
- `sampled_std` vs data std + `clamp>1 %` — distribution health (collapse /
  divergence detectors)
- (v1 extra) conditioning-response curve: corr/slope of predicted action vs
  object position across episodes, per timestep, model vs DATA — localizes
  weak conditioning to a trajectory phase. Worth porting to v2 if SR stalls.

Hard-won attribution lessons (v1 factorial, 50-ep paired evals): capacity×steps
is a JOINT lever (either alone failed); robustness knobs (noise, aug) only pay
once the model is otherwise strong; hyperparameter verdicts do NOT transfer
across model-quality regimes (H=8 lost at 10% SR, won at 60%); offline metrics
bound what you can see — closed-loop SR is the only truth.

## 4. Inference (`eval_sim.py`, and the pattern for any runtime)

Receding horizon: sample chunk of H=16 → execute first K actions → replan.
Water sweep says K=8 optimal, K≤4 degrades (no inter-chunk blending is
implemented; frequent replans = more sampler-noise discontinuities). Euler N=15-50
all equivalent. Policy latency is negligible vs 30Hz control (~ms on GPU, tens of
ms CPU): this stack is control-rate-bound, not inference-bound.

## 5. Deployment contract — what a real-robot runtime must reproduce

To run a v2 checkpoint outside DexJoCo, reproduce EXACTLY:

1. **Checkpoint bundle**: `params.msgpack` (flax serialized, EMA weights) +
   `stats.json` + `config.json` travel together. `stats.json` is
   checkpoint-specific — never mix with another run's.
2. **Obs assembly per control step**:
   - 2 cameras (order: front/base, wrist), RGB, resized to 96×96 **bilinear**,
     kept uint8. If trained with crop C: center-crop 96→C at inference.
   - rolling window of the last n_obs=2 frames (seed the buffer by repeating
     the first frame at episode start);
   - proprio 23-d (tcp xyz + tcp quat(4, scalar-first) + 16 hand joints),
     normalized with `stats.json["state"]` min/max → [-1,1], same 2-frame window.
3. **Action decoding**: model output [16, 22] in [-1,1] → clip to [-1,1] →
   unnormalize with `stats.json["action"]` → each row is
   `[xyz(3), rotvec(3), hand(16)]`. DexJoCo converts rotvec→quat(scalar-first)
   before env.step (`eval_sim.py :: rotvec_to_env_action`, mirrors the upstream
   OpenPI wrapper) — a real robot converts to ITS pose format at the same
   boundary. Execute K actions at control rate, replan.
4. **Sampling**: fresh PRNG per replan, Euler N≈15-50, t grid `i/N` — must match
   the training-time t convention (t=0 noise). Any t-scaling applied at training
   (ours: ×1000 inside `timestep_embedding`) is inside the model — do not add
   another.
5. **Rates**: this stack was trained on 30Hz demos with H=16/K=8 (≈0.53s
   predicted / 0.27s executed). A robot at a different control rate changes the
   real-time meaning of H and K — retrain or re-derive, don't assume.
6. **Determinism note**: given (params, stats, obs stream, PRNG seed) the policy
   is deterministic; log the seed per episode for replayable failures — the
   eval_sim seed convention (`base*10000 + episode`) is worth copying.

Data packaging for NEW (real-robot) demonstrations, to reuse `train_vision.py`
unchanged: write the cache format directly —
`imgs [N, n_cams, 96, 96, 3] uint8, state [N, P] f32, action [N, A] f32,
episode_ends [E] int64` in a zarr group (`cache_vision.py` output spec). Any
upstream storage (rosbags, mp4s, hdf5) is fine as long as the converter lands on
this + frames are time-aligned with actions at the control rate. Set
`Config.proprio_dim/action_dim` accordingly; everything downstream adapts.

## 6. Known gaps / next steps

- fold_glasses (fine-manip): cache built, crop ablation queued — the task where
  augmentation should finally bind. Reference points: 13 (no crop) vs 43 (crop).
- No inter-chunk blending at eval (reference client blends overlap windows) —
  candidate fix if small-K jitter ever matters.
- No resume-from-checkpoint in training (deliberate simplicity; snapshots exist).
- v3: DiT head (chunk timesteps as tokens, adaLN-Zero from [temb, g]) — swaps
  `ConditionalUNet1D` only; fm.py and the deployment contract are unchanged.
