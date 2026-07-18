# Results Ledger — all training & evaluation outcomes

**Compiled 2026-07-18** from eval JSONs in `checkpoints/*/` and the experiment
journals. Reference document: numbers, the hyperparameters that produced them,
and the tuning journey per task. Protocol unless noted: rand_obj regime, paired
episode seeds (base 0), Euler N=30, final EMA weights, env-native episode caps
(water 1000 / fold 1200 / assembly & hanoi 1500 steps).

## Shared recipes

| name | net | params | batch | lr | steps | EMA | notes |
|---|---|---|---|---|---|---|---|
| v1-state | MLP 512×3 → 1024×4 | 1.8M → 7M | 256 | 1e-4 | 20-60k | 0.999 | 38-d privileged state |
| v2-small | ResNet18 + FiLM-UNet 256/512/1024 | 57-65M | 64 | 1e-4 | 100k | 0.9999 | 96px, n_obs 2, H16 |
| v2-big | same, UNet 384/768/1536 | 115M | 64 | 1e-4 | 100k | 0.9999 | the bimanual workhorse |

All: warmup-cosine schedule to zero over the stated steps; images 96px uint8,
/255 in-model; actions/proprio min-max normalized to [-1,1] on train-split stats.

## water_plant (single-arm) — the v1 tuning journey

| config (Δ from previous row) | eval | SR |
|---|---|---|
| L2 regression baseline (no FM) | n=50 | **0%** — multimodality is real |
| v1-state 512/3, 20k, H4, K4, N10 | n=50 | 10% |
| + obs-noise 0.05 | n=50 | 12% (noise alone: nothing) |
| 512/3 @ 60k (steps alone) | n=50 | 6% — overfits |
| 1024/4 @ 60k (capacity×steps) | n=50 | 40% |
| + obs-noise 0.05 | n=50 | 60% (robustness pays on strong models) |
| + H8, exec K4 | n=50 | **70% — v1 final** |
| v2-small vision, no crop, K8 N15 | n=15 | **15/15** (14/15 at K16, 9/15 at K2) |

Journey lesson: capacity×steps is a joint lever; robustness knobs pay only
after it; vision (live object feedback) removed v1's information ceiling.

## fold_glasses (single-arm, fine-manip) — the crop journey

| config | eval | SR |
|---|---|---|
| v2-small, no crop, best cell (K4 N30) | n=15 | 33% (K16: 13%) |
| v2-small, **crop76**, K16 N30 | n=15 → n=50 | 80% → **39/50 = 78%** |
| crop76 other K (8/4/2, N30) | n=15 | 60 / 53 / 67% |

Crop flipped the exec-K ordering (no-crop peaked K4, crop peaks K16).
Protocol caveat: under the reference repo's 500-step cap our 78% re-scores to
~38% ≈ their 43% (20/39 successes finish past step 500). Match caps before
cross-repo claims.

## bimanual_assembly — the null campaign + diagnosis

Training variants (all crop76 unless noted, all evaluated K∈{2..16} ranges, n=15-30/cell):

| run | Δ | val-loss min → final | best sim cell |
|---|---|---|---|
| v2-small 100k | baseline | 0.109@30k → 0.29 | 0/60 across all K |
| v2-small 40k | short schedule | 0.14 (end) | K4 2/15 → 0/45 on re-eval |
| v2-small H32 40k | horizon | 0.17 | 2/15-class noise |
| **v2-big 100k** | capacity | 0.105@28k → 0.29 | ~5-10% floor (only real lever: 0 → floor) |
| v2-big H32 100k / 200k | horizon, steps | same shape / 0.44 final | floor |
| v2-big 128px (crop101) | resolution | identical curve | K8 4/30, K4 2/30 — null |
| v2-big rich-aug (no crop) | aug suite | 0.124@26k → 0.34 | 1/30, 1/30 — null |
| v2-big n_obs=3 | history | identical curve | 3/30, 3/30 — null |
| v2-big 200 demos (rand_full merge) | 2× data | **0.047@42k → 0.106** | 3/30, 2/30 — **offline halved, closed-loop null** |

Raw-vs-EMA grading: no difference. Checkpoint selection (val-min snapshots):
never better, often worse than final.

Diagnosis (handover probe, zero-action-controlled, n=12/cell): policy given the
first 0 / 25 / 50 / 75% of a demo trajectory succeeds 0 / 33 / 33 / **75%**;
zero-action controls 0 everywhere. → failure = opening-phase compounding drift
(approach + dual grasp setup); late-phase competence exists.

## bimanual_hanoi — the K16 discovery

| config | eval | SR |
|---|---|---|
| v2-big 100k, K2 / K4 / K8 (N30) | n=30 | 3 / 7 / 7% |
| same checkpoint, **K16** (= execute full chunk) | n=30 → n=50 | 17% → **17/50 = 34%** |
| val-min snapshot @30k, K8 | n=30 | 0% |

No retraining involved — the 34% was latent in the first (and only) hanoi
checkpoint; the original battery had only swept K4/K8 on assembly-derived
priors. Lock-in probe (re-roll own failed trajectories with fresh noise from
25/50/75%): 18 / 9 / 9% ≈ floor → same opening-phase lock-in as assembly, but
here long commitment (fewer replans = less opening churn) mitigates it.

## Cross-cutting facts

- Euler steps N: inert 10→50 on every task tested (near-straight rectified paths).
- Best exec-K by task: water 8 · fold(crop) 16 · assembly none · hanoi 16 —
  regime-conditional, never transferable.
- 2× demos (assembly): val loss 0.105 → 0.047 with zero closed-loop change —
  the offline/closed-loop dissociation; off-policy data cannot cover the
  policy's own drifted states.
- Vision rollouts are non-replayable on GPU (±1 LSB render noise + contact
  chaos); per-seed success is a probability. All stochastic-looking
  discrepancies in this ledger trace to that + small-n sampling.
- Full journals: docs/experiments/ · distilled lessons: docs/LESSONS.md.
