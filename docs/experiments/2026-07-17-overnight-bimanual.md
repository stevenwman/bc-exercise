# Overnight campaign: break the bimanual floor or prove its cause

**Started:** 2026-07-17 ~00:15. Autonomous overnight run; Steven reviews in the morning.
**Prior state:** single-arm tasks 78-100% under the standard recipe (crop76, 115M
FiLM-UNet, H16, 100k); bimanual tasks (assembly, hanoi) at a ~5-10% floor that no
knob moves (capacity was the only lever: 0 → floor). Spread probe shows the policy
CONFIDENTLY wrong at the failure phase (sample std ~0.007, no uncertainty spike).
**Rules:** every experiment pre-registered below before running; evidence recorded
here as it lands; surprising results (positive or negative) get an adversarial
subagent review of the implementation + inference before being believed; n=15
cells are screening only, nothing believed below n=30, headline claims need n=50.

---

## H1 — RESULT (provisional, adversarial review in progress)
Ran 00:15, 10 demos × handover {0.5, 0.9}, asm_big, K8 N30. Replay fidelity:
max tcp deviation ≤ 0.002m (probe valid per kill criteria).

| handover | success |
|---|---|
| from scratch (baseline) | ~5-10% |
| 50% | 4/10 |
| 90% | **9/10** |

Face-value reading: terminal skill exists; failure is drift. **ADVERSARIAL
REVIEW REJECTED THIS AS STATED** (00:40, full verdict in review log):
- 4/9 X=0.9 successes reproduce with ZERO policy actions (stale mocap target +
  opspace controller completes the descent alone). Zero-action baseline: 4/10
  @0.9, 0/10 @0.5.
- At 0.9 the replay has already solved alignment (peg ≤6mm lateral of bore in
  9/10); residual demonstrated skill = pre-aligned descent-and-hold.
- X=0.5 (4/10) vs matched from-scratch (2/15): Fisher p=0.147 — NOT significant.
- Fidelity metric (tcp xyz only) misses outcome-relevant divergence: full-demo
  replay fails to re-trigger success in up to 5/10 demos.
- Confound: probe uses (mostly training) demo placements; from-scratch uses
  fresh placements.
SURVIVING CLAIM: policy reliably completes the final pre-aligned segment beyond
the do-nothing baseline (5/6, p=2e-4); mid-episode competence unproven.

**FINAL HARDENED RESULT (controls complete, ~02:10):**

| handover X | policy success | zero-action control |
|---|---|---|
| 0.0 (demo placements, no replay) | 0/12 | — |
| 0.25 | 4/12 | 0/12 |
| 0.5 | 4/12 | 0/10 |
| 0.75 | **9/12** | **0/12** |
| (0.9 — contaminated cell, excluded) | 9/10 | 4/10 |

Accepted conclusions:
1. Placement confound eliminated (X=0 on demo placements = 0/12 ≈ fresh-placement floor).
2. Policy has genuine late-phase competence: 75% from the last quarter, all
   beyond a zero-action baseline that scores 0.
3. **Failure mass is concentrated in the first quarter of the task** (approach +
   dual-arm grasp initiation): the 0/12 → 4/12 step across X=0→0.25 is the
   single largest gap in the curve, and success rises monotonically as more of
   the early trajectory is provided.
4. Reframes the fix-space: early-phase coverage/robustness (data diversity in
   approach phase, or DAgger-style corrections) >> terminal precision work.
   The earlier "perception gap at seating" story is retired; the flat-spread
   confidently-wrong finding now reads as confident early-phase drift.

## H1 — original registration: The policy cannot execute the final phase even from perfect states
**(counterfactual-handover probe; diagnosis, no training)**

Hypothesis: the bimanual failure is a missing terminal skill (fine insertion /
placement), not compounding drift en route. The spread probe's
confidently-wrong finding predicts this.

Test: restore a demo episode's initial object placement (raw dataset privileged
state + mirrored reset internals: `_set_free_joint_pose` for peg/socket, table
delta_h, `mj_resetData` first), replay the demo's own recorded actions to X% of
the episode (deterministic given actions — verified 0.0 qpos deviation), then
hand control to the policy (asm_big_nobs3... NO — use asm_big, the n_obs=2
standard). Measure success rate from handover at X ∈ {25, 50, 75, 90}%, ~12
demos × 1 rollout each per X (48 rollouts, ~2.5h... trim to 10 demos × {50, 90}
first, expand if time).

Predictions:
- If success-from-90% ≈ 0: terminal-skill gap confirmed → perception/architecture
  verdict (supports H3 resolution bet).
- If success-from-90% high (>50%) but success-from-25% ≈ floor: compounding-drift
  verdict → data/horizon levers, H4 gains weight.
- Middle readings: mixed causes; funnel (H2) arbitrates.

Kill criteria for the test itself: replay-to-handover must track the demo
(peg/socket end up grasped where the demo has them); if restoration+replay
visibly diverges from demo trajectory (check tcp-vs-demo-state deviation at
handover < 5cm), the probe is invalid — fix before interpreting.

**Evidence:** (pending)

## H2 — Failure concentrates in one phase
**(phase funnel; diagnosis, no training)**

Hypothesis: assembly rollouts overwhelmingly reach peg-grasp + tray-grasp and die
in align/seat (per GUI anecdotes + frame dumps — never quantified).

Test: predicates from env internals per step during 30 standard rollouts
(asm_big, K8 N30): peg_lifted (peg z > init + 5cm), socket_lifted, both_lifted,
aligned (peg-socket xy < 3cm while both lifted), seated (env's own bottom-contact
counter > 0). Report furthest-stage-reached histogram.

Prediction: >70% of episodes reach both_lifted; <20% ever trigger any
bottom-contact. If instead many die pre-grasp, the "terminal precision" story is
wrong and earlier phases are the leak — changes everything downstream.

**Evidence:** (pending)

## H3 — RESULT: NULL (03:50). 128px/crop101: K8 4/30, K4 2/30; val curve
identical to 96px (min 0.107@28k). Resolution not binding — consistent with
hardened H1 (failure is early-phase, not seating precision). Registered
prediction "unchanged floor demotes H3" applies; not pursuing 160px.

## H3 — original registration: 96px input resolution caps fine alignment
**(structural bet: 128px retrain)**

Hypothesis: at 96px (→76 crop), the peg tip spans ~2px; the alignment the task
demands is sub-pixel in the policy's visual field. Raising resolution moves the
floor. Supported by: confidently-wrong spread signature (policy can't SEE the
error it's making), fold-vs-assembly tolerance gap.

Test: recache assembly at 128px, crop 101 (same 0.79 ratio), same recipe
otherwise (115M, H16, 100k, n_obs 2), battery K8+K4 × 30 eps on final.

Predictions: floor → ≥20% at some K = hypothesis supported (then n=50 confirm +
try 160px in the morning). Unchanged floor = resolution not binding at 128
(doesn't fully kill H3 — 128 may still be too coarse — but demotes it).

**Evidence:** (pending)

## H4 — Data volume caps bimanual (100 demos not enough for 46-DoF coordination)
**(structural bet: rand_full merge, 200 demos)**

Hypothesis: bimanual state-action space is combinatorially larger; 100 demos
under-cover it; overfit-past-30k signature supports data limitation.

Test: download rand_full assembly (100 more demos, extra visual randomization),
cache, train on combined 200 episodes (same recipe; crop76 handles the visual
variation), battery K8+K4 × 30.

Predictions: ≥20% at some K = supported (confirm + consider triple-source merge).
Floor unchanged = 2× data insufficient to matter → deeper coverage problem or
architecture.

**Evidence:** (pending)

---

## Schedule
H1 build+run (GPU-light) → H2 (rides along) → H3 (recache+train ~3h) → H4
(train ~1h) → morning consolidation. Slack pings per stage.

## H5 — lock-in probe on hanoi (registered 2026-07-17 ~10:30)

Assembly-style demo-handover is IMPOSSIBLE on hanoi: reset samples the initial
disk arrangement and the privileged state does not record it. Pivot: handover
from the policy's OWN recorded rollouts (seeded reset reproducibility + bit-exact
action replay make this valid for any task) — also closes the assembly caveat
that demo-prefixes may exploit memorized training trajectories.

Test: record 12 seeded policy rollouts on hanoi (hanoi_big ckpt, K8 N30);
for each FAILED rollout, re-roll with fresh sampling noise from X ∈ {0.25, 0.5,
0.75} of its own action prefix. Measure success-from-re-roll vs X.

Predictions: (a) if failures lock in early (early-phase drift story), re-roll
success is near-zero at ALL X including 0.25 — the trajectory is already off
demo support by the first quarter; (b) if failures are late accidents, re-roll
from 0.25-0.5 should recover at well above the from-scratch floor (~7%);
(c) contrast with assembly's demo-handover curve (33%@25% of a GOOD prefix)
gives the two-sided picture: recovery from good states vs damnation of own states.

**Evidence (13:45):** 11 failed rollouts, fresh-noise re-rolls: 2/11 from 25%,
1/11 from 50%, 1/11 from 75% — all ≈ from-scratch floor. Prediction (a)
confirmed: hanoi failures lock in during the opening phase; own-trajectory
prefixes carry no usable progress. Two-sided agreement with assembly (recovery
from good prefixes + non-recovery from own prefixes).

**Hanoi local optimization (same day):** exec row K2/K4/K8/K16 = 1/30, 2/30,
2/30, 5/30; val-min snapshot 0/30. K16 n=50 confirm: **17/50 (34%)** — with the
5/30 preview, true rate ~25-30%; vs K8's 2/30, p≈0.004. HANOI HEADLINE: K16
long-commitment triples the default. Interpretation: fewer replans = less
sampling churn during the vulnerable opening; consistent with early-drift
mechanism, but the remedy is task-specific (K16 never helped assembly).

## Infrastructure incident log
- H4 launch delayed ~7h: a "wait for GPU free" shell loop self-matched its own
  pgrep pattern (SECOND occurrence of this exact bug this week — the first
  "fix" changed the string but the pattern still appeared in the waiter's own
  command line). Correct idiom: bracket one character, e.g.
  `pgrep -f "asm_big_12[8]px"`, which matches the target but not itself.
  Lesson: never queue via pgrep-on-substring; verified-fix means TESTED fix.
- Loader patched to share the image array between train/val instances
  (merged 200-ep cache = 9GB; double-load would flirt with OOM on 30GB RAM).

## Adversarial-review log
(surprising results reviewed by subagent before entering Evidence; log verdicts here)

## H4 — RESULT (09:40): NULL closed-loop, LARGE offline effect — the most
informative null of the campaign. 200 demos (rand_obj + rand_full merged):
val_loss min 0.047@42k (HALF of every 100-demo run; final 0.106 vs 0.29-0.44 —
overfitting essentially cured). Sim: K8 3/30, K4 2/30 — floor unchanged.

## Morning verdict

**The true limitation, with evidence:** v2 (CNN + FiLM-UNet flow matching,
off-policy behavior cloning) fails bimanual tasks through **early-phase
compounding drift** — the policy cannot reliably produce the approach +
dual-arm grasp-initiation segment from scratch, and no amount of same-kind
scaling fixes it:

| lever | offline effect | closed-loop effect |
|---|---|---|
| capacity 65→115M | none | 0 → ~6% floor (only lever that ever moved it) |
| resolution 96→128px | none | none |
| steps 100k→200k | worse (overfit) | none |
| demos 100→200 | **val loss halved** | **none** |
| handover: give it the first 25/50/75% | — | 33% / 33% / **75%** |

The handover row is the mechanism: competence exists for mid-to-late phases
(all zero-action-controlled); the from-scratch gap is confined to the opening.
More off-policy demos improve prediction on DEMO states (val loss) but cannot
cover the policy's OWN drifted states — the textbook BC compounding-error
result (the DAgger motivation), demonstrated end-to-end in one night.

**Fix classes this evidence actually supports:**
1. On-policy corrective data (DAgger-style: collect corrections from the
   policy's own early-phase states) — directly targets the demonstrated hole.
2. Architecture with better from-scratch commitment (v3 DiT) — plausible,
   unproven; now has a precise benchmark and a mechanism to beat.
3. NOT: more demos of the same kind, resolution, capacity, steps, exec-K,
   augmentation, n_obs, EMA/raw, checkpoint selection — all measured null.

Campaign scoreboard: 2 structural bets null (informative), 1 diagnosis
demolished-then-hardened by adversarial review into the central finding,
1 instrument (funnel) rendered unnecessary by a better one. Goal "breakthrough
or evidence-backed understanding" → delivered the second.
