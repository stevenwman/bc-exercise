# Study Guide — owning this codebase

**Goal (your definition, adopted):** you understand a file when you could debug
it — locate a misbehavior, form a hypothesis, and fix it without help. Each
section below ends with a *debug benchmark*: a described fault; you should be
able to say where you'd look and why. Line links are approximate anchors
(code drifts); trust function names over numbers.

**Order matters.** Start with contracts and pure indexing, then follow one batch
through the algorithm, model, training loop, and shared runtime:

```
contracts.py → policy.py → windowing.py/data.py → vision.py → train_vision.py
 (invariants)    (math)       (arrays)       (network)      (loop)
                                                               ↓
                   probes/ ← runtime/ ← eval_sim.py ← checkpoint bundle
                (instruments)  (shared)    (adapter)
```

Per file: read → answer the Feynman questions OUT LOUD or in notes (if you
can't, that's the gap — go back) → do the trace → attempt the debug benchmark.
Verify commands at the end of each section let you check yourself empirically.

Before section 1, read `contracts.py` and `windowing.py`, then run:

```bash
JAX_PLATFORMS=cpu uv run pytest -q tests/test_contracts.py tests/test_windowing.py
```

The important structural rule is that evaluation and probes now share
checkpoint reconstruction, preprocessing, action conversion, and chunk
execution through `runtime/`. A probe should change the experiment, not silently
fork the deployment contract.

---

## 1. `policy.py` — the algorithm (~1 hr)

[src/fmpolicy/policy.py](../src/fmpolicy/policy.py)

Read in order: module docstring (conventions) → [sample_xt](../src/fmpolicy/policy.py#L30) →
[fm_loss](../src/fmpolicy/policy.py#L47) → [euler_sample](../src/fmpolicy/policy.py#L74) →
[timestep_embedding](../src/fmpolicy/policy.py#L100) → [VelocityMLP](../src/fmpolicy/policy.py#L117) →
selftest at the bottom (read it as a spec: every assert is a claim about the math).

Feynman questions:
- Why is the velocity target `x1 - x0` constant along the path, and what
  property of the sampler does that buy?
- `t.reshape(t.shape[0], *([1] * (x1.ndim - 1)))` — what shapes does this
  handle that `t[:, None]` wouldn't?
- Why does training loss NEVER reach 0 even for a perfect model?
- In `euler_sample`, the model is never queried at exactly t=1. Why is that
  fine?
- Why is the output head zero-initialized?

Trace: one `fm_loss` call with B=2, H=16, A=44 — write every intermediate
shape by hand, then check against the selftest's probe_fn assertions.

**Debug benchmark:** "Training loss decreases normally, but sampled actions
are garbage — huge values, clamp rate 90%." List the three places in this file
a sign/direction error could produce exactly that, and what one-line test
distinguishes them. (Hint: the selftest already contains the relevant checks —
which asserts would fail for each candidate bug?)

Verify: `uv run python -m fmpolicy.policy`

## 2. `data.py` — arrays and normalization (~45 min)

[src/fmpolicy/data.py](../src/fmpolicy/data.py)

Read: [load_episodes](../src/fmpolicy/data.py#L14) → [split_episodes](../src/fmpolicy/data.py#L27) →
[compute_stats](../src/fmpolicy/data.py#L37) → [normalize/unnormalize](../src/fmpolicy/data.py#L61) →
[build_arrays](../src/fmpolicy/data.py#L86) (the index-matrix clamp trick — re-derive it) →
[_selftest](../src/fmpolicy/data.py#L104).

Feynman:
- Why stats from the train split only? What silently breaks if val leaks in?
- The clamp `np.minimum(idx, T-1)` implements which padding policy, and why is
  that the right one for action chunks (think: what does the policy see at
  episode end during eval)?
- Why does `normalize` need the zero-range guard? Which real dims trigger it?

Trace: for an episode of length T=6, H=4, write the full index matrix before
and after clamping, then the resulting chunk for t=4.

**Debug benchmark:** "Policy trains fine but at eval the robot twitches
violently in the first second of every episode." One candidate cause lives in
this file's windowing logic (obs side); one lives in eval's buffer seeding.
Name both and how you'd distinguish them from a single recorded rollout.

Verify: `uv run python -m fmpolicy.data datasets/raw/dexjoco_raw_datasets/water_plant`

## 3. `vision.py` — the network (~1.5 hr, the densest file)

[src/fmpolicy/vision.py](../src/fmpolicy/vision.py)

Read: module docstring (the ASCII dataflow + tier-1 facts) →
[BasicBlock/ResNet18](../src/fmpolicy/vision.py#L38) (skim — commodity) →
[FiLMResBlock1D](../src/fmpolicy/vision.py#L89) (READ HARD — this is the
conditioning mechanism and your v3 bridge) →
[ConditionalUNet1D](../src/fmpolicy/vision.py#L129) (follow the shape ladder
comments) → [VisionVelocityNet](../src/fmpolicy/vision.py#L170).

Feynman:
- FiLM: why `h * (1 + scale) + shift` instead of `h * scale + shift`? Connect
  to the zero-init Dense that produces them.
- Why is conditioning injected at EVERY resblock rather than concatenated once
  at the input (what could a concat-once model not express as easily)?
- The UNet convolves over WHICH axis? What is "local" for a kernel of width 5
  at length 16, and why did this head make no sense at H=4?
- In `VisionVelocityNet`, cameras are folded into the batch for one shared
  ResNet — where does camera identity survive?
- Where exactly does /255 happen, and what goes wrong if the loader also does it?

Trace: `imgs [2, 2, 3, 76, 76, 3]` uint8 → cond vector, every reshape and
concat with shapes, matching the docstring diagram.

**Debug benchmark:** "After a refactor, the policy behaves as if it's blind —
SR drops to state-policy levels, but no errors, loss looks normal." Give three
distinct fault classes in this file that produce silent blindness, and the
cheapest probe for each (one is the double-normalization gotcha; one involves
the FiLM zero-init; one involves the camera fold order).

Verify: `uv run python -m fmpolicy.vision`

## 4. `train_vision.py` — the loop (~1 hr)

[src/fmpolicy/train_vision.py](../src/fmpolicy/train_vision.py)

Read: [Config](../src/fmpolicy/train_vision.py#L35) (every comment is a
mechanism claim — test each against what you remember of the sweeps) →
[WindowDataset](../src/fmpolicy/train_vision.py#L73) (windowing + crop aug +
the shared-array constructor) → [make_datasets](../src/fmpolicy/train_vision.py#L132) →
main: order of operations (dims inferred → run_cfg built → why that order
matters — see the incident it caused) → [train_step](../src/fmpolicy/train_vision.py#L210)
(EMA update, grad norm) → eval/logging block → checkpoint saves (EMA vs raw).

Feynman:
- Why does the fixed val batch use a FIXED rng key across evals?
- EMA: write the update; what's the effective averaging window at decay
  0.9999, and why does that matter for grading a 40k run?
- Random crop is drawn per-sample but shared across n_obs frames and cameras —
  why shared across frames (what signal would per-frame crops corrupt)?
- config.json is written at run START — what workflow breaks if it's written
  at the end? (This was a real incident.)

**Debug benchmark:** "A run's sampler-MSE curve is flat at ~2.0 from step 0
and never moves, while training loss decreases." Two hypotheses minimum, one
in this file (eval batch construction), one in policy.py (what does MSE≈2 mean
for normalized data?). Order them by prior and give the discriminating check.

## 5. `eval_sim.py` — the rollout (~1 hr)

[src/fmpolicy/eval_sim.py](../src/fmpolicy/eval_sim.py)

Read: [rotvec_to_env_action / _dual](../src/fmpolicy/eval_sim.py#L35) (layout
change: hands move to the END in dual — verify against the docstring) → model
reconstruction from config.json (why every architecture knob must round-trip
through config) → env creation block (render modes, the hz override, the
sys.path shadowing fix) → [make_frame/plan](../src/fmpolicy/eval_sim.py#L155) →
the episode loop (seed discipline, buffer update INSIDE the exec loop) →
report writing.

Feynman:
- Trace one action: sampler output row → what transforms before `env.step`?
  (clip → unnormalize → rotvec→quat → layout reorder)
- Why does the obs buffer append EVERY env step rather than once per replan?
- What exactly does the per-episode seed pin, and what does it NOT pin (the
  render lesson)?
- Why `hz = 10**9`, and when must you NOT do it?

**Debug benchmark:** the real one you lived: "checkpoint evals fine on its own
task, 0% when pointed at another task." Reconstruct the two distinct causes we
actually hit (env routing default; camera key/order assumptions) and where
each is now guarded.

## 6. `cache_vision.py` + probes (~45 min, skimmable)

[src/fmpolicy/cache_vision.py](../src/fmpolicy/cache_vision.py): read
`detect_cameras` + the window/timestamp decode loop asserts — the pattern to
absorb is *decode-with-verification* (every episode's frame count checked
against metadata).

[src/fmpolicy/probes/spread_probe.py](../src/fmpolicy/probes/spread_probe.py) /
[replay.py](../src/fmpolicy/probes/replay.py) /
[handover_probe.py](../src/fmpolicy/probes/handover_probe.py): read AFTER
eval_sim — they're recombinations of its pieces. Feynman: why is executing
`chunks[0]` of a 16-sample batch statistically identical to normal eval? Why
does state-mode replay need no fidelity check while action-mode does?

**Debug benchmark:** the one that got me — "handover probe reports 9/10
success from 90%." You now know the three attack angles (do-nothing baseline,
what-the-prefix-already-solved, metric-watches-wrong-state). Internalize them
as a checklist for ANY counterfactual experiment.

## 7. Capstone (the real test)

1. **Blind rebuild**: no repo access — rewrite `sample_xt`, `fm_loss`,
   `euler_sample`, `FiLMResBlock1D` from memory (~60 lines). Diff. Anything
   you got wrong is precisely the part you didn't own yet.
2. **Break-and-fix**: ask Claude to secretly introduce 3 realistic bugs into a
   branch (one math, one shapes/data, one train/eval mismatch) with only the
   symptom described — you localize and fix each, using the selftests and
   probes. This IS the debugging benchmark; passing it = goal met.
3. **Explain LESSONS.md #5 and #7 to someone else** using only results you can
   cite from OVERVIEW.md. If the explanation holds together, the intuition is
   real.

Suggested pacing: one numbered section per sitting. Sections 1-3 are the
FM/BC core; 4-6 are systems; the capstone is the certificate.
