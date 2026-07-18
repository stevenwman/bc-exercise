# Codebase review and learning-first refactor proposal

**Status:** compatibility-focused phases 0-2 are implemented on the
`codex-audit` branch; the larger package moves in phases 3-4 remain proposed.

**Implementation note (`codex-audit` branch):** phases 0-2 are represented
by regression tests, strict contracts, canonical preprocessing, versioned
checkpoint loading, shared action decoding, and a testable execute-K rollout
boundary. The remaining package moves in phases 3-4 should be evaluated after
this compatibility-focused diff is reviewed.

**Branch verification:** 31 synthetic/fake-environment tests pass on CPU;
Ruff, bytecode compilation, and `git diff --check` pass; representative legacy
state, 96px vision, and 128px dual-arm checkpoint contracts were loaded through
the shared migration/runtime path.

**Primary goal:** make the algorithm easy to trace, explain, test, and debug as
described in `STUDY_GUIDE.md`. Performance improvements are secondary unless
they remove a correctness risk or make experiments more trustworthy.

## Executive summary

The repository has a good conceptual center: the three flow-matching functions
in `policy.py` are small, readable, and reused by both policy families. The main
problem is everything around that center. Training, checkpoint reconstruction,
image preprocessing, action conversion, rollout state, and probe behavior are
spread across scripts and partly duplicated. That makes the most dangerous
errors look locally reasonable while violating a train/eval contract elsewhere.

I recommend a staged refactor, not a rewrite:

1. Add tests and fail-fast validation around current behavior.
2. Fix confirmed contract violations and unsafe defaults.
3. Extract one shared inference path used by evaluation and every probe.
4. Separate algorithm, models, data windowing, and orchestration into modules
   that match a human reading order.
5. Update the study guide so each lesson ends in an executable test or trace.

## What is already worth preserving

- `sample_xt`, `fm_loss`, and `euler_sample` form a small, network-agnostic core.
- The `t=0` noise to `t=1` data convention is documented prominently.
- Train/validation splitting is episode-based, and normalization statistics are
  derived only from training episodes.
- Image normalization has a named owner (`VisionVelocityNet`).
- Observation-history and action-horizon padding policies are explicit.
- EMA/raw checkpoint distinction and paired episode seeds are recorded.
- The probes encode useful experimental skepticism: replay fidelity,
  zero-action controls, and counterfactual handover are the right instincts.

The refactor should make those properties executable contracts rather than
rediscovering or redesigning them.

## Current end-to-end flow

```text
LeRobot files
  -> cache_vision.py
  -> zarr cache
  -> train_vision.WindowDataset
  -> normalization/window assembly/crop
  -> policy.fm_loss
  -> vision.VisionVelocityNet
  -> EMA checkpoint + config + stats
  -> eval_sim reconstructs model and observations
  -> policy.euler_sample
  -> clip -> unnormalize -> rotvec/quaternion/layout conversion
  -> execute K actions -> update observation history -> replan

Raw water_plant zarr
  -> data.py
  -> train.py
  -> policy.fm_loss + VelocityMLP
  -> checkpoint
  -> eval_sim's separate state-policy branch
```

The first path is the main source of structural risk: several probes copy the
checkpoint, preprocessing, sampler, buffer, and action-decoding portions rather
than calling the evaluation implementation.

## Confirmed defects and high-confidence risks

### P0: correctness and experiment integrity

1. **Euler-step arguments are not validated.**
   `policy.euler_sample` divides by zero for `n_steps=0`; a negative value runs
   zero loop iterations and silently returns the initial Gaussian noise. The
   evaluation and probe CLIs accept both values. This was confirmed directly.

2. **`--exec-steps 0` can make evaluation loop forever.**
   In `eval_sim.py`, `chunk[:0]` executes nothing, `steps` never increments, and
   the outer `while steps < MAX_STEPS` remains true. Negative values also have
   surprising slice semantics. Require `1 <= exec_steps <= horizon`.

3. **The vision CLI accepts horizons the UNet cannot represent.**
   The two stride-2 down/up stages require compatible temporal lengths, but
   `--horizon` accepts any integer. Initialization succeeds for 16 and 20 but
   fails at skip concatenation for 15 and 18. Validate the actual invariant
   (currently `horizon % 4 == 0`) before loading data or allocating a model.

4. **Training-cache and evaluation resize paths are not equivalent.**
   `cache_vision.py` uses PyAV/libswscale bilinear resizing; `eval_sim.resize96`
   uses Pillow bilinear resizing and says it “matches cache.” On a deterministic
   synthetic 640x640 RGB image, about 55% of output channel values differed,
   with mean absolute error about 0.70/255 and maximum error 10/255. This may or
   may not change success rate, but it is a real train/eval contract violation.
   One shared implementation must own resize semantics, followed by a golden
   parity test.

5. **Cache merging can silently corrupt camera meaning.**
   `merge_caches.py` only warns when camera names or order differ, then
   concatenates arrays positionally. A front-camera slot can therefore contain
   wrist frames in part of the training set. Equal camera sets should be
   reordered to the reference order; unequal sets should be rejected.

6. **Some probes ignore checkpoint image resolution.**
   `spread_probe.py` and `handover_probe.py` hard-code 96px preprocessing and
   dummy input size when crop is off. A checkpoint trained from the 128px cache
   is silently probed at 96px. `lockin_probe.py` already reads `cfg["res"]`,
   showing the scripts have drifted. All probes should use one runtime loader.

7. **Action layouts are selected with an unsafe fallback.**
   Evaluation and probes treat action dimension 22 as single-arm and every other
   dimension as dual-arm. Action converters also slice without checking exact
   input shape. Require an explicit action-space identifier in the checkpoint
   and validate dimensions (`22` or `44` for the current adapters).

8. **Checkpoint metadata is permissive where it should be strict.**
   Missing `model`, `env_name`, `cameras`, `res`, and architecture fields often
   fall back to defaults. This helps old checkpoints load, but a malformed new
   checkpoint can run on the wrong task or with the wrong observation contract.
   Add `schema_version`, validate required fields, and isolate legacy migrations
   in one loader. Do not scatter compatibility defaults across runtime code.

9. **Run/cache destinations can overwrite data despite comments claiming they
   cannot.**
   Vision run names use second-resolution timestamps plus `exist_ok=True`, so
   concurrent same-name launches can collide. State training uses stable default
   paths such as `checkpoints/fm_run0`. Cache builders open destinations with
   `mode="w"`. Prefer an atomic create-and-fail policy, with an explicit
   `--overwrite` flag only where replacement is intentional.

### P1: missing validation that will turn malformed data into confusing errors

- `split_episodes` and `WindowDataset` do not validate that there are at least
  two non-empty episodes or that `0 < val_frac < 1`.
- Cache loading does not centrally check that `episode_ends` is increasing,
  ends at `N`, contains no empty episodes, and matches all array lengths.
- Crop size, `n_obs`, batch size, training steps, checkpoint count, UNet ladder
  length, and GroupNorm divisibility are accepted without early validation.
- Normalization functions do not reject NaN/inf values or dimension mismatches.
- Validation/deployment observations outside the training min/max range are not
  reported. Out-of-range proprio may be legitimate, but it should be measured
  rather than silently hidden.
- Many runtime checks use `assert`, which disappears under `python -O`. User and
  data errors should raise `ValueError`/`RuntimeError` with useful context.

### P1: duplicated flow that invites future bugs

The following logic is repeated across `eval_sim.py`, `spread_probe.py`,
`lockin_probe.py`, and `handover_probe.py`:

- parse checkpoint config and stats;
- reconstruct a model template and deserialize parameters;
- derive simulator camera keys;
- resize/crop/normalize observations;
- seed and maintain the history buffer;
- sample, clip, and unnormalize a chunk;
- convert single/dual-arm action layouts;
- execute a partial chunk and update the buffer.

This duplication already caused the 96px/128px probe mismatch. Probes should
customize what is measured or where control is handed over, not reimplement the
policy runtime.

### P2: documentation and package drift

- `README.md` contains only the project title, so the study guide is not reached
  naturally from the repository entry point.
- `STUDY_GUIDE.md` is a useful conceptual ladder but is not the real dependency
  or execution map. It omits `train.py`, `gpu_aug.py`, and `merge_caches.py`, and
  gives limited help tracing a checkpoint into a rollout.
- `FM_POLICY.md` says both training stacks keep rolling/persistent snapshots,
  while `train.py` only saves at the end. Its “known gaps” section also says a
  completed crop ablation is still queued.
- The production modules contain embedded smoke tests, but there is no `tests/`
  suite or test/lint configuration. `pytest` and `ruff` are not installed in the
  current environment.
- Direct imports are missing from declared dependencies (`scipy`, Pillow, and
  pandas), while heavyweight packages such as torch and scikit-learn appear
  unused by `src/fmpolicy`. Direct dependencies should be explicit; optional
  training/cache/simulator groups would make environments easier to understand.

## Proposed learning-first structure

This is intentionally modest: enough separation to expose contracts, but not a
forest of tiny “utils” files.

```text
src/fmpolicy/
  flow.py                 # sample_xt, fm_loss, euler_sample only
  normalization.py        # Stats type, normalize, unnormalize, diagnostics
  windowing.py            # pure episode-safe obs/action index construction
  contracts.py            # typed config/checkpoint/cache validation

  models/
    state_mlp.py          # VelocityMLP and RegressionMLP
    vision_unet.py        # ResNet, FiLM block, UNet, VisionVelocityNet

  data/
    raw_state.py          # raw DexJoCo episode adapter
    vision_cache.py       # cache schema, reader, builder, merger

  training/
    common.py             # schedule, EMA, metrics, checkpoint writer
    state.py              # thin state-training orchestration
    vision.py             # thin vision-training orchestration

  runtime/
    checkpoint.py         # versioned load/reconstruct/validate
    observations.py       # resize, crop, normalize, history buffer
    actions.py            # clip/unnormalize/layout conversion
    rollout.py            # plan/execute-K/update-buffer state machine

  probes/                 # call runtime components; contain probe logic only
  cli/                    # argparse and environment wiring only

tests/
  unit/
  contracts/
  integration/
```

Important naming rule: avoid a generic `utils.py`. A reader should know which
contract a function belongs to from its module name.

## Proposed human reading order

The study guide should follow the data, not the historical order files were
written:

1. `contracts.py`: name every tensor, unit, axis, and checkpoint invariant.
2. `flow.py`: understand the algorithm with tiny analytic tests.
3. `normalization.py` and `windowing.py`: understand how demonstrations become
   normalized action chunks without crossing episode boundaries.
4. `models/state_mlp.py`: learn the simplest conditional velocity model.
5. `models/vision_unet.py`: replace only the conditioning/model mechanism.
6. `training/common.py` then one training entry point: follow one batch from
   indices to EMA checkpoint.
7. `runtime/*`: trace one observation through sampling and one action through
   the robot boundary.
8. `probes/*`: learn how experimental claims are attacked and falsified.

Each section should have four artifacts: a one-paragraph contract, a shape/unit
trace, an executable test, and a realistic fault-localization exercise.

## Test strategy: catch plausible agent-written bugs

### Layer 1: fast unit tests on every commit

- Flow endpoints, derivative direction, per-sample time shape, key determinism,
  Euler grid, constant-field integration, and invalid-step rejection.
- Normalization round-trip, degenerate dimensions, float dtype, NaN rejection,
  and out-of-range reporting.
- Observation/action window properties over many tiny synthetic episodes:
  indices never cross an episode, history repeats the first frame, and action
  padding repeats the last action.
- Exact single/dual-arm layout fixtures with recognizable sentinel values.
- Crop/resize tests, including byte-for-byte cache/runtime parity.
- Config validation across single-arm, dual-arm, crop, resolution, legacy, and
  invalid horizon/UNet combinations.

### Layer 2: contract tests across module boundaries

- Build a tiny synthetic cache, load it, split it, batch it, and verify camera
  order, shapes, dtype, ranges, and episode boundaries.
- Save a tiny checkpoint bundle, reconstruct it through the production loader,
  and compare fixed-key outputs before and after serialization.
- Run the same raw observation through training preprocessing and runtime
  preprocessing and require equal arrays.
- Run a fake environment through the rollout state machine and verify exactly K
  actions execute, history updates after every step, and termination interrupts
  a chunk immediately.
- Verify every probe imports and uses the shared checkpoint/observation/action
  path rather than maintaining a second implementation.

### Layer 3: small end-to-end smoke tests

- Overfit a tiny fixed state batch and a tiny vision batch on CPU or one GPU.
- Confirm loss falls, sampler output becomes conditioning-dependent, checkpoint
  reload is identical, and raw/EMA selection is explicit.
- Exercise every CLI with invalid values and require a prompt, explanatory
  failure instead of a late JAX shape error or infinite loop.

### Layer 4: adversarial/mutation checks for the study capstone

Deliberately mutate one invariant at a time and ensure a named test fails:

- reverse `x1 - x0`;
- integrate with `-dt` or a reversed time grid;
- draw one scalar `t` per batch;
- double-divide images by 255;
- swap camera slots;
- compute stats from train plus validation;
- cross an episode boundary in a chunk;
- seed the observation buffer with zeros;
- update history only once per replan;
- skip action clipping or swap quaternion ordering;
- load raw parameters when the manifest says EMA;
- use a different resize implementation at deployment.

This turns the study guide's “break and fix” exercise into a reusable regression
suite rather than a one-off conversation with another model.

## Refactor phases for discussion

### Phase 0: tests around current behavior

- Add `tests/` and lightweight development dependencies.
- Move existing module self-tests into named tests while keeping convenient
  `python -m` smoke commands if desired.
- Add validation tests for the confirmed defects above.
- Record the current resize mismatch as a failing/expected contract test before
  choosing which implementation becomes canonical.

**Why first:** it establishes whether later changes preserve intended behavior.

### Phase 1: correctness guardrails

- Validate every CLI/config/cache/checkpoint invariant early.
- Make cache merging camera-safe.
- Honor checkpoint resolution in all probes.
- Make output creation collision-safe and overwrites explicit.
- Add a versioned checkpoint manifest and a legacy migration function.
- Choose and enforce one resize implementation.

### Phase 2: one shared runtime

- Extract checkpoint loading, observation preprocessing, action decoding, and
  the plan/execute state machine from `eval_sim.py`.
- Rewrite `eval_sim.py` as environment setup plus a call to that runtime.
- Change every probe to compose the same runtime objects.

This phase gives the largest comprehension payoff: there becomes exactly one
place to trace “pixels to robot action.”

### Phase 3: clarify algorithm and data modules

- Move pure flow math out of the file that also contains state networks.
- Move normalization away from the water-plant-specific loader.
- Make window-index construction one pure shared function used by both policy
  families.
- Add small typed containers/protocols for stats and observations without hiding
  JAX arrays behind a framework.

### Phase 4: reduce training duplication and repair docs

- Share EMA, schedule, logging, checkpoint, and metric code while keeping state
  and vision entry points visibly separate.
- Add a `--trace-one-batch` or standalone learning command that prints indices,
  shapes, dtypes, ranges, PRNG ownership, and action transforms.
- Rewrite `README.md` as the front door and update `STUDY_GUIDE.md` to the new
  reading order.
- Mark historical result documents as immutable experiment records; keep live
  “known gaps” in one maintained location.

## Decisions to make before implementation

1. **Scope:** prioritize the vision path and keep state v1 as a teaching
   baseline, or give both training stacks equal production support? My default:
   preserve state v1, but spend refactor effort on shared core/runtime and v2.
2. **Resize compatibility:** recache/retrain with one canonical processor, or
   preserve training-cache behavior and make runtime reproduce PyAV exactly?
   My default: preserve the cache behavior first, measure SR, then decide whether
   recaching is worth a controlled experiment.
3. **Old checkpoints:** must every existing checkpoint remain directly loadable?
   My default: yes, through explicit version-0 migration tests—not runtime
   defaults mixed into new code.
4. **Test environment:** should fast CPU tests be mandatory even if model smoke
   tests stay GPU-only? My default: yes; the core, windowing, layouts, configs,
   preprocessing, and fake rollout can all be tested without DexJoCo or a GPU.
5. **Refactor granularity:** land one phase at a time with behavior-preserving
   commits, or do a larger package move? My default: small phases, with file
   moves only after tests exist.

## Review verification performed

- Read all files under `src/fmpolicy`, all probe scripts, package metadata, and
  the primary overview/algorithm/study documents.
- `python -m compileall -q src` passed in the existing virtual environment.
- `python -m fmpolicy.policy` passed its current self-test (CPU fallback after a
  harmless CUDA-plugin warning on this machine).
- Targeted scripts confirmed Euler-step behavior, UNet horizon failures, and
  PyAV/Pillow resize differences.
- No project-owned test suite or CI configuration was found. `pytest` and `ruff`
  are not installed in the current environment.
- The dataset-backed `data.py` self-test is a heavyweight integration check and
  did not finish quickly enough for this initial review; it should not be the
  only test of normalization/windowing behavior.
