# Lessons — flow_exercise project

**Written 2026-07-17.** The transferable knowledge from building and debugging a
flow-matching BC stack (state-MLP → vision-CNN, four DexJoCo tasks). Task
results live in OVERVIEW.md; experiment trails in docs/experiments/. This file
is what to re-read before the next project (v3, hardware, anything).

## Statistics discipline (the most expensive lessons)

1. **Small-n cells generate stories that die.** Six separate times, a 2-6
   success cell at n≤30 spawned a hypothesis (early-stop unlock, val-min
   grading, sharpening, easy-layout club, context effect, 20%-K8 cell) that
   larger n killed. On a ~5-10% task, n=15 cells are screening only; believe
   nothing below n=30; quote nothing below n=50.
2. **Selection bias is the diagnosis-layer trap.** "Seed 26 went 2/2, then
   0/18 — something changed!" — no: it was *selected for* going 2/2 out of 30
   seeds, then regressed to the mean. Condition on how the cell got your
   attention before computing surprise.
3. **Pre-register predictions; write them down before running.** The overnight
   campaign doc caught wrong mechanisms (my loss@t docstring, the resolution
   bet) precisely because predictions were on paper first.
4. **Match protocols before comparing across codebases.** Our fold "78% vs
   their 43%" collapsed to parity once episode caps were matched (theirs 500,
   ours 1200); 20 of our 39 successes finished after their cap. An SR without
   its episode cap is meaningless. Self-describing eval logs (per-episode
   steps) let us re-score under any protocol without re-running.

## Metric hierarchy (offline lies, in both directions)

5. Three levels: teacher-forced val loss → open-loop sampler MSE → closed-loop
   SR. Each can be blind to the next. Documented dissociations: val loss
   anti-predictive twice (final beat val-min closed-loop); sampler MSE
   identical for a 100% policy and a 0% policy; and the sharpest — **2× data
   halved val loss with zero closed-loop change** (off-policy data improves
   prediction on demo states, not on the policy's own drifted states — the
   DAgger argument, measured end-to-end).
6. FM-specific: training loss plateaus at irreducible pairing variance —
   never a quality signal. Sample-based metrics or nothing.

## Knobs are regime-conditional

7. No knob verdict transferred across regimes: H=8 lost on a weak model, won
   on a strong one; exec-K optimum moved with feature quality (fold: 4→16 with
   crop) and with task (assembly: nothing; hanoi: K16 tripled SR); crop was
   neutral on water, 4× on fold, null on assembly; obs-noise paid only on
   strong models. Corollary: re-sweep cheap knobs after ANY change that moves
   model quality; never import a tuning verdict.
8. Capacity × steps is a joint lever (either alone failed on v1); but on a
   harder task family, both together still hit a structural floor. Knobs
   shuffle noise around a floor; only structural changes (information in obs,
   data type, architecture) move floors.

## Diagnosis beats iteration

9. The handover/lock-in probes localized the bimanual failure (opening-phase
   drift) with ~2 hours of compute after ~20 hours of null knob sweeps.
   Instrument first: phase funnels, spread (uncertainty) maps, counterfactual
   splices (demo-prefix handover, own-prefix re-roll), input ablations.
10. **Adversarial review of surprising results is not optional.** The 9/10
    handover "breakthrough" contained: physics-momentum fake successes
    (zero-action baseline caught it), an already-solved-alignment confound,
    and a placement confound. The review turned a false positive into the
    project's central finding. Always demand: what's the do-nothing baseline,
    what was selected on, what does the control condition say.
11. Controls made the difference between anecdote and evidence: zero-action
    columns, X=0 placement cell, fidelity checks with kill criteria.

## Determinism architecture (sim)

12. The only nondeterminism in the whole stack is GPU rasterization (±1 LSB,
    ~70% driver dithering, rest unfixable from userland). Physics, policy, and
    resets are bit-exact given seeds/inputs. Consequences: live vision
    rollouts are draws (per-seed success is a probability); recordings replay
    exactly forever (record-then-watch, not watch-live); osmesa when a rollout
    itself must repeat; statistical protocols regardless — hardware has no
    seeds.

## Infrastructure bites (each cost real hours)

13. pgrep-based waiters self-match their own command line — hit TWICE despite
    a "fix". Idiom: bracket a character (`pgrep -f "patter[n]"`), or don't
    queue by process-grep at all.
14. Suppressing stderr on probe runs hides crashes as empty output. Capture
    everything; filter at read time.
15. Env/dependency landmines documented in OVERVIEW §4 (numpy-2 sim patch,
    package shadowing, conda-vs-venv python resolution, broken zarr in sim
    env → prepared-npz pattern for cross-env data).
16. Every run dir self-describing (config + stats + logs + snapshots + eval
    JSONs with all parameters in the filename) is what made every retroactive
    analysis in this project possible. The cost is near zero; pay it always.

## Process

17. Guidance-mode split (human writes the learning-dense core, agent does
    plumbing, decisions exposed with mechanisms before code) produced both
    working systems and durable understanding — the actual goal.
18. Slack/async reports need full-prose structure with baselines; terminal
    terseness does not transfer to context-free channels.
