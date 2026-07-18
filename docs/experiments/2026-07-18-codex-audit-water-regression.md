# Codex-audit water-plant regression

**Date:** 2026-07-18  
**Branch:** `codex-audit`  
**Verdict:** pass

This check exercises the refactored raw-data windowing, state training,
versioned checkpoint writer/loader, action decoding, and execute-K evaluation
path against the repository's documented state-policy control.

## Matched recipe

```bash
uv run python -m fmpolicy.train \
  datasets/raw/dexjoco_raw_datasets/water_plant \
  --steps 60000 --horizon 8 --obs-noise 0.05 \
  --hidden 1024 --blocks 4 \
  --out checkpoints/codex_audit_water_h8_seed0

~/anaconda3/envs/dexjoco/bin/python -m fmpolicy.eval_sim \
  checkpoints/codex_audit_water_h8_seed0 \
  --episodes 50 --seed 0 --n-steps 10 --exec-steps 4
```

The exact archived comparison cell is
`checkpoints/fm_h8_noise_big/eval_water_plant_n10_exec4_seed0_29of50.json`.

## Results

| Check | Result |
|---|---:|
| Archived report | 29/50 (58%) |
| Archived checkpoint through refactored evaluator | 29/50 (58%) |
| Fresh `codex-audit` training through refactored evaluator | 30/50 (60%) |

- The archived checkpoint retained all 50 archived success/failure labels under
  the refactored evaluator. Four episode step counts changed, without changing
  outcomes; this is consistent with simulator/GPU numerical sensitivity.
- The fresh checkpoint agreed with the archived checkpoint on 47/50 episode
  outcomes. Seeds 17 and 31 changed failure to success; seed 40 changed success
  to failure, for a net change of +1/50.
- Training normalization statistics were byte-identical to the archived run.
- Final sampler MSE was `0.099320` versus archived `0.099326`; sampled standard
  deviation was `0.5391` in both runs. Maximum absolute difference across EMA
  parameter leaves was `8.91e-4`, consistent with GPU nondeterminism.

## Generated artifacts

- Fresh checkpoint: `checkpoints/codex_audit_water_h8_seed0/`
- Fresh evaluation:
  `eval_water_plant_final_n10_exec4_seed0_30of50_20260718-163706.json`
- Archived-checkpoint rerun:
  `checkpoints/fm_h8_noise_big/eval_water_plant_final_n10_exec4_seed0_29of50_20260718-163834.json`

The checkpoint directory is about 410 MB because the new writer retains EMA
and raw snapshots at five evenly spaced training steps in addition to the final
rolling files.
