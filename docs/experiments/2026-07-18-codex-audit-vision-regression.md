# Codex-audit CNN water-plant regression

**Date:** 2026-07-18  
**Branch:** `codex-audit`  
**Verdict:** pass

This is the full vision-policy regression, separate from the faster state-MLP
check. It exercises `WindowDataset`, ResNet18 image conditioning, the temporal
FiLM-UNet, EMA/raw snapshot writing, schema-v1 checkpoint reconstruction,
canonical PyAV preprocessing, and receding-horizon simulator execution.

## Matched training recipe

```bash
uv run python -m fmpolicy.train_vision \
  datasets/cache/water_plant_96 \
  --steps 100000 \
  --out checkpoints/codex_audit_water_vision
```

The run used the documented defaults: 57,666,774 parameters, batch 64,
`n_obs=2`, horizon 16, no crop, EMA 0.9999, and seed 0. It completed in about
29 minutes on an RTX 5090.

Generated checkpoint:
`checkpoints/20260718-164803-655860_codex_audit_water_vision/`.

## Training comparison

| Metric at step 100k | Archived CNN | Fresh CNN |
|---|---:|---:|
| sampler MSE | 0.039462 | 0.039449 |
| sampled std | 0.5374 | 0.5372 |
| clamp fraction | 0.24% | 0.25% |

The normalization statistics files are byte-identical. The new schema-v1
checkpoint reconstructs successfully through the shared runtime loader.

## Matched evaluation

```bash
~/anaconda3/envs/dexjoco/bin/python -m fmpolicy.eval_sim CHECKPOINT \
  --episodes 50 --seed 0 --n-steps 50 --exec-steps 8
```

| Checkpoint | Result |
|---|---:|
| Archived `20260712-153626_vis_fm` | 42/50 (84%) |
| Fresh `codex-audit` CNN | 42/50 (84%) |

The checkpoints agreed on 48/50 individual success/failure labels. Seed 21
failed only for the archived checkpoint; seed 34 failed only for the fresh
checkpoint. All other outcomes agreed.

The earlier archived headline was 10/10, with nearby 15-episode cells reaching
15/15. Those small samples were optimistic: the new matched 50-episode control
shows that 84% is the stronger baseline estimate for this exact recipe and
current simulator/GPU stack.

## Reproducibility caveat

A separate 10-episode run of the fresh checkpoint scored 9/10 because seed 8
failed. In the subsequent 50-episode run, the same seed succeeded and the first
ten seeds scored 10/10. Seeding fixes environment layouts and PRNG streams, but
GPU convolution and simulator numerical behavior are not bit-exact enough to
guarantee identical borderline rollouts across processes. Paired seeds remain
useful, but repeat runs or larger samples are required for close comparisons.

## Artifacts

- Fresh 50-episode report:
  `checkpoints/20260718-164803-655860_codex_audit_water_vision/eval_water_plant_final_n50_exec8_seed0_42of50_20260718-172515.json`
- Archived matched control:
  `checkpoints/20260712-153626_vis_fm/eval_water_plant_final_n50_exec8_seed0_42of50_20260718-173005.json`
- Fresh checkpoint directory size: approximately 2.6 GB, including five
  persistent EMA/raw snapshot pairs plus final rolling files.
