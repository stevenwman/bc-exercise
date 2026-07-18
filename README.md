# flow_exercise

A learning-first implementation of flow-matching behavior cloning for DexJoCo
manipulation tasks. The repository contains a state-policy teaching baseline and
a vision policy built from a shared flow-matching core.

## Read the code in this order

1. `src/fmpolicy/contracts.py` — the shapes and deployment invariants.
2. `src/fmpolicy/policy.py` — the three-function flow-matching algorithm, then
   the simple state MLP.
3. `src/fmpolicy/windowing.py` and `src/fmpolicy/data.py` — episode-safe chunks
   and normalization.
4. `src/fmpolicy/vision.py` — the ResNet, FiLM blocks, and temporal UNet.
5. `src/fmpolicy/train_vision.py` — one training batch from cache to EMA.
6. `src/fmpolicy/runtime/` and `src/fmpolicy/eval_sim.py` — checkpoint to robot
   action, including receding-horizon execution.
7. `src/fmpolicy/probes/` — experimental instruments built on the same runtime.

The detailed exercises and debugging benchmarks live in
[`docs/STUDY_GUIDE.md`](docs/STUDY_GUIDE.md). The structural audit and staged
refactor rationale live in [`docs/CODEBASE_REVIEW.md`](docs/CODEBASE_REVIEW.md).

## Fast verification

```bash
uv sync --group dev
JAX_PLATFORMS=cpu uv run pytest -q
uv run ruff check src tests
JAX_PLATFORMS=cpu uv run python -m fmpolicy.policy
```

The unit suite uses synthetic arrays and a fake environment; it does not require
DexJoCo, datasets, a GPU, or existing checkpoints.

## Main commands

```bash
# Build a vision cache
uv run python -m fmpolicy.cache_vision DATASET_ROOT CACHE_PATH

# Train vision flow matching
uv run python -m fmpolicy.train_vision CACHE_PATH --out checkpoints/vis_fm

# Train the state-policy teaching baseline
uv run python -m fmpolicy.train RAW_DATASET_ROOT

# Evaluate under the separately installed DexJoCo environment
python -m fmpolicy.eval_sim CHECKPOINT --episodes 50 --n-steps 20 --exec-steps 8
```

Cache builders refuse to replace an existing destination unless
`--overwrite` is supplied. Training creates unique run directories by default;
an explicit existing state-training output also requires `--overwrite`.

See [`docs/OVERVIEW.md`](docs/OVERVIEW.md) for datasets, results, simulator
setup, and environment-specific landmines. See
[`docs/FM_POLICY.md`](docs/FM_POLICY.md) for the algorithm and deployment
contract.
