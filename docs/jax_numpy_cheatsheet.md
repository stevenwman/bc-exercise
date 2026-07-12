# JAX / NumPy Cheatsheet for the FM Project

Scoped to what milestones 1–5 actually need. numpy and `jax.numpy` (`jnp`)
share the API unless noted.

## Broadcasting — the one rule

Two shapes are compatible if, comparing **from the right**, each dim pair is
equal, or one of them is 1 (it gets stretched), or one is missing (treated
as 1).

```text
[B, D] * [B, D]  -> [B, D]   elementwise, trivial
[B, D] * [D]     -> [B, D]   [D] treated as [1, D], stretched over B
[B, D] * [B]     -> ERROR    aligns right: D vs B mismatch
[B, D] * [B, 1]  -> [B, D]   the 1 stretches over D   <- THE fm.py trick
```

Why `t[:, None]`: `t` is `[B]`, actions are `[B, 88]`. Naive `t * x` aligns
`B` against `88` → error (or worse, silent garbage if B == D). `t[:, None]`
makes `[B, 1]`, which stretches cleanly over the feature dim.

## Adding / removing axes

```python
t[:, None]            # [B] -> [B, 1]        (same as t.reshape(B, 1))
t[None, :]            # [B] -> [1, B]
x[..., None]          # append axis at the end
jnp.expand_dims(x, 1) # explicit version of [:, None]
x.squeeze(1)          # [T, 1, 38] -> [T, 38]  (errors if dim != 1: good, catches surprises)
x.reshape(B, -1)      # flatten trailing dims: [B, 4, 22] -> [B, 88]
x.reshape(B, 4, 22)   # and back; reshape is row-major, roundtrips exactly
```

`squeeze()` with no arg kills ALL size-1 dims — avoid; be explicit.

## Combining arrays

```python
jnp.concatenate([a, b], axis=-1)  # glue features: [B, 88] + [B, 38] -> [B, 126]
jnp.stack([a, b], axis=0)         # NEW axis: two [D] -> [2, D]
np.concatenate(list_of_eps)       # episodes [T_i, 22] -> [sum T, 22] (data loading)
```

concatenate = along existing axis, stack = creates new axis. Mixing them up
is a classic.

## Indexing / slicing

```python
x[i:i+4]              # rows i..i+3 — SILENTLY SHORTER near the end (see below)
x[idx]                # fancy indexing with int array idx: gathers rows [len(idx), ...]
x[:, 23:30]           # all rows, dims 23..29
x[-1]                 # last row
```

**Silent-truncation trap**: `x[i:i+4]` when `i+4 > len(x)` returns fewer than
4 rows, no error. Exactly what you hit building action chunks at episode ends
— that's why the spec says pad by repeating the last action. Assert chunk
shapes in your Dataset.

**JAX out-of-bounds trap**: `jnp_array[999999]` does NOT error — clamps to the
last element. numpy raises; jax doesn't. Validate indices on the numpy side.

## Reductions

```python
jnp.mean((a - b) ** 2)          # scalar MSE — the FM loss shape
jnp.mean(x, axis=0)             # per-dim mean over batch/time: [N, D] -> [D]
x.min(axis=0), x.max(axis=0)    # per-dim stats for normalization: [D]
jnp.linalg.norm(v, axis=-1)     # per-row vector norm
```

`axis=0` = collapse rows (statistic per column). `axis=-1` = collapse
features (statistic per row). If output shape surprises you, print it —
cheaper than staring at math.

## Random — jax.random (nothing like numpy)

```python
key = jax.random.PRNGKey(0)           # seed once
key, k1, k2 = jax.random.split(key, 3)  # split EVERY use; never reuse a key
x0 = jax.random.normal(k1, shape)       # N(0, 1)
t  = jax.random.uniform(k2, (B,))       # U[0, 1)
idx = jax.random.randint(k, (B,), 0, N) # batch sampling
jax.random.permutation(k, N)            # shuffled arange, for epoch shuffling
```

Same key → same numbers, every time, silently. If "random" behavior looks
suspiciously repetitive, you reused a key.

numpy side (fine for data loading, no keys needed):

```python
rng = np.random.default_rng(seed)
rng.permutation(N); rng.integers(0, N, size=B)
```

## dtype gotchas

```python
x.astype(np.float32)   # zarr action_rotvec is f64; jax wants f32
```

- JAX silently downcasts f64 → f32 on `jnp.asarray` (x64 disabled by default).
  Fine for us — just don't expect double precision.
- Images later (v2): uint8 → `.astype(np.float32) / 255.0`.

## Shape-debugging habits

```python
print(x.shape, x.dtype)                       # first move, always
jax.debug.print("t {}", t.shape)              # inside jit-ted fns (plain print lies under tracing)
assert x.shape == (B, 4, 22), x.shape         # asserts on shapes catch 90% of bugs
```

Silent broadcasting is the danger: `[B, 1] - [1, B]` → `[B, B]`, no error,
loss computes, training "runs", nothing learns. If a loss involves two
tensors, check both shapes match BEFORE the subtraction.

## Pytrees (params are nested dicts)

```python
params = model.init(key, dummy_x, dummy_t)      # {'params': {...}} nested dict
jax.tree.map(lambda p: p * 0.999, params)       # apply fn to every leaf (EMA!)
jax.tree.map(lambda e, p: 0.999*e + 0.001*p, ema, params)  # two-tree version
sum(p.size for p in jax.tree.leaves(params))    # param count
```

## jit rules of thumb

- `@jax.jit` a function → traced once per input SHAPE; python code inside runs
  at trace time only.
- Keep batch shapes constant → one compile. Changing shapes → recompiles
  (slow, looks like a hang).
- Python `if` on tensor VALUES inside jit → error. On shapes/static config → fine.
- Loops unroll: 10-step Euler in a jitted fn = fine; 10k-step training loop
  inside one jit = not fine (jit the step, loop in python).

## Where each shows up in this project

| Trick | Milestone |
|---|---|
| `t[:, None]` broadcast | M1 fm.py |
| key splitting | M1+ everywhere |
| `reshape(B, -1)` / back | M2 chunk flatten, M3 model head |
| `x[i:i+4]` + pad-at-end | M2 dataset |
| per-dim min/max, axis=0 | M2 normalization |
| concatenate features | M3 velocity net input |
| tree.map EMA | M3 train loop |
| squeeze(1) | M2 state [T,1,38] |
