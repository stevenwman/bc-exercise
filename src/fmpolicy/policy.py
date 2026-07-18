"""Flow-matching policy: math + networks. The complete algorithm lives here.

Shape conventions used in every annotation:
    B = batch size
    H = action horizon (chunk length, default 4)
    A = action dim (22: xyz(3) + rotvec(3) + hand(16))
    C = conditioning dim (38-d state: proprio 23 + episode context 15)

Time convention [CORRECTNESS-CRITICAL, pick one and never mix]:
    t = 0  -> pure noise x0 ~ N(0, I)
    t = 1  -> pure data  x1
    (pi0 paper prints the reverse direction; do not copy formulas across.)

All action-space math happens in NORMALIZED space ([-1, 1] per dim).
Normalization/unnormalization is the caller's job (data.py / eval_sim.py).
"""

import flax.linen as nn
import jax
import jax.numpy as jnp

from fmpolicy.contracts import validate_euler_steps

# ======================================================================
# Flow-matching math (pure functions of arrays; no parameters of its own)
# ======================================================================


def sample_xt(x1, x0, t):
    """Linear-path interpolant:  x_t = t*x1 + (1-t)*x0.

    [CORRECTNESS-CRITICAL] The path definition. Together with the velocity
    target below it defines the whole objective. Straight-line path =>
    the target velocity is constant in t, which is what makes few-step
    Euler sampling viable.

    x1: [B, ...] data          (policy: [B, H, A] normalized action chunk)
    x0: [B, ...] noise         same shape as x1
    t:  [B]      per-sample time in [0, 1]
    ->  [B, ...] point on the path, same shape as x1
    """
    # [B] -> [B, 1, ..., 1] so t broadcasts against any trailing shape
    t = t.reshape(t.shape[0], *([1] * (x1.ndim - 1)))
    return t * x1 + (1 - t) * x0


def fm_loss(apply_fn, params, key, x1, cond=None):
    """Conditional flow-matching loss for one batch.

    Objective:  E_{t~U(0,1), x0~N(0,I)} || v_theta(x_t, t, cond) - (x1 - x0) ||^2

    [CORRECTNESS-CRITICAL]
      - v* = x1 - x0 must match the path derivative d/dt sample_xt = x1 - x0.
      - t must be PER-SAMPLE [B], not one scalar per batch (scalar t trains
        the whole batch at one noise level -> high gradient variance).
    [TUNABLE]
      - t distribution: U(0,1) here. pi0 skews toward t=0 (Beta); only a
        knob for large models, changes where capacity is spent on the path.

    x1:   [B, ...] normalized data batch
    cond: [B, C] or None -- passed through to the network untouched
    ->    scalar loss
    """
    k_noise, k_time = jax.random.split(key, 2)
    x0 = jax.random.normal(k_noise, x1.shape)          # [B, ...] N(0, I)
    t = jax.random.uniform(k_time, (x1.shape[0],))     # [B] per-sample times
    x_t = sample_xt(x1, x0, t)                         # [B, ...] on the path
    v_pred = apply_fn(params, x_t, t, cond)            # [B, ...] predicted velocity
    v_star = x1 - x0                                   # [B, ...] true velocity
    return jnp.mean((v_pred - v_star) ** 2)            # scalar


def euler_sample(apply_fn, params, key, cond, shape, n_steps=10):
    """Generate: integrate noise (t=0) -> data (t=1) with fixed-step Euler.

    [CORRECTNESS-CRITICAL] integration direction (+dt, toward data) and the
    left-endpoint time grid t_i = i/n_steps (velocity queried at current x, t).
    [TUNABLE] n_steps: accuracy vs latency. Straight-ish learned paths mean
    ~10 steps suffice; 2 steps visibly blurs, 50 buys little.

    cond:  [B, C] or None -- same conditioning at every step
    shape: output shape, e.g. (B, H, A)
    ->     [*shape] sample at t=1 (raw; caller clamps/unnormalizes)
    """
    validate_euler_steps(n_steps)
    if not shape or any(dim <= 0 for dim in shape):
        raise ValueError(f"shape must contain positive dimensions, got {shape}")
    x = jax.random.normal(key, shape)                  # [B, ...] start at noise
    dt = 1.0 / n_steps
    for i in range(n_steps):
        t = jnp.full((shape[0],), i * dt)              # [B] current time
        x = x + dt * apply_fn(params, x, t, cond)      # Euler step toward data
    return x


# ======================================================================
# Networks
# ======================================================================


def timestep_embedding(t, dim=128, max_period=10_000.0):
    """Fourier features of scalar time: [B] -> [B, dim].

    Why not raw t: MLPs are biased toward low-frequency functions of their
    inputs; sharp t-dependence of the velocity field is hard to carve from
    one scalar. Sin/cos at log-spaced frequencies is a basis in which
    t-dependence becomes ~linear. [TUNABLE: dim; mechanism, not accuracy-
    critical at this scale.]
    """
    if dim < 2 or dim % 2:
        raise ValueError(f"embedding dim must be an even integer >= 2, got {dim}")
    half = dim // 2
    freqs = jnp.exp(-jnp.log(max_period) * jnp.arange(half) / half)  # [half]
    args = t[:, None] * freqs[None, :] * 1000.0        # [B, half]; t~[0,1] -> freq range
    return jnp.concatenate([jnp.sin(args), jnp.cos(args)], axis=-1)  # [B, dim]


class VelocityMLP(nn.Module):
    """Concat-conditioned velocity network v_theta(x_t, t, cond).

    v1 conditioning = plain concatenation at the input. (v1.5 upgrades this
    to adaLN-Zero modulation; v2 to a DiT. Same fm math above survives.)

    __call__(x_t [B, H, A], t [B], cond [B, C]) -> velocity [B, H, A]
    """

    hidden: int = 512     # [TUNABLE] width; capacity knob
    n_blocks: int = 3     # [TUNABLE] depth; capacity knob
    t_dim: int = 128      # [TUNABLE] time-embedding size

    @nn.compact
    def __call__(self, x_t: jnp.ndarray, t: jnp.ndarray, cond: jnp.ndarray) -> jnp.ndarray:
        B = x_t.shape[0]
        chunk_shape = x_t.shape[1:]                        # (H, A)
        x_flat = x_t.reshape(B, -1)                        # [B, H*A]

        t_emb = timestep_embedding(t, self.t_dim)          # [B, t_dim]
        t_emb = nn.silu(nn.Dense(self.t_dim)(t_emb))       # [B, t_dim] learned mix

        h = jnp.concatenate([x_flat, cond, t_emb], axis=-1)  # [B, H*A + C + t_dim]
        h = nn.Dense(self.hidden)(h)                       # [B, hidden]

        for _ in range(self.n_blocks):                     # pre-norm residual blocks
            r = nn.LayerNorm()(h)                          # [B, hidden]
            r = nn.silu(nn.Dense(self.hidden)(r))          # [B, hidden]
            r = nn.Dense(self.hidden)(r)                   # [B, hidden]
            h = h + r                                      # residual add

        # Zero-init head [CORRECTNESS-HELPFUL]: v=0 at init -> the first
        # gradient steps are informative instead of fighting random output.
        v = nn.Dense(x_flat.shape[-1], kernel_init=nn.initializers.zeros)(h)  # [B, H*A]
        return v.reshape(B, *chunk_shape)                  # [B, H, A]


class RegressionMLP(nn.Module):
    """L2 baseline: deterministic cond -> chunk. Learns the conditional MEAN
    of the action distribution (FM learns the full distribution). Same trunk
    as VelocityMLP minus time machinery, so comparisons isolate the objective.

    __call__(cond [B, C]) -> [B, horizon, action_dim]
    """

    horizon: int = 4
    action_dim: int = 22
    hidden: int = 512
    n_blocks: int = 3

    @nn.compact
    def __call__(self, cond: jnp.ndarray) -> jnp.ndarray:
        B = cond.shape[0]
        h = nn.Dense(self.hidden)(cond)                    # [B, hidden]
        for _ in range(self.n_blocks):
            r = nn.LayerNorm()(h)
            r = nn.silu(nn.Dense(self.hidden)(r))
            r = nn.Dense(self.hidden)(r)
            h = h + r
        out = nn.Dense(self.horizon * self.action_dim,
                       kernel_init=nn.initializers.zeros)(h)   # [B, H*A]
        return out.reshape(B, self.horizon, self.action_dim)  # [B, H, A]


# ======================================================================
# Self-test:  python -m fmpolicy.policy
# ======================================================================


def _selftest() -> None:
    import numpy as np

    key = jax.random.PRNGKey(0)

    # ---- sample_xt: endpoints, midpoint, both ranks ----
    for shape in [(8, 2), (8, 4, 22)]:
        k1, k0 = jax.random.split(jax.random.fold_in(key, shape[-1]))
        x1 = jax.random.normal(k1, shape)
        x0 = jax.random.normal(k0, shape)
        B = shape[0]
        assert np.allclose(sample_xt(x1, x0, jnp.zeros(B)), x0), "t=0 must return x0"
        assert np.allclose(sample_xt(x1, x0, jnp.ones(B)), x1), "t=1 must return x1"
        mid = sample_xt(x1, x0, jnp.full(B, 0.5))
        assert np.allclose(mid, (x0 + x1) / 2, atol=1e-6) and mid.shape == shape

    # ---- fm_loss: shapes arrive, zero-model value, key determinism ----
    B, shape = 4096, (4096, 8)
    x1 = jax.random.normal(jax.random.PRNGKey(1), shape)
    cond = jnp.ones((B, 3))
    seen = {}

    def probe_fn(params, x_t, t, c):
        seen["shapes"] = (x_t.shape, t.shape, c.shape)
        return jnp.zeros_like(x_t)

    loss = fm_loss(probe_fn, None, jax.random.PRNGKey(2), x1, cond)
    assert seen["shapes"] == (shape, (B,), (B, 3)), seen["shapes"]
    assert loss.shape == () and jnp.isfinite(loss)
    assert 1.8 < float(loss) < 2.2, float(loss)  # E[(x1-x0)^2] ~= Var+Var = 2

    l_a = fm_loss(probe_fn, None, jax.random.PRNGKey(3), x1, cond)
    l_b = fm_loss(probe_fn, None, jax.random.PRNGKey(3), x1, cond)
    l_c = fm_loss(probe_fn, None, jax.random.PRNGKey(4), x1, cond)
    assert l_a == l_b and l_a != l_c, "key determinism broken"

    # ---- euler_sample: grid, zero-field identity, constant-field exactness ----
    B, D = 16, 5
    cond5 = jnp.ones((B, 3))
    calls = []

    def trace_fn(params, x_t, t, c):
        calls.append((x_t.shape, float(t[0]), c.shape))
        return jnp.zeros_like(x_t)

    out = euler_sample(trace_fn, None, jax.random.PRNGKey(5), cond5, (B, D), n_steps=10)
    ts = [round(c[1], 6) for c in calls]
    assert ts == [round(i / 10, 6) for i in range(10)], ts
    assert all(c[0] == (B, D) and c[2] == (B, 3) for c in calls)
    noise = jax.random.normal(jax.random.PRNGKey(5), (B, D))
    assert np.allclose(out, noise), "zero velocity must return initial noise"

    c_vec = jnp.arange(1.0, D + 1)
    const_fn = lambda params, x_t, t, c: jnp.broadcast_to(c_vec, x_t.shape)
    out3 = euler_sample(const_fn, None, jax.random.PRNGKey(6), None, (B, D), n_steps=10)
    noise3 = jax.random.normal(jax.random.PRNGKey(6), (B, D))
    assert np.allclose(out3, noise3 + c_vec, atol=1e-5), "constant field integrates exactly"

    # ---- networks: shapes + param counts ----
    m = VelocityMLP()
    dummy = (jnp.zeros((2, 4, 22)), jnp.zeros(2), jnp.zeros((2, 38)))
    params = m.init(jax.random.PRNGKey(0), *dummy)
    assert m.apply(params, *dummy).shape == (2, 4, 22)
    r = RegressionMLP()
    rparams = r.init(jax.random.PRNGKey(0), jnp.zeros((2, 38)))
    assert r.apply(rparams, jnp.zeros((2, 38))).shape == (2, 4, 22)
    n_v = sum(p.size for p in jax.tree.leaves(params))
    n_r = sum(p.size for p in jax.tree.leaves(rparams))
    print(f"policy.py selftest OK  (VelocityMLP {n_v:,} / RegressionMLP {n_r:,} params)")


if __name__ == "__main__":
    _selftest()
