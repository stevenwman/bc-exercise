"""v2 vision policy: ResNet18 encoders + FiLM-conditioned 1-D temporal UNet head.

Architecture (Diffusion-Policy lineage, flow-matching objective — fm math in
policy.py is UNCHANGED and reused):

    imgs [B, n_obs=2, n_cams=2, 96, 96, 3] u8 ─ ResNet18 per (cam,frame) ─┐
    proprio [B, 2, 23] ────────────────── flatten ──────────────────────── ├─ g [B, 2094]
    t [B] ─ timestep_embedding ─ MLP ─ temb [B, 128] ──────────────────────┤
                                                                cond = [temb, g]  [B, 2222]
    x_t [B, 16, 22] ── ConditionalUNet1D (FiLM resblocks) ── velocity [B, 16, 22]

Conventions adopted from the working reference (dit4djc FLOW_CNN.md):
  - images cached 96px uint8; /255 happens INSIDE the model (single owner)
  - crop 96->76 is a train-time augmentation flag (dominant on fine-manip tasks)
  - n_obs=2 frames, horizon 16 predicted / 8 executed at eval, Euler K up to 50

Tier-1 facts (the ones that matter for tuning/debugging; the rest is bookkeeping):
  1. Slot structure: encoder -> cond vector -> denoiser over the chunk.
  2. Conditioning re-enters at EVERY resblock via FiLM (vs concat-once in v1's MLP).
  3. Temporal conv = smoothness prior on the action sequence. Good for pose
     targets; the wrong head for high-frequency action spaces (DP paper caveat).
  4. Normalization owners: /255 here (images), stats.json in data.py (proprio,
     actions). One owner each, never two.
"""

import flax.linen as nn
import jax
import jax.numpy as jnp

from fmpolicy.contracts import validate_vision_shape
from fmpolicy.policy import timestep_embedding

# ======================================================================
# ResNet18 encoder (scratch init, GroupNorm instead of BatchNorm)
# ======================================================================


class BasicBlock(nn.Module):
    """Standard ResNet basic block: two 3x3 convs + identity/projected skip."""

    features: int
    strides: int = 1

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        residual = x
        h = nn.Conv(self.features, (3, 3), strides=(self.strides, self.strides),
                    use_bias=False)(x)
        h = nn.GroupNorm(num_groups=32)(h)
        h = nn.silu(h)
        h = nn.Conv(self.features, (3, 3), use_bias=False)(h)
        h = nn.GroupNorm(num_groups=32)(h)
        if residual.shape[-1] != self.features or self.strides != 1:
            residual = nn.Conv(self.features, (1, 1),
                               strides=(self.strides, self.strides),
                               use_bias=False)(x)
            residual = nn.GroupNorm(num_groups=32)(residual)
        return nn.silu(h + residual)


class ResNet18(nn.Module):
    """[B, 96, 96, 3] float in [0,1] -> [B, 512].

    GroupNorm not BatchNorm: no batch statistics -> behavior independent of
    batch size and no train/eval mode split (matters for batch-1 rollouts).
    Spatial ladder at 96px input: 96 -> 48 (stem) -> 24 (pool) -> 24 -> 12 -> 6 -> 3 -> GAP.
    """

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        h = nn.Conv(64, (7, 7), strides=(2, 2), use_bias=False)(x)   # [B, 48, 48, 64]
        h = nn.GroupNorm(num_groups=32)(h)
        h = nn.silu(h)
        h = nn.max_pool(h, (3, 3), strides=(2, 2), padding="SAME")   # [B, 24, 24, 64]

        for i, (feats, blocks) in enumerate([(64, 2), (128, 2), (256, 2), (512, 2)]):
            for b in range(blocks):
                strides = 2 if (i > 0 and b == 0) else 1             # downsample at stage entry
                h = BasicBlock(features=feats, strides=strides)(h)
        # [B, 3, 3, 512]
        return h.mean(axis=(1, 2))                                   # GAP -> [B, 512]


# ======================================================================
# FiLM resblock — the conditioning mechanism (adaLN's direct ancestor)
# ======================================================================


class FiLMResBlock1D(nn.Module):
    """Conditioned temporal-conv residual block.

    __call__(x [B, T, C_in], cond [B, D]) -> [B, T, c_out]

    cond does not join the input; it PARAMETERIZES the block: a zero-init
    Dense maps cond -> per-channel (scale, shift) applied between the convs.
    Zero-init => (1 + 0)*h + 0 = identity modulation at init — the same
    start-neutral philosophy as v1's zero-init head. adaLN-Zero (v3) = this
    plus a LayerNorm in front and a gate on the residual branch.
    """

    c_out: int
    kernel: int = 5

    @nn.compact
    def __call__(self, x: jnp.ndarray, cond: jnp.ndarray) -> jnp.ndarray:
        h = nn.Conv(self.c_out, (self.kernel,))(x)                   # [B, T, c_out]
        h = nn.GroupNorm(num_groups=8)(h)
        h = nn.silu(h)

        film = nn.Dense(2 * self.c_out,
                        kernel_init=nn.initializers.zeros)(cond)     # [B, 2*c_out]
        scale, shift = jnp.split(film, 2, axis=-1)                   # each [B, c_out]
        h = h * (1 + scale[:, None, :]) + shift[:, None, :]          # broadcast over T

        h = nn.Conv(self.c_out, (self.kernel,))(h)                   # [B, T, c_out]
        h = nn.GroupNorm(num_groups=8)(h)
        h = nn.silu(h)

        if x.shape[-1] != self.c_out:                                # project skip if needed
            x = nn.Conv(self.c_out, (1,))(x)
        return h + x


# ======================================================================
# The UNet head
# ======================================================================


class ConditionalUNet1D(nn.Module):
    """FiLM-conditioned temporal UNet: (x_t, cond) -> velocity.

    __call__(x [B, 16, 22], cond [B, D]) -> [B, 16, 22]

    Length ladder 16 -> 8 -> 4 -> 8 -> 16; channels 256 -> 512 -> 1024 -> 512 -> 256.
    Skip connections concat encoder features into the decoder at matching
    lengths — for denoising they carry the high-resolution detail of x_t that
    the bottleneck squeezed out. Every block gets the same cond (re-injection).
    """

    act_dim: int = 22
    dims: tuple = (256, 512, 1024)   # channel ladder; capacity knob

    @nn.compact
    def __call__(self, x: jnp.ndarray, cond: jnp.ndarray) -> jnp.ndarray:
        d0, d1, d2 = validate_vision_shape(x.shape[1], self.dims)
        h = FiLMResBlock1D(c_out=d0)(x, cond)                        # [B, 16, d0]
        skip0 = h
        h = nn.Conv(d0, (3,), strides=(2,))(h)                       # [B,  8, d0]
        h = FiLMResBlock1D(c_out=d1)(h, cond)                        # [B,  8, d1]
        skip1 = h
        h = nn.Conv(d1, (3,), strides=(2,))(h)                       # [B,  4, d1]

        h = FiLMResBlock1D(c_out=d2)(h, cond)                        # [B,  4, d2]
        h = FiLMResBlock1D(c_out=d2)(h, cond)                        # [B,  4, d2]

        h = nn.ConvTranspose(d1, (4,), strides=(2,))(h)              # [B,  8, d1]
        h = jnp.concatenate([h, skip1], axis=-1)                     # [B,  8, 2*d1]
        h = FiLMResBlock1D(c_out=d1)(h, cond)                        # [B,  8, d1]
        h = nn.ConvTranspose(d0, (4,), strides=(2,))(h)              # [B, 16, d0]
        h = jnp.concatenate([h, skip0], axis=-1)                     # [B, 16, 2*d0]
        h = FiLMResBlock1D(c_out=d0)(h, cond)                        # [B, 16, d0]

        # zero-init head: velocity starts at 0, learns from there (v1 tradition)
        return nn.Conv(self.act_dim, (1,),
                       kernel_init=nn.initializers.zeros)(h)         # [B, 16, 22]


# ======================================================================
# Full velocity net: drop-in apply_fn for policy.fm_loss / policy.euler_sample
# ======================================================================


class VisionVelocityNet(nn.Module):
    """__call__(x_t [B, 16, 22], t [B], obs) -> [B, 16, 22]

    obs = {"imgs":    [B, n_obs, n_cams, 96, 96, 3] uint8,
           "proprio": [B, n_obs, 23] float32, stats-normalized}

    fm.py passes cond through opaquely, so the dict obs needs no fm changes.
    ONE ResNet18 shared across all (frame, camera) slots via batch-folding;
    slot identity survives in the position of each 512-d block in g.
    """

    t_dim: int = 128
    unet_dims: tuple = (256, 512, 1024)

    @nn.compact
    def __call__(self, x_t: jnp.ndarray, t: jnp.ndarray, obs: dict) -> jnp.ndarray:
        imgs, proprio = obs["imgs"], obs["proprio"]
        B, n_obs, n_cams = imgs.shape[:3]

        x = imgs.astype(jnp.float32) / 255.0                # THE image normalization
        x = x.reshape(B * n_obs * n_cams, *imgs.shape[3:])  # fold slots into batch
        feats = ResNet18()(x)                               # [B*4, 512]
        feats = feats.reshape(B, n_obs * n_cams * 512)      # [B, 2048]

        g = jnp.concatenate([feats, proprio.reshape(B, -1)], axis=-1)   # [B, 2094]

        temb = timestep_embedding(t, self.t_dim)            # [B, 128]
        temb = nn.silu(nn.Dense(self.t_dim)(temb))

        cond = jnp.concatenate([temb, g], axis=-1)          # [B, 2222]
        return ConditionalUNet1D(act_dim=x_t.shape[-1], dims=self.unet_dims)(x_t, cond)


# ======================================================================
# Shape smoke test:  python -m fmpolicy.vision
# ======================================================================

if __name__ == "__main__":
    B = 2
    obs = {
        "imgs": jnp.zeros((B, 2, 2, 96, 96, 3), dtype=jnp.uint8),
        "proprio": jnp.zeros((B, 2, 23)),
    }
    m = VisionVelocityNet()
    params = m.init(jax.random.PRNGKey(0), jnp.zeros((B, 16, 22)), jnp.zeros(B), obs)
    out = m.apply(params, jnp.zeros((B, 16, 22)), jnp.zeros(B), obs)
    assert out.shape == (B, 16, 22), out.shape
    n = sum(p.size for p in jax.tree.leaves(params))
    per = {k: sum(p.size for p in jax.tree.leaves(v))
           for k, v in params["params"].items()}
    print(f"OK {out.shape}, total {n:,} params")
    for k, v in sorted(per.items()):
        print(f"  {k:24s} {v:,}")
