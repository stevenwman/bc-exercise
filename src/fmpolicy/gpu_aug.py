"""Vendored from dit4djc/dp/gpu_aug.py (other repo, same author) — verbatim,
per its own warning: resampling conventions are behavior-relevant, do not refactor.

GPU-side ManiFlow aug in JAX (perf review #5). Replaces the CPU cv2 loader aug
(ManiFlowAugCache) which loader-binds the H100 (aug=none 0.16 vs cv2 0.72 min/ep = 4.5x).

FAITHFUL replica of the cv2 path (dit_train.py ManiFlowAugCache): crop ratio .95 to a CxC window
at an INTEGER offset (dy,dx in [0, ihw-C]), RESIZE-BACK to ihw with cv2's center-aligned bilinear
convention, rotate +/-5deg around (ihw/2, ihw/2) with replicate border, then color jitter
(brightness / per-image contrast / per-pixel saturation). Same crop/rot/jitter draw across the
n_obs window per (sample, camera).

Replicates cv2's TWO sequential bilinear resamples (crop+resize, THEN rotate) rather than fusing them
into one: a single composed resample applies bilinear ONCE where cv2 applies it twice, leaving a
~0.75/255 blur gap at image edges. Two passes match cv2 to mean|diff|=0.05/255, median 0.005, max 3.8
(the irreducible jax-vs-cv2 INTER_LINEAR rounding floor) with matched random params. The extra
resample is negligible vs the ResNet encoder; the 6x speedup comes from leaving the cv2 CPU loader.

An earlier version fused crop+resize+rotate as a single normalized affine with CONTINUOUS offsets and
NO center-alignment; it matched aug magnitude but cost ~13pts on fold (17 vs 30) because the geometry
differed from cv2. This version replicates cv2's exact conventions and two-pass resampling.

Loader ships RAW uint8; call maniflow_aug_gpu(imgs, key) inside the jitted train step. Eval uses the
raw frame (matches cv2 path: train-only aug)."""
import jax
import jax.numpy as jnp


def _apply(fg, dy, dx, ang, fb, fc, fs, ratio=0.95):
    """fg: (G, n_obs, H, W, 3) float32. Per-group geometric+color params (G,). Returns (G,n_obs,H,W,3).
    dy,dx: crop offset in original pixels (float ok). ang: radians. fb/fc/fs: jitter factors."""
    G, n_obs, H, W, _ = fg.shape
    ihw = H
    C = int(round(ihw * ratio))                          # 91 for ihw=96, ratio=.95 (matches cv2 round)
    c = ihw / 2.0                                         # cv2 rotation center (48.0), NOT (ihw-1)/2
    oi, oj = jnp.meshgrid(jnp.arange(ihw, dtype=jnp.float32),
                          jnp.arange(ihw, dtype=jnp.float32), indexing="ij")  # output px (row,col)
    cos, sin = jnp.cos(ang), jnp.sin(ang)                # (G,)

    def samp(im, yp, xp):                                # im:(H,W,3) -> resampled (H,W,3)
        return jnp.stack([jax.scipy.ndimage.map_coordinates(
            im[..., ch], [yp, xp], order=1, mode="nearest") for ch in range(3)], axis=-1)

    def sample_group(img_no, i):                         # img_no:(n_obs,H,W,3); TWO passes, cv2 order
        # PASS 1 -- crop+resize (C -> ihw), cv2 center-aligned: src = (dst+0.5)*C/ihw - 0.5, + offset
        ry1 = (oi + 0.5) * C / ihw - 0.5 + dy[i]
        rx1 = (oj + 0.5) * C / ihw - 0.5 + dx[i]
        resized = jax.vmap(lambda im: samp(im, ry1, rx1))(img_no)
        # PASS 2 -- rotate around c (cv2 warpAffine inverse map), BORDER_REPLICATE clamp
        rx = jnp.clip(cos[i] * (oj - c) - sin[i] * (oi - c) + c, 0.0, ihw - 1.0)
        ry = jnp.clip(sin[i] * (oj - c) + cos[i] * (oi - c) + c, 0.0, ihw - 1.0)
        return jax.vmap(lambda im: samp(im, ry, rx))(resized)

    fg = jax.vmap(sample_group)(fg, jnp.arange(G))       # crop+resize then rotate, all groups

    # color jitter, per (b,cam) broadcast over n_obs/H/W (same math/order as cv2 path)
    fb = fb[:, None, None, None, None]; fc = fc[:, None, None, None, None]; fs = fs[:, None, None, None, None]
    fg = fg * fb                                          # brightness
    m = fg.mean(axis=(2, 3, 4), keepdims=True); fg = (fg - m) * fc + m          # contrast (per-image)
    g = fg.mean(axis=-1, keepdims=True); fg = (fg - g) * fs + g                 # saturation (per-pixel)
    return jnp.clip(fg, 0, 255)


def maniflow_aug_gpu(imgs, key, ratio=0.95, rot_deg=5.0, jitter=(0.3, 0.4, 0.5)):
    """imgs: (B, n_obs, n_cams, H, W, 3) uint8/float -> augmented float32 in [0,255].
    Per-(b,cam) random INTEGER crop-offset + angle + jitter, shared across n_obs (matches cv2 path)."""
    B, n_obs, nc, H, W, _ = imgs.shape
    f = imgs.astype(jnp.float32)
    k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)
    G = B * nc                                            # one aug draw per (sample, camera)
    C = int(round(H * ratio))
    bj, cj, sj = jitter
    dy = jax.random.randint(k1, (G,), 0, H - C + 1).astype(jnp.float32)   # integer offset [0, H-C], like cv2
    dx = jax.random.randint(k2, (G,), 0, W - C + 1).astype(jnp.float32)
    ang = jax.random.uniform(k3, (G,), minval=-rot_deg, maxval=rot_deg) * (jnp.pi / 180.0)
    fb = jax.random.uniform(k4, (G,), minval=1 - bj, maxval=1 + bj)
    fc = jax.random.uniform(k5, (G,), minval=1 - cj, maxval=1 + cj)
    fs = jax.random.uniform(k6, (G,), minval=1 - sj, maxval=1 + sj)

    fg = f.transpose(0, 2, 1, 3, 4, 5).reshape(G, n_obs, H, W, 3)   # group by (b,cam)
    fg = _apply(fg, dy, dx, ang, fb, fc, fs, ratio=ratio)
    return fg.reshape(B, nc, n_obs, H, W, 3).transpose(0, 2, 1, 3, 4, 5)       # back to (B,n_obs,nc,...)


# ----------------------------------------------------------------------------------------------------
# rich_aug_gpu: mentor domain-randomization suite in JAX, on-the-fly, TEMPORALLY CONSISTENT.
# Same crop+resize+rot machinery as maniflow (geometry shared across n_obs per (b,cam)); adds
# gamma/luminance tone curve, per-channel reflectance gain, hue rotation + saturation + value
# (HSV-style color jitter, done as an RGB hue-rotation matrix -- jax-native, no cvtColor), and
# salt&pepper. Every param is drawn per (b,cam) and shared across the n_obs frame-stack (object &
# lighting consistent across the stack) EXCEPT the salt&pepper mask, which is per-frame (sensor noise
# is naturally uncorrelated and does not break scene consistency). Call inside the jitted train step.

def _geo(fg, dy, dx, ang, ratio):
    """Geometric only (crop+resize-back then rotate), cv2-faithful two-pass. fg:(G,n_obs,H,W,3)."""
    G, n_obs, H, W, _ = fg.shape
    ihw = H; C = int(round(ihw * ratio)); c = ihw / 2.0
    oi, oj = jnp.meshgrid(jnp.arange(ihw, dtype=jnp.float32),
                          jnp.arange(ihw, dtype=jnp.float32), indexing="ij")
    cos, sin = jnp.cos(ang), jnp.sin(ang)

    def samp(im, yp, xp):
        return jnp.stack([jax.scipy.ndimage.map_coordinates(
            im[..., ch], [yp, xp], order=1, mode="nearest") for ch in range(3)], axis=-1)

    def sample_group(img_no, i):
        ry1 = (oi + 0.5) * C / ihw - 0.5 + dy[i]
        rx1 = (oj + 0.5) * C / ihw - 0.5 + dx[i]
        resized = jax.vmap(lambda im: samp(im, ry1, rx1))(img_no)
        rx = jnp.clip(cos[i] * (oj - c) - sin[i] * (oi - c) + c, 0.0, ihw - 1.0)
        ry = jnp.clip(sin[i] * (oj - c) + cos[i] * (oi - c) + c, 0.0, ihw - 1.0)
        return jax.vmap(lambda im: samp(im, ry, rx))(resized)

    return jax.vmap(sample_group)(fg, jnp.arange(G))


def _hue_matrices(theta):
    """(G,) hue angles (rad) -> (G,3,3) rotation of RGB around the (1,1,1)/sqrt3 luminance axis
    (Rodrigues). Rotating around the gray axis shifts hue while preserving the luma projection."""
    G = theta.shape[0]
    c = jnp.cos(theta); s = jnp.sin(theta); k = 1.0 / jnp.sqrt(3.0)
    one = jnp.ones_like(c); zero = jnp.zeros_like(c)
    I = jnp.eye(3)[None]                                        # (1,3,3)
    aaT = jnp.full((G, 3, 3), k * k)                           # a a^T, a=(k,k,k) -> all 1/3
    Kx = jnp.stack([jnp.stack([zero, -k * one,  k * one], -1),  # cross-product matrix [a]_x
                    jnp.stack([k * one, zero, -k * one], -1),
                    jnp.stack([-k * one, k * one, zero], -1)], -2)   # (G,3,3)
    return I * c[:, None, None] + aaT * (1 - c)[:, None, None] + Kx * s[:, None, None]


def rich_aug_gpu(imgs, key, ratio=0.9, rot_deg=5.0, gamma=(0.8, 1.25), refl=(0.85, 1.15),
                 hue_deg=20.0, sat=(0.85, 1.15), val=(0.85, 1.15), sp_p=0.01):
    """imgs: (B,n_obs,n_cams,H,W,3) uint8/float -> augmented float32 [0,255]. Rich domain-rand suite;
    geometry + photometric shared across n_obs per (b,cam) (temporal consistency), salt&pepper per-frame."""
    B, n_obs, nc, H, W, _ = imgs.shape
    f = imgs.astype(jnp.float32)
    ks = jax.random.split(key, 10)
    G = B * nc
    C = int(round(H * ratio))
    dy = jax.random.randint(ks[0], (G,), 0, H - C + 1).astype(jnp.float32)
    dx = jax.random.randint(ks[1], (G,), 0, W - C + 1).astype(jnp.float32)
    ang = jax.random.uniform(ks[2], (G,), minval=-rot_deg, maxval=rot_deg) * (jnp.pi / 180.0)
    gam = jax.random.uniform(ks[3], (G,), minval=gamma[0], maxval=gamma[1])
    rgain = jax.random.uniform(ks[4], (G, 3), minval=refl[0], maxval=refl[1])
    hue = jax.random.uniform(ks[5], (G,), minval=-hue_deg, maxval=hue_deg) * (jnp.pi / 180.0)
    fsat = jax.random.uniform(ks[6], (G,), minval=sat[0], maxval=sat[1])
    fval = jax.random.uniform(ks[7], (G,), minval=val[0], maxval=val[1])
    spf = jax.random.uniform(ks[8], (G,), minval=0.0, maxval=sp_p)

    fg = f.transpose(0, 2, 1, 3, 4, 5).reshape(G, n_obs, H, W, 3)
    fg = _geo(fg, dy, dx, ang, ratio)                          # crop+resize+rot (shared across n_obs)
    # gamma / luminance tone curve
    fg = 255.0 * (jnp.clip(fg, 0, 255) / 255.0) ** gam[:, None, None, None, None]
    # reflectance: per-channel gain
    fg = fg * rgain[:, None, None, None, :]
    # hue rotation (HSV-style, shared across n_obs)
    fg = jnp.einsum("gnhwc,gdc->gnhwd", fg, _hue_matrices(hue))
    # saturation (per-pixel) then value (brightness)
    gray = fg.mean(-1, keepdims=True)
    fg = (fg - gray) * fsat[:, None, None, None, None] + gray
    fg = fg * fval[:, None, None, None, None]
    # salt & pepper (per-frame independent noise mask)
    r = jax.random.uniform(ks[9], (G, n_obs, H, W))[..., None]
    half = (spf[:, None, None, None] / 2.0)[..., None]
    fg = jnp.where(r < half, 0.0, fg)
    fg = jnp.where(r > 1.0 - half, 255.0, fg)
    fg = jnp.clip(fg, 0, 255)
    return fg.reshape(B, nc, n_obs, H, W, 3).transpose(0, 2, 1, 3, 4, 5)
