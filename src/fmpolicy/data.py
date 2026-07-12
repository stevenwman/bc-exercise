"""Data loading for DexJoCo water_plant raw zarr -> training arrays.

Fill in the pseudo-steps. Run `python -m fmpolicy.data <dataset_root>` to
execute the self-test at the bottom.
"""

from pathlib import Path
import json

import numpy as np


def load_episodes(root: Path) -> list[dict]:
    """Read all episodes. Returns list of {"state": [T,38] f32, "action": [T,22] f32}."""
    import zarr  # lazy: sim-eval env has no (working) zarr and never loads episodes

    episodes = []
    for ep_dir in sorted(root.glob("water_plant_demo_*")):
        z = zarr.open(str(ep_dir / "replay.zarr"), mode="r")
        state = z["data/state"][:].squeeze(1).astype(np.float32)
        action = z["data/action_rotvec"][:].astype(np.float32)
        assert state.shape[0] == action.shape[0], ep_dir.name
        assert state.shape[1] == 38 and action.shape[1] == 22, ep_dir.name
        episodes.append({"state": state, "action": action})
    return episodes


def split_episodes(episodes: list, val_frac: float = 0.1, seed: int = 0) -> tuple[list, list]:
    """Disjoint train/val split by episode, seeded."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(episodes))
    n_val = max(1, int(len(episodes) * val_frac))
    val = [episodes[i] for i in perm[:n_val]]
    train = [episodes[i] for i in perm[n_val:]]
    return train, val


def compute_stats(episodes: list) -> dict:
    """Per-dim min/max over given (train!) episodes.

    Returns {"state": {"min": [38] f32, "max": [38] f32},
             "action": {"min": [22] f32, "max": [22] f32}}
    """
    # 1. concat all states -> [sum_T, 38]; all actions -> [sum_T, 22]
    # 2. min/max with axis=0
    states = np.concatenate([e["state"] for e in episodes])
    actions = np.concatenate([e["action"] for e in episodes])

    return {"state": {"min": states.min(0), "max": states.max(0)},
            "action": {"min": actions.min(0), "max": actions.max(0)}}


def save_stats(stats: dict, path: Path) -> None:
    serializable = {
        k: {kk: np.asarray(vv).tolist() for kk, vv in v.items()}
        for k, v in stats.items()
    }
    path.write_text(json.dumps(serializable, indent=2))


def load_stats(path: Path) -> dict:
    raw = json.loads(path.read_text())
    return {
        k: {kk: np.asarray(vv, dtype=np.float32) for kk, vv in v.items()}
        for k, v in raw.items()
    }


def normalize(x: np.ndarray, entry: dict) -> np.ndarray:
    """Map [min, max] -> [-1, 1] per dim. entry = stats["state"] or stats["action"].

    Zero-range dims (max - min < 1e-8): output 0 for that dim, no divide-by-zero.
    Broadcasting does the per-dim work: x is [..., D], min/max are [D].
    """
    # 1. rng = max - min; safe = np.where(rng < 1e-8, 1.0, rng)
    # 2. scale to [-1, 1]; then zero out degenerate dims (np.where again)
    rng = entry['max'] - entry['min']
    mid = (entry['max'] + entry['min']) / 2
    safe = np.where(rng < 1e-8, 1.0, rng)
    x_norm = 2*(x-mid)/safe
    x_norm = np.where(rng < 1e-8, 0, x_norm)
    return x_norm


def unnormalize(x: np.ndarray, entry: dict) -> np.ndarray:
    """Exact inverse of normalize (degenerate dims -> their min value)."""
    rng = entry['max'] - entry['min']
    mid = (entry['max'] + entry['min']) / 2
    x_unnorm = np.where(rng > 1e-8, x * rng / 2 + mid, entry['min'])
    return x_unnorm


def build_arrays(episodes: list, stats: dict, horizon: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Every frame becomes one training sample, normalized.

    Returns obs [N, 38], chunks [N, horizon, 22], N = sum of episode lengths.

    Chunk for frame t = actions[t : t+horizon] within the SAME episode;
    frames within `horizon` of episode end repeat the last action to fill.
    (Hint: build a [T, horizon] index matrix and clamp it — see cheatsheet
    "indexing" — instead of if/else per frame.)
    """
    # per episode:
    #   - normalize state and action with stats
    #   - index matrix from arange broadcasting, clamp to T-1
    #   - gather -> [T, horizon, 22]
    # concat across episodes at the end
    obs = []
    chunks = []
    for episode in episodes:
        states = normalize(episode["state"], stats["state"])
        actions = normalize(episode["action"], stats["action"])
        
        ep_len = states.shape[0]
        idxs = np.arange(horizon)[:,None] + np.arange(ep_len)[None,:]
        idxs = np.where(idxs > ep_len-1, ep_len-1, idxs)
        chunk = np.transpose(actions[idxs],(1,0,2))

        obs.append(states)
        chunks.append(chunk)

    return np.concatenate(obs), np.concatenate(chunks)


# ---------------------------------------------------------------- self-test

def _selftest(root: Path) -> None:
    eps = load_episodes(root)    
    assert len(eps) == 100, len(eps)

    train, val = split_episodes(eps, val_frac=0.1, seed=0)
    assert len(train) + len(val) == 100 and len(val) == 10
    overlap = {id(e) for e in train} & {id(e) for e in val}
    assert not overlap, "train/val overlap"

    stats = compute_stats(train)
    assert stats["state"]["min"].shape == (38,)
    assert stats["action"]["min"].shape == (22,)

    # roundtrip through save/load + normalize/unnormalize
    save_stats(stats, Path("/tmp/fmpolicy_stats_test.json"))
    stats2 = load_stats(Path("/tmp/fmpolicy_stats_test.json"))
    x = train[0]["action"]
    rt = unnormalize(normalize(x, stats2["action"]), stats2["action"])
    assert np.allclose(rt, x, atol=1e-5), np.abs(rt - x).max()

    obs, chunks = build_arrays(train, stats, horizon=4)
    N = sum(e["state"].shape[0] for e in train)
    assert obs.shape == (N, 38) and chunks.shape == (N, 4, 22), (obs.shape, chunks.shape)
    assert not np.isnan(obs).any() and not np.isnan(chunks).any()
    assert obs.min() >= -1.001 and obs.max() <= 1.001

    # episode-end padding: last frame of first episode -> 4 identical rows
    T0 = train[0]["state"].shape[0]
    last = chunks[T0 - 1]
    assert np.allclose(last, last[0:1]), "end-of-episode chunk should repeat last action"

    print(f"OK: {len(train)} train / {len(val)} val eps, {N} samples")


if __name__ == "__main__":
    import sys
    _selftest(Path(sys.argv[1]))
