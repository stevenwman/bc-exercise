"""One-time cache: LeRobot v3 dataset -> flat zarr arrays for vision training.

    uv run python -m fmpolicy.cache_vision \
        datasets/dexjoco_lerobot_datasets/water_plant datasets/cache/water_plant_96

Output zarr layout (per-FRAME storage; obs windows/chunks are assembled by the
Dataset at sample time, so horizon/n_obs stay training-time knobs):

    imgs    [N, n_cams=2, 96, 96, 3] uint8   cams ordered (front, wrist)
    state   [N, 23]  float32                 proprio (LeRobot obs.state)
    action  [N, 22]  float32                 rotvec layout
    episode_ends [E] int64                   cumulative frame counts

Conventions: 96px, uint8, NO /255 here (model owns it, see vision.py).
Streaming decode: one pass per video file, resize per frame, never holds a
full-resolution video in memory.
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import zarr

from fmpolicy.contracts import positive_int, validate_episode_ends
from fmpolicy.runtime.preprocessing import resize_rgb

RES = 96   # default; override with --res


def detect_cameras(root: Path) -> list[str]:
    """Camera feature names from info.json, in file order (order defines the
    channel layout of the cache and therefore of the trained model — it is
    recorded in zarr attrs and must be reproduced at eval)."""
    import json
    info = json.loads((root / "meta/info.json").read_text())
    return [k for k, v in info["features"].items() if v["dtype"] == "video"]


def load_meta(root: Path):
    files = sorted((root / "meta/episodes").rglob("*.parquet"))
    tables = [pq.read_table(f).to_pandas() for f in files]
    import pandas as pd
    eps = pd.concat(tables).sort_values("episode_index").reset_index(drop=True)
    return eps


def decode_camera(root: Path, eps, cam: str, n_frames: int, res: int = RES) -> np.ndarray:
    """Decode all episodes for one camera -> [N, 96, 96, 3] uint8, frame order
    matching the concatenated data rows."""
    out = np.zeros((n_frames, res, res, 3), dtype=np.uint8)

    # group episodes by (chunk, file) so each mp4 is opened exactly once
    by_file = defaultdict(list)
    for _, row in eps.iterrows():
        key = (int(row[f"videos/{cam}/chunk_index"]), int(row[f"videos/{cam}/file_index"]))
        by_file[key].append(row)

    for (chunk, fidx), rows in sorted(by_file.items()):
        path = root / "videos" / cam / f"chunk-{chunk:03d}" / f"file-{fidx:03d}.mp4"
        # sort episodes by their window start so one sequential pass covers all
        rows = sorted(rows, key=lambda r: float(r[f"videos/{cam}/from_timestamp"]))
        windows = [(float(r[f"videos/{cam}/from_timestamp"]),
                    float(r[f"videos/{cam}/to_timestamp"]),
                    int(r["dataset_from_index"]), int(r["dataset_to_index"])) for r in rows]

        wi = 0                       # current episode window
        filled = 0                   # frames filled within current window
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            for frame in container.decode(stream):
                ts = float(frame.pts * stream.time_base)
                # advance past windows we've completed
                while wi < len(windows) and ts >= windows[wi][1] - 1e-6:
                    expected = windows[wi][3] - windows[wi][2]
                    if filled != expected:
                        raise RuntimeError(
                            f"{cam} {path.name} ep-window {wi}: {filled} != {expected}"
                        )
                    wi += 1
                    filled = 0
                if wi >= len(windows):
                    break
                lo, hi, i0, i1 = windows[wi]
                if ts < lo - 1e-6:
                    continue          # inter-episode gap frame (shouldn't exist, but safe)
                img = resize_rgb(frame.to_rgb().to_ndarray(), res)
                out[i0 + filled] = img
                filled += 1
            # final window closes at EOF
            if wi < len(windows):
                expected = windows[wi][3] - windows[wi][2]
                if filled != expected:
                    raise RuntimeError(
                        f"{cam} {path.name} last window: {filled} != {expected}"
                    )
                wi += 1
        if wi != len(windows):
            raise RuntimeError(f"{cam} {path.name}: {wi}/{len(windows)} windows done")
        print(f"  {cam} {path.name}: {len(windows)} episodes decoded")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path, help="LeRobot dataset root (contains data/ meta/ videos/)")
    p.add_argument("dst", type=Path, help="output zarr directory")
    p.add_argument("--res", type=positive_int, default=RES)
    p.add_argument("--overwrite", action="store_true",
                   help="replace an existing destination cache")
    args = p.parse_args()

    if args.dst.exists() and not args.overwrite:
        raise FileExistsError(
            f"destination already exists: {args.dst} (pass --overwrite to replace it)"
        )

    eps = load_meta(args.src)
    n_frames = int(eps["dataset_to_index"].max())
    cameras = detect_cameras(args.src)
    print(f"{len(eps)} episodes, {n_frames} frames, cameras: {cameras}")

    data_files = sorted((args.src / "data").rglob("*.parquet"))
    tbl = pq.read_table(data_files[0]) if len(data_files) == 1 else \
        pq.concat_tables([pq.read_table(f) for f in data_files])
    if tbl.num_rows != n_frames:
        raise ValueError(f"table has {tbl.num_rows} rows but metadata reports {n_frames} frames")
    state = np.stack(tbl["observation.state"].to_numpy(zero_copy_only=False)).astype(np.float32)
    action = np.stack(tbl["action"].to_numpy(zero_copy_only=False)).astype(np.float32)
    if state.shape[0] != n_frames or action.shape[0] != n_frames:
        raise ValueError(
            f"state/action row counts {state.shape[0]}/{action.shape[0]} "
            f"do not match {n_frames} frames"
        )
    print(f"state dim {state.shape[1]}, action dim {action.shape[1]}")

    imgs = np.zeros((n_frames, len(cameras), args.res, args.res, 3), dtype=np.uint8)
    for ci, cam in enumerate(cameras):
        imgs[:, ci] = decode_camera(args.src, eps, cam, n_frames, res=args.res)

    # cheap content sanity: frames must not be black/constant
    sample = imgs[:: max(1, n_frames // 100)]
    if sample.std() <= 10:
        raise RuntimeError(f"suspicious pixel std {sample.std():.2f} — decode broken?")

    args.dst.parent.mkdir(parents=True, exist_ok=True)
    z = zarr.open(str(args.dst), mode="w")
    z.attrs["task"] = args.src.name          # e.g. "fold_glasses" — flows into
    z.attrs["source"] = str(args.src)        # checkpoint config for eval routing
    z.attrs["cameras"] = cameras             # channel order of imgs axis 1
    z.attrs["res"] = args.res
    arrays = {
        "imgs": (imgs, (256, len(cameras), args.res, args.res, 3)),
        "state": (state, None),
        "action": (action, None),
        "episode_ends": (
            validate_episode_ends(
                eps["dataset_to_index"].to_numpy().astype(np.int64), n_frames
            ),
            None,
        ),
    }
    for name, (data, chunks) in arrays.items():
        a = z.create_array(name, shape=data.shape, dtype=data.dtype,
                           chunks=chunks or data.shape)
        a[:] = data
    print(f"wrote {args.dst}  imgs {imgs.shape} ({imgs.nbytes/1e9:.2f} GB) "
          f"pixel std {sample.std():.1f}")


if __name__ == "__main__":
    sys.exit(main())
