"""Merge two or more vision caches (same task family, same res/cameras/dims)
into one, for combined-data training.

    uv run python -m fmpolicy.merge_caches OUT SRC1 SRC2 [...]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import zarr

from fmpolicy.contracts import camera_permutation, validate_episode_ends


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("dst", type=Path)
    p.add_argument("srcs", type=Path, nargs="+")
    p.add_argument("--overwrite", action="store_true",
                   help="replace an existing destination cache")
    args = p.parse_args()

    if args.dst.exists() and not args.overwrite:
        raise FileExistsError(
            f"destination already exists: {args.dst} (pass --overwrite to replace it)"
        )

    zs = [zarr.open(str(s), mode="r") for s in args.srcs]
    ref = zs[0]
    target_cameras = list(ref.attrs["cameras"])
    permutations = [camera_permutation(list(z.attrs["cameras"]), target_cameras) for z in zs]
    for z in zs[1:]:
        if z.attrs.get("res", 96) != ref.attrs.get("res", 96):
            raise ValueError("cache resolution mismatch")
        if z["state"].shape[1] != ref["state"].shape[1]:
            raise ValueError("cache state dimension mismatch")
        if z["action"].shape[1] != ref["action"].shape[1]:
            raise ValueError("cache action dimension mismatch")

    imgs = np.concatenate(
        [z["imgs"][:][:, permutation] for z, permutation in zip(zs, permutations)]
    )
    state = np.concatenate([z["state"][:] for z in zs])
    action = np.concatenate([z["action"][:] for z in zs])
    ends_list, off = [], 0
    for z in zs:
        e = validate_episode_ends(z["episode_ends"][:], len(z["imgs"]))
        ends_list.append(e + off)
        off += int(e[-1])
    ends = np.concatenate(ends_list)
    if int(ends[-1]) != len(imgs):
        raise RuntimeError("merged episode ends do not match the merged frame count")

    args.dst.parent.mkdir(parents=True, exist_ok=True)
    out = zarr.open(str(args.dst), mode="w")
    out.attrs["task"] = ref.attrs["task"]
    out.attrs["cameras"] = target_cameras
    out.attrs["res"] = int(ref.attrs.get("res", 96))
    out.attrs["sources"] = [str(s) for s in args.srcs]
    for name, data in [("imgs", imgs), ("state", state), ("action", action),
                       ("episode_ends", ends)]:
        chunks = (256, *imgs.shape[1:]) if name == "imgs" else data.shape
        a = out.create_array(name, shape=data.shape, dtype=data.dtype, chunks=chunks)
        a[:] = data
    print(f"merged {len(args.srcs)} caches -> {args.dst}: {len(ends)} episodes, "
          f"{len(imgs)} frames ({imgs.nbytes/1e9:.2f} GB)")


if __name__ == "__main__":
    sys.exit(main())
