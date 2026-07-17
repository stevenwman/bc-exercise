"""Merge two or more vision caches (same task family, same res/cameras/dims)
into one, for combined-data training.

    uv run python -m fmpolicy.merge_caches OUT SRC1 SRC2 [...]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import zarr


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("dst", type=Path)
    p.add_argument("srcs", type=Path, nargs="+")
    args = p.parse_args()

    zs = [zarr.open(str(s), mode="r") for s in args.srcs]
    ref = zs[0]
    for z in zs[1:]:
        if list(z.attrs["cameras"]) != list(ref.attrs["cameras"]):
            print(f"WARN: camera names differ (positional merge): "
                  f"{list(z.attrs['cameras'])} vs {list(ref.attrs['cameras'])}")
        assert len(z.attrs["cameras"]) == len(ref.attrs["cameras"]), "camera count mismatch"
        assert z.attrs.get("res", 96) == ref.attrs.get("res", 96), "res mismatch"
        assert z["state"].shape[1] == ref["state"].shape[1], "state dim mismatch"
        assert z["action"].shape[1] == ref["action"].shape[1], "action dim mismatch"

    imgs = np.concatenate([z["imgs"][:] for z in zs])
    state = np.concatenate([z["state"][:] for z in zs])
    action = np.concatenate([z["action"][:] for z in zs])
    ends_list, off = [], 0
    for z in zs:
        e = z["episode_ends"][:]
        ends_list.append(e + off)
        off += int(e[-1])
    ends = np.concatenate(ends_list)
    assert int(ends[-1]) == len(imgs)

    args.dst.mkdir(parents=True, exist_ok=True)
    out = zarr.open(str(args.dst), mode="w")
    out.attrs["task"] = ref.attrs["task"]
    out.attrs["cameras"] = list(ref.attrs["cameras"])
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
