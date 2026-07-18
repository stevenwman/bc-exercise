"""Stage 2: render probe npz -> side-by-side mp4 (video | action-spread plot).

Runs in the TRAINING env (has av + matplotlib):
    uv run python -m fmpolicy.probes.spread_video <ckpt>/probe_seed26_<stamp>.npz
"""
import argparse
from pathlib import Path

import av
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("npz", type=Path)
    p.add_argument("--fps", type=int, default=30)
    args = p.parse_args()

    d = np.load(args.npz)
    frames, std_all, std_xyz = d["frames"], d["std_all"], d["std_xyz"]
    T, Hv, Wv, _ = frames.shape
    ymax = max(std_all.max(), std_xyz.max()) * 1.1

    out_path = args.npz.with_suffix(".mp4")
    container = av.open(str(out_path), "w")
    stream = container.add_stream("h264", rate=args.fps)
    stream.width, stream.height = Wv * 2, Hv
    stream.pix_fmt = "yuv420p"

    fig, ax = plt.subplots(figsize=(Wv / 100, Hv / 100), dpi=100)
    t_axis = np.arange(T)
    for t in range(T):
        ax.clear()
        ax.plot(t_axis, std_all, lw=1, label="std all dims")
        ax.plot(t_axis, std_xyz, lw=1, label="std tcp xyz")
        ax.axvline(t, color="red", lw=1)
        ax.set_ylim(0, ymax); ax.set_xlim(0, T)
        ax.set_xlabel("env step"); ax.set_ylabel("sample std (normalized units)")
        ax.legend(loc="upper right", fontsize=7)
        ax.set_title(f"step {t}  ({'success' if d['success'] else 'failure'})", fontsize=9)
        fig.canvas.draw()
        plot_img = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        if plot_img.shape[:2] != (Hv, Wv):
            from PIL import Image
            plot_img = np.asarray(Image.fromarray(plot_img).resize((Wv, Hv)))
        combo = np.concatenate([frames[t], plot_img], axis=1)
        vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(combo), format="rgb24")
        for pkt in stream.encode(vf):
            container.mux(pkt)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()
    plt.close(fig)
    print(f"wrote {out_path}  ({T} frames)")


if __name__ == "__main__":
    main()
