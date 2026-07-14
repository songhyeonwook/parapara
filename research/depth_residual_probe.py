#!/usr/bin/env python3
"""
Step-1 probe: HMR joint depth vs Depth-Anything-V2 metric monodepth.
=====================================================================
Runs Depth-Anything-V2 (metric, indoor) on the normalized dance video,
samples depth at the GVHMR-projected joint pixels, aligns globally on
the shoulders (scale+shift), and reports per-joint residuals + the most
ambiguous time segments. Run inside the `gvhmr` conda env.

Output: research/depth_residuals_<stem>.npz + printed report.
"""
import argparse

import cv2
import numpy as np
import torch

JOINTS = ["LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_ELBOW", "RIGHT_ELBOW",
          "LEFT_WRIST", "RIGHT_WRIST"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="/home/shw/pinocchio/video/parapara3_norm.mp4")
    ap.add_argument("--coords", default="/home/shw/pinocchio/video/parapara3_norm_gvhmr_coordinates.txt")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--model", default="depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf")
    args = ap.parse_args()

    # --- load CSV: 2D pixels + HMR incam depth (z, meters) ---
    uv = {j: [] for j in JOINTS}
    zh = {j: [] for j in JOINTS}
    with open(args.coords) as f:
        for line in f.readlines()[2:]:
            p = line.strip().split(",")
            if p[1] in uv:
                uv[p[1]].append((float(p[2]), float(p[3])))
                zh[p[1]].append(float(p[8]))
    for j in JOINTS:
        uv[j] = np.array(uv[j])
        zh[j] = np.array(zh[j])
    F = len(uv[JOINTS[0]])

    # --- monodepth ---
    from transformers import pipeline
    pipe = pipeline("depth-estimation", model=args.model, device=0)
    cap = cv2.VideoCapture(args.video)
    W = int(cap.get(3))
    H = int(cap.get(4))
    frames_idx = list(range(0, F, args.stride))
    zd = {j: np.full(len(frames_idx), np.nan) for j in JOINTS}
    from PIL import Image
    for n, i in enumerate(frames_idx):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, fr = cap.read()
        if not ok:
            break
        depth = np.array(pipe(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
                         ["predicted_depth"])
        if depth.shape != (H, W):
            depth = cv2.resize(depth, (W, H))
        for j in JOINTS:
            x = int(np.clip(uv[j][i][0] * W, 1, W - 2))
            y = int(np.clip(uv[j][i][1] * H, 1, H - 2))
            zd[j][n] = float(np.median(depth[y - 1:y + 2, x - 1:x + 2]))
        if n % 100 == 0:
            print(f"  depth {n}/{len(frames_idx)}")
    cap.release()

    # --- align monodepth to HMR on shoulders (global scale+shift) ---
    sh_d = np.concatenate([zd["LEFT_SHOULDER"], zd["RIGHT_SHOULDER"]])
    sh_h = np.concatenate([zh["LEFT_SHOULDER"][frames_idx], zh["RIGHT_SHOULDER"][frames_idx]])
    m = np.isfinite(sh_d)
    A = np.vstack([sh_d[m], np.ones(m.sum())]).T
    scale, shift = np.linalg.lstsq(A, sh_h[m], rcond=None)[0]
    print(f"\nalignment (shoulders): monodepth*{scale:.3f}+{shift:.3f} -> HMR meters")

    # --- residuals ---
    print(f"{'joint':15s} {'|resid| mean':>12s} {'p90':>7s}  corr(rel-depth)")
    res_all = {}
    for j in JOINTS:
        d = zd[j] * scale + shift
        h = zh[j][frames_idx]
        r = d - h
        res_all[j] = r
        # relative-to-shoulder-center depth correlation (ordinal agreement)
        cs = 0.5 * (zh["LEFT_SHOULDER"][frames_idx] + zh["RIGHT_SHOULDER"][frames_idx])
        csd = 0.5 * (zd["LEFT_SHOULDER"] + zd["RIGHT_SHOULDER"]) * scale + shift
        rel_h = h - cs
        rel_d = d - csd
        mm = np.isfinite(r)
        c = np.corrcoef(rel_h[mm], rel_d[mm])[0, 1]
        print(f"{j:15s} {np.nanmean(np.abs(r))*100:10.1f}cm {np.nanpercentile(np.abs(r),90)*100:6.1f}cm   {c:+.2f}")

    # --- most ambiguous segments (wrist residual, 1s windows) ---
    wr = np.nanmax(np.abs(np.vstack([res_all["LEFT_WRIST"], res_all["RIGHT_WRIST"]])), axis=0)
    win = int(30 / args.stride * args.stride)  # ~1s of sampled frames
    step_s = 30 // args.stride
    print("\nworst 1s windows (max wrist |resid|):")
    scores = []
    for a in range(0, len(wr) - step_s, step_s):
        scores.append((np.nanmean(wr[a:a + step_s]), frames_idx[a] / 60.0))
    for sc, t in sorted(scores, reverse=True)[:5]:
        print(f"  t={t:5.1f}s  mean wrist resid {sc*100:.1f}cm")

    np.savez("/home/shw/pinocchio/research/depth_residuals_parapara3.npz",
             frames_idx=frames_idx, scale=scale, shift=shift,
             **{f"zd_{j}": zd[j] for j in JOINTS},
             **{f"zh_{j}": zh[j] for j in JOINTS})
    print("\nsaved -> research/depth_residuals_parapara3.npz")


if __name__ == "__main__":
    main()
