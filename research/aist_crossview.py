#!/usr/bin/env python3
"""
Track-1 pilot: cross-view validation of monocular (GVHMR) arm estimates
using AIST++ multi-camera dance videos (annotations are gated, but the 9
genlocked camera views are public — a side view serves as pseudo-GT for
the axis that is DEPTH in the front view).

View-independent quantities compared per frame across views:
  - elbow flexion angle           angle(u, f)
  - torso-frame arm elevation     (angle above the horizontal, gravity ok
                                   because AIST cameras are level)
  - torso-frame arm azimuth       front/back component -> depth-driven
                                   for a frontal camera  (KEY metric)

Torso frame per view: x = shoulder line, z = image-up orthogonalized,
y = z cross x.
"""
import glob
import json

import numpy as np

VIEWS = sorted(glob.glob(
    "/home/shw/pinocchio/video/gBR_sBM_c0?_d04_mBR0_ch01_norm_gvhmr_coordinates.txt"))
JOINTS = ["LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_ELBOW", "RIGHT_ELBOW",
          "LEFT_WRIST", "RIGHT_WRIST"]


def load(path):
    d = {j: [] for j in JOINTS}
    uv = {j: [] for j in JOINTS}
    with open(path) as f:
        for line in f.readlines()[2:]:
            p = line.strip().split(",")
            if p[1] in d:
                d[p[1]].append((float(p[6]), float(p[7]), float(p[8])))
                uv[p[1]].append((float(p[2]), float(p[3])))
    return ({j: np.array(v) for j, v in d.items()},
            {j: np.array(v) for j, v in uv.items()})


def torso_metrics(P):
    """Per-frame elbow angles + torso-frame arm (elevation, azimuth)."""
    LS, RS = P["LEFT_SHOULDER"], P["RIGHT_SHOULDER"]
    n = len(LS)
    out = {}
    # torso frame (camera coords: x right, y down, z depth; image-up = -y)
    xt = RS - LS
    xt /= np.linalg.norm(xt, axis=1, keepdims=True) + 1e-9
    up = np.tile([0.0, -1.0, 0.0], (n, 1))
    zt = up - xt * np.sum(up * xt, axis=1, keepdims=True)
    zt /= np.linalg.norm(zt, axis=1, keepdims=True) + 1e-9
    yt = np.cross(zt, xt)
    for side in ("LEFT", "RIGHT"):
        u = P[f"{side}_ELBOW"] - P[f"{side}_SHOULDER"]
        f = P[f"{side}_WRIST"] - P[f"{side}_ELBOW"]
        u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-9
        f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-9
        out[f"{side}_elbow_deg"] = np.degrees(
            np.arccos(np.clip(np.sum(u * f, axis=1), -1, 1)))
        for tag, v in (("upper", u), ("fore", f)):
            vx = np.sum(v * xt, axis=1)
            vy = np.sum(v * yt, axis=1)   # forward/backward (torso frame)
            vz = np.sum(v * zt, axis=1)   # up/down
            out[f"{side}_{tag}_elev"] = np.degrees(np.arctan2(vz, np.hypot(vx, vy)))
            out[f"{side}_{tag}_azim"] = np.degrees(np.arctan2(vy, vx))
    return out


def main():
    data = {}
    width2d = {}
    n_min = 10 ** 9
    for path in VIEWS:
        cam = path.split("_")[2] if "gBR" not in path.split("_")[2] else None
        cam = [s for s in path.split("_") if s.startswith("c0")][0]
        P, uv = load(path)
        data[cam] = P
        width2d[cam] = float(np.mean(np.abs(
            uv["LEFT_SHOULDER"][:, 0] - uv["RIGHT_SHOULDER"][:, 0])))
        n_min = min(n_min, len(P["LEFT_SHOULDER"]))
    cams = sorted(data.keys())
    print("views:", cams, "| frames:", n_min)
    print("mean 2D shoulder width (view classification):",
          {c: round(width2d[c], 3) for c in cams})
    front = max(cams, key=lambda c: width2d[c])
    side = min(cams, key=lambda c: width2d[c])
    print(f"front-most: {front}, side-most: {side}\n")

    M = {c: torso_metrics({j: v[:n_min] for j, v in data[c].items()})
         for c in cams}

    def agree(c1, c2, key):
        a, b = M[c1][key], M[c2][key]
        d = np.abs((a - b + 180) % 360 - 180)
        return float(np.mean(d)), float(np.percentile(d, 90))

    report = {}
    print(f"cross-view disagreement, {front} (front) vs {side} (side):")
    for key in sorted(M[front].keys()):
        m, p90 = agree(front, side, key)
        report[key] = {"mean": round(m, 1), "p90": round(p90, 1)}
        print(f"  {key:18s} mean {m:5.1f} deg   p90 {p90:5.1f} deg")

    # sanity: two SIDE-ish/other views vs each other (noise floor)
    others = [c for c in cams if c not in (front, side)]
    if len(others) >= 2:
        print(f"\nnoise floor, {others[0]} vs {others[1]}:")
        for key in ("LEFT_elbow_deg", "LEFT_upper_azim", "RIGHT_upper_azim"):
            m, p90 = agree(others[0], others[1], key)
            print(f"  {key:18s} mean {m:5.1f} deg   p90 {p90:5.1f} deg")

    with open("/home/shw/pinocchio/research/aist_crossview_stats.json", "w") as f:
        json.dump({"front": front, "side": side, "frames": n_min,
                   "front_vs_side": report}, f, indent=1)
    print("\nsaved -> research/aist_crossview_stats.json")


if __name__ == "__main__":
    main()
