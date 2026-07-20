#!/usr/bin/env python3
"""Overlay the Kimodo human arm pose (target) against the robot's achieved
FK arm pose (result), per keyframe, to localize where retargeting breaks.
Both are drawn from a common shoulder origin as unit-ish arm segments in
the robot base frame (x fwd, y left, z up). Run in `wbc`."""
import json
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/shw/pinocchio/dance")
import pinocchio as pin
from retarget_dance import read_skeleton_coordinates, preprocess_coordinates
from retarget_dance_v2 import mp2rob
from generic_ik import RobotConfig

COORDS = sys.argv[1] if len(sys.argv) > 1 else \
    "/home/shw/pinocchio/video/kimodo_parapara02_gvhmr_coordinates.txt"
TRAJ = sys.argv[2] if len(sys.argv) > 2 else \
    "/home/shw/pinocchio/output/kimodo_parapara02_trajectory.json"

# --- human target arm directions (robot frame) ---
coords = read_skeleton_coordinates(COORDS)
frames = sorted(coords.keys())
body = ["LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_ELBOW", "RIGHT_ELBOW",
        "LEFT_WRIST", "RIGHT_WRIST"]
sc = preprocess_coordinates(coords, frames, body, fc=1.8, max_step=0.25)
n = len(frames)


def human_arm(i, side):
    sh = mp2rob(sc[f"{side}_SHOULDER"][i])
    el = mp2rob(sc[f"{side}_ELBOW"][i])
    wr = mp2rob(sc[f"{side}_WRIST"][i])
    u = (el - sh); u /= np.linalg.norm(u) + 1e-9
    f = (wr - el); f /= np.linalg.norm(f) + 1e-9
    return u, u + 0.9 * f   # elbow at u, wrist at u+f


# --- robot achieved arm directions (FK) ---
cfg = RobotConfig.get("v1")
model = cfg.model
data = model.createData()
traj = np.array(json.load(open(TRAJ))["keyframes"])
# map robot trajectory columns -> model q (traj is in model joint order)
jid = {s: [model.getJointId(f"openarm_{s}_joint{k}") for k in range(1, 8)]
       for s in ("left", "right")}


def robot_arm(qrow, side):
    q = np.array(qrow, float)
    pin.forwardKinematics(model, data, q)
    J = jid[side]
    p2 = data.oMi[J[1]].translation
    p4 = data.oMi[J[3]].translation
    p6 = data.oMi[J[5]].translation
    u = (p4 - p2); u /= np.linalg.norm(u) + 1e-9
    f = (p6 - p4); f /= np.linalg.norm(f) + 1e-9
    return u, u + 0.9 * f


# match trajectory length to coords by resampling indices
T = len(traj)
ks = np.linspace(0, min(n, T) - 1, 6).astype(int)
fig, axes = plt.subplots(2, 6, figsize=(20, 7))
views = [("front (y-left, z-up)", 1, 2), ("top (y-left, x-fwd)", 1, 0)]
for r, (vname, a, b) in enumerate(views):
    for c, k in enumerate(ks):
        ax = axes[r, c]
        for side, col in (("left", "tab:blue"), ("right", "tab:red")):
            hu, hw = human_arm(k, "LEFT" if side == "left" else "RIGHT")
            ru, rw = robot_arm(traj[k], side)
            # human = solid, robot = dashed
            ax.plot([0, hu[a], hw[a]], [0, hu[b], hw[b]], "-o", color=col,
                    lw=2, ms=4, label=f"{side} human" if c == 0 else None)
            ax.plot([0, ru[a], rw[a]], [0, ru[b], rw[b]], "--s", color=col,
                    lw=1.5, ms=3, alpha=0.7,
                    label=f"{side} robot" if c == 0 else None)
        ax.set_title(f"{vname}\nframe {k}" if r == 0 else f"frame {k}",
                     fontsize=8)
        ax.set_xlim(-1.6, 1.6)
        ax.set_ylim(-1.6, 1.6)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.axhline(0, color="k", lw=0.5)
        ax.axvline(0, color="k", lw=0.5)
        if c == 0:
            ax.legend(fontsize=6, loc="upper left")
fig.suptitle("Human target (solid) vs Robot FK (dashed) arm directions "
             f"— {COORDS.split('/')[-1]}", fontsize=11)
fig.tight_layout()
out = "/home/shw/pinocchio/kimodo/diag_compare.png"
fig.savefig(out, dpi=110)
print("saved", out)

# quantitative arm-direction error
errs_u, errs_f = [], []
for k in range(min(n, T)):
    for side in ("left", "right"):
        hu, hw = human_arm(k, "LEFT" if side == "left" else "RIGHT")
        ru, rw = robot_arm(traj[k], side)
        hf = (hw - hu); hf /= np.linalg.norm(hf) + 1e-9
        rf = (rw - ru); rf /= np.linalg.norm(rf) + 1e-9
        errs_u.append(np.degrees(np.arccos(np.clip(hu @ ru, -1, 1))))
        errs_f.append(np.degrees(np.arccos(np.clip(hf @ rf, -1, 1))))
print(f"upper-arm dir error: mean {np.mean(errs_u):.1f} p95 "
      f"{np.percentile(errs_u, 95):.1f} deg")
print(f"forearm  dir error: mean {np.mean(errs_f):.1f} p95 "
      f"{np.percentile(errs_f, 95):.1f} deg")
