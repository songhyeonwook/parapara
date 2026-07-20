#!/usr/bin/env python3
"""Render ACTUAL arm joint placement (shoulder->elbow->wrist->hand) for the
Kimodo human target vs the robot's FK result, at the worst-error frames, so
the specific defect (elbow bending backward, wrong upper-arm roll, over-top
shoulder, wrist gimbal) is visible. Run in `wbc`."""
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

COORDS = sys.argv[1]
TRAJ = sys.argv[2]

coords = read_skeleton_coordinates(COORDS)
frames = sorted(coords.keys())
body = ["LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_ELBOW", "RIGHT_ELBOW",
        "LEFT_WRIST", "RIGHT_WRIST"]
sc = preprocess_coordinates(coords, frames, body, fc=1.8, max_step=0.25)
n = len(frames)

cfg = RobotConfig.get("v1")
model = cfg.model
data = model.createData()
traj = np.array(json.load(open(TRAJ))["keyframes"])
jid = {s: [model.getJointId(f"openarm_{s}_joint{k}") for k in range(1, 8)]
       for s in ("left", "right")}
fjid = {s: model.getJointId(f"openarm_{s}_finger_joint1") for s in ("left", "right")}


def human_arm_pts(i, side):
    sh = mp2rob(sc[f"{side}_SHOULDER"][i])
    el = mp2rob(sc[f"{side}_ELBOW"][i])
    wr = mp2rob(sc[f"{side}_WRIST"][i])
    return np.array([sh, el, wr]) - sh    # shoulder at origin


def robot_arm_pts(qrow, side):
    q = np.array(qrow, float)
    pin.forwardKinematics(model, data, q)
    J = jid[side]
    sh = data.oMi[J[1]].translation
    el = data.oMi[J[3]].translation
    wr = data.oMi[J[5]].translation
    hd = data.oMi[fjid[side]].translation
    return np.array([sh, el, wr, hd]) - sh


# worst forearm-error frames
def fore_err(i):
    e = 0
    for side, S in (("left", "LEFT"), ("right", "RIGHT")):
        h = human_arm_pts(i, S)
        hf = h[2] - h[1]
        hf /= np.linalg.norm(hf) + 1e-9
        r = robot_arm_pts(traj[i], side)
        rf = r[2] - r[1]
        rf /= np.linalg.norm(rf) + 1e-9
        e = max(e, np.degrees(np.arccos(np.clip(hf @ rf, -1, 1))))
    return e


T = min(n, len(traj))
errs = np.array([fore_err(i) for i in range(0, T, 3)])
worst = (np.argsort(errs)[::-1][:6] * 3)
worst = sorted(worst.tolist())

fig, axes = plt.subplots(2, 6, figsize=(21, 7.5))
# scale human to robot arm length for overlay
for c, k in enumerate(worst):
    for r, (a, b, vname) in enumerate([(1, 2, "front y-z"), (1, 0, "top y-x")]):
        ax = axes[r, c]
        for side, col in (("left", "tab:blue"), ("right", "tab:red")):
            S = "LEFT" if side == "left" else "RIGHT"
            h = human_arm_pts(k, S)
            hl = np.linalg.norm(h[1]) + np.linalg.norm(h[2] - h[1])
            rb = robot_arm_pts(traj[k], side)
            rl = np.linalg.norm(rb[1]) + np.linalg.norm(rb[2] - rb[1])
            h = h * (rl / max(hl, 1e-9))     # match robot arm length
            ax.plot(h[:, a], h[:, b], "-o", color=col, lw=2.5, ms=6,
                    label=f"{side} human" if c == 0 and r == 0 else None)
            ax.plot(rb[:, a], rb[:, b], "--s", color=col, lw=1.8, ms=4,
                    alpha=0.75,
                    label=f"{side} robot" if c == 0 and r == 0 else None)
        ax.set_title(f"{vname}  frame {k}" if r == 0 else f"{vname}",
                     fontsize=8)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.axhline(0, color="k", lw=0.4)
        ax.axvline(0, color="k", lw=0.4)
        if c == 0 and r == 0:
            ax.legend(fontsize=7)
fig.suptitle(f"Actual arm placement — human (solid) vs robot FK (dashed), "
             f"worst forearm frames — {COORDS.split('/')[-1]}", fontsize=11)
fig.tight_layout()
out = "/home/shw/pinocchio/kimodo/diag_pose.png"
fig.savefig(out, dpi=110)
print("saved", out, "| worst frames", worst,
      "| errs", errs[np.argsort(errs)[::-1][:6]].round(0))
