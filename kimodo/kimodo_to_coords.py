#!/usr/bin/env python3
"""
Kimodo SOMA npz -> pipeline coordinate CSV adapter.

Takes Kimodo's generated `posed_joints` [T, J, 3] (SOMASkeleton30, world
frame, 30 fps) and writes the same CSV format the GVHMR adapter produces
(pipeline stages D-F consume it): virtual front camera coords (x right,
y down, z depth away from camera), 60 fps, arm joints + synthesized hand
MCP points for wrist orientation.

Usage (any env with numpy):
  python kimodo_to_coords.py --npz out.npz \
      --output ../video/kimodo_parapara_gvhmr_coordinates.txt
"""
import argparse
import sys

import numpy as np

sys.path.insert(0, "/home/shw/pinocchio/kimodo/kimodo")
from kimodo.skeleton.definitions import (SOMASkeleton30,  # noqa: E402
                                         SOMASkeleton77)

SKELS = {len(s.bone_order_names_with_parents): s
         for s in (SOMASkeleton30, SOMASkeleton77)}
J = None  # bound in main() once the npz joint count is known

BODY_MAP = {
    "LEFT_SHOULDER": "LeftArm", "RIGHT_SHOULDER": "RightArm",
    "LEFT_ELBOW": "LeftForeArm", "RIGHT_ELBOW": "RightForeArm",
    "LEFT_WRIST": "LeftHand", "RIGHT_WRIST": "RightHand",
}


def world_to_cam(P):
    """Fixed virtual front camera, matching the GVHMR SMPL-X in-camera
    convention exactly (OpenCV: +x image-right, +y image-down, +z depth
    away from camera). Verified against known-good GVHMR output: the
    dancer's LEFT side must map to +x (a normal, non-mirrored front view;
    person-left appears on image-right)."""
    hips = P[:, J["Hips"]]
    chest = P[:, J["Chest"]]
    ls, rs = P[:, J["LeftArm"]], P[:, J["RightArm"]]
    up = np.mean(chest - hips, axis=0)               # dancer up (+Y world)
    up /= np.linalg.norm(up) + 1e-9
    left = np.mean(ls - rs, axis=0)                  # dancer's LEFT direction
    left -= up * (left @ up)                         # orthogonalize to up
    left /= np.linalg.norm(left) + 1e-9
    x_cam = left                                     # image-right = person-left
    y_cam = -up                                      # image-down
    z_cam = np.cross(x_cam, y_cam)                   # right-handed -> depth
    z_cam /= np.linalg.norm(z_cam) + 1e-9
    R = np.stack([x_cam, y_cam, z_cam])              # rows
    center = np.mean(0.5 * (ls + rs), axis=0)
    Pc = (P - center) @ R.T
    Pc[:, :, 2] += 2.6                               # place ~2.6 m in front
    return Pc


def hand_points(P, side):
    """WRIST + finger MCPs; real joints on SOMA77, synthesized on SOMA30.

    SOMA knuckles sit only ~2-3 cm from the hand root, below the retargeter's
    4 cm hand-length gate (which would freeze the wrist joints). Extend each
    knuckle radially from the wrist to an anatomical ~9 cm while preserving
    the palm geometry (so pointing direction and palm normal are unchanged)."""
    w = P[:, J[f"{side}Hand"]]
    if f"{side}HandIndex1" in J:
        idx = P[:, J[f"{side}HandIndex1"]]
        mid = P[:, J[f"{side}HandMiddle1"]]
        pky = P[:, J[f"{side}HandPinky1"]]
        d = np.linalg.norm(mid - w, axis=1, keepdims=True) + 1e-9
        k = 0.09 / d                                  # scale mid-knuckle to 9cm
        return {"WRIST": w,
                "INDEX_MCP": w + (idx - w) * k,
                "MIDDLE_MCP": w + (mid - w) * k,
                "PINKY_MCP": w + (pky - w) * k}
    mid = P[:, J[f"{side}HandMiddleEnd"]]
    th = P[:, J[f"{side}HandThumbEnd"]]
    dm = mid - w
    dm /= np.linalg.norm(dm, axis=1, keepdims=True) + 1e-9
    dt = th - w
    dt -= dm * np.sum(dt * dm, axis=1, keepdims=True)
    dt /= np.linalg.norm(dt, axis=1, keepdims=True) + 1e-9   # thumb side
    base = w + 0.45 * (mid - w)
    return {"WRIST": w, "INDEX_MCP": base + 0.020 * dt,
            "MIDDLE_MCP": base, "PINKY_MCP": base - 0.022 * dt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    d = np.load(args.npz, allow_pickle=True)
    P = d["posed_joints"]                            # [T, J, 3] world, 30fps
    global J
    skel = SKELS.get(P.shape[1])
    assert skel is not None, f"unknown SOMA joint count {P.shape[1]}"
    J = {name: i for i, (name, _) in
         enumerate(skel.bone_order_names_with_parents)}
    Pc = world_to_cam(P)

    # 30 -> 60 fps linear upsample (retiming assumes FPS=60)
    T = Pc.shape[0]
    t60 = np.arange(2 * T - 1) / 2.0
    Pu = np.empty((len(t60), Pc.shape[1], 3))
    for j in range(Pc.shape[1]):
        for c in range(3):
            Pu[:, j, c] = np.interp(t60, np.arange(T), Pc[:, j, c])

    rows = {}
    for out, soma in BODY_MAP.items():
        rows[out] = Pu[:, J[soma]]
    for side_o, side_s in (("LEFT", "Left"), ("RIGHT", "Right")):
        for suffix, arr in hand_points(Pu, side_s).items():
            rows[f"{side_o}_HAND_{suffix}"] = arr

    with open(args.output, "w") as f:
        f.write("# FPS: 60.00\n")
        f.write("Frame,Joint,X_2D,Y_2D,Z_2D,Visibility,X_World,Y_World,Z_World\n")
        for i in range(len(t60)):
            for name, arr in rows.items():
                x, y, z = arr[i]
                u = 0.5 + 0.9 * x / max(z, 0.3)      # nominal pinhole
                v = 0.5 + 0.9 * y / max(z, 0.3)
                f.write(f"{i},{name},{u:.4f},{v:.4f},0.0000,1.0000,"
                        f"{x:.4f},{y:.4f},{z:.4f}\n")
    print(f"wrote {args.output}: {len(t60)} frames, {len(rows)} joints")


if __name__ == "__main__":
    main()
