#!/usr/bin/env python3
"""
Render a saved joint trajectory as an offscreen video of the OpenArm v1
performing it (no RViz / no display needed). PyBullet DIRECT + TinyRenderer
-> frames -> mp4. Run in the `wbc` env.

  python render_dance_video.py --traj output/parapara3_norm_trajectory.json \
      --out report/videos/parapara3_gvhmr_robot.mp4
"""
import argparse
import os

import numpy as np
import pybullet as p
import pybullet_data
import pinocchio as pin
import imageio_ffmpeg

URDF = "/home/shw/pinocchio/openarm_description/assets/robot/openarm_v1.0/urdf/example/v1.urdf"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--stride", type=int, default=2, help="use every k-th frame")
    ap.add_argument("--w", type=int, default=960)
    ap.add_argument("--h", type=int, default=720)
    ap.add_argument("--max-frames", type=int, default=0, help="0 = all")
    args = ap.parse_args()

    args.out = os.path.abspath(args.out)     # keep valid across the chdir below
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    import json
    d = json.load(open(os.path.abspath(args.traj)))
    Q = np.array(d["keyframes"])
    idx = list(range(0, len(Q), args.stride))
    if args.max_frames:
        idx = idx[:args.max_frames]

    p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.loadURDF("plane.urdf")
    os.chdir(os.path.dirname(URDF))          # help relative mesh paths resolve
    robot = p.loadURDF(URDF, basePosition=[0, 0, 0], useFixedBase=True)

    model = pin.buildModelFromUrdf(URDF)
    pb_idx, tr_idx = [], []
    names = {p.getJointInfo(robot, j)[1].decode(): j
             for j in range(p.getNumJoints(robot))}
    for pin_i in range(1, model.njoints):
        nm = model.names[pin_i]
        if nm in names:
            pb_idx.append(names[nm])
            tr_idx.append(pin_i - 1)

    view = p.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=[0.15, 0.0, 0.55], distance=1.7,
        yaw=48, pitch=-12, roll=0, upAxisIndex=2)
    proj = p.computeProjectionMatrixFOV(
        fov=42, aspect=args.w / args.h, nearVal=0.1, farVal=5.0)

    writer = imageio_ffmpeg.write_frames(
        args.out, (args.w, args.h), fps=args.fps, quality=7)
    writer.send(None)
    for n, i in enumerate(idx):
        q = Q[i]
        for pbj, trj in zip(pb_idx, tr_idx):
            p.resetJointState(robot, pbj, float(q[trj]))
        img = p.getCameraImage(
            args.w, args.h, view, proj,
            renderer=p.ER_TINY_RENDERER,
            flags=p.ER_NO_SEGMENTATION_MASK)[2]
        rgb = np.reshape(img, (args.h, args.w, 4))[:, :, :3].astype(np.uint8)
        writer.send(np.ascontiguousarray(rgb))
        if n % 200 == 0:
            print(f"  render {n}/{len(idx)}")
    writer.close()
    p.disconnect()
    print(f"saved -> {args.out}  ({len(idx)} frames, {args.fps} fps, "
          f"{len(idx) / args.fps:.1f}s)")


if __name__ == "__main__":
    main()
