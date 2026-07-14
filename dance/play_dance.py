#!/usr/bin/env python3
"""
Play a retargeted dance trajectory JSON on the OpenArm v2.0 in PyBullet.

Usage:
    python3 play_dance.py                          # play latest trajectory, GUI, loop
    python3 play_dance.py --traj <path.json>       # play a specific trajectory
    python3 play_dance.py --headless --once        # smoke test without GUI
"""
import argparse
import json
import os
import sys
import time

import pinocchio as pin
import pybullet as p
import pybullet_data

URDF_PATH = "/home/shw/pinocchio/openarm_description/assets/robot/openarm_v2.0/urdf/example/v2.urdf"
DEFAULT_TRAJ = "/home/shw/pinocchio/output/gemini_retargeted_trajectory.json"


def main():
    parser = argparse.ArgumentParser(description="Play a dance trajectory on OpenArm in PyBullet")
    parser.add_argument("--traj", default=DEFAULT_TRAJ, help="Trajectory JSON (keyframes at 60 fps)")
    parser.add_argument("--headless", action="store_true", help="Run without GUI (DIRECT mode)")
    parser.add_argument("--once", action="store_true", help="Play once instead of looping")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier")
    args = parser.parse_args()

    if not os.path.exists(args.traj):
        print(f"Error: trajectory not found at {args.traj}")
        print("Run dance/run_pipeline.py (or dance/retarget_dance.py) first.")
        sys.exit(1)

    with open(args.traj) as f:
        dance = json.load(f)
    keyframes = dance["keyframes"]
    fps = 1.0 / dance.get("transition_time", 1.0 / 60.0)
    loop = dance.get("loop", True) and not args.once
    print(f"Loaded '{dance.get('dance_name', 'unnamed')}': {len(keyframes)} frames @ {fps:.0f} fps")

    physics_client = p.connect(p.DIRECT if args.headless else p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")
    robot_id = p.loadURDF(URDF_PATH, basePosition=[0, 0, 0], useFixedBase=True)

    # Map Pinocchio joint order (used in the trajectory) -> PyBullet joint indices
    model = pin.buildModelFromUrdf(URDF_PATH)
    pb_joint_indices = []
    traj_indices = []
    for pin_idx in range(1, model.njoints):
        name = model.names[pin_idx]
        for pb_idx in range(p.getNumJoints(robot_id)):
            if p.getJointInfo(robot_id, pb_idx)[1].decode("utf-8") == name:
                pb_joint_indices.append(pb_idx)
                traj_indices.append(pin_idx - 1)
                break

    p.resetDebugVisualizerCamera(
        cameraDistance=1.2, cameraYaw=60, cameraPitch=-20,
        cameraTargetPosition=[0.1, 0, 0.35],
    )

    dt = (1.0 / fps) / args.speed
    n_frames = len(keyframes)
    print(f"Playing ({'loop' if loop else 'once'})... Ctrl+C to stop.")
    try:
        while True:
            for i in range(n_frames):
                if not p.getConnectionInfo(physics_client)["isConnected"]:
                    return
                q = keyframes[i]
                p.setJointMotorControlArray(
                    bodyUniqueId=robot_id,
                    jointIndices=pb_joint_indices,
                    controlMode=p.POSITION_CONTROL,
                    targetPositions=[q[j] for j in traj_indices],
                    forces=[50.0] * len(pb_joint_indices),
                )
                p.stepSimulation()
                if not args.headless:
                    time.sleep(dt)
            if not loop:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if p.getConnectionInfo(physics_client)["isConnected"]:
            p.disconnect()
    print("Done.")


if __name__ == "__main__":
    main()
