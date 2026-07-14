#!/usr/bin/env python3
"""
Offline Dance Motion Retargeting Pipeline
==========================================
Converts MediaPipe skeleton coordinates → smooth robot joint trajectory.

Pipeline stages:
  1. Load raw skeleton coordinates
  2. Despike: reject outlier coordinate jumps (max 1 cm/frame)  
  3. Butterworth low-pass filter on coordinates (zero-phase, fc=0.6 Hz)
  4. Compute Cartesian targets from filtered coordinates
  5. Solve WBC IK for all frames (high damping to prevent branch jumping)
  6. Butterworth low-pass filter on joint trajectory (zero-phase, fc=0.8 Hz)
  7. Enforce joint limits on the smoothed trajectory
  8. Save as gemini_retargeted_trajectory.json
  9. (Optional) Visualize in PyBullet GUI
"""
import os
import sys
import time
import json
import argparse
import numpy as np
import pinocchio as pin
from scipy.signal import butter, filtfilt


def read_skeleton_coordinates(file_path, use_2d=False, aspect=1.0):
    """
    Reads the skeleton coordinates from the text file and groups them by frame.

    use_2d=False: world landmark columns (metric, but MediaPipe world
        geometry is noisy — in-plane angles deviate ~9 deg median from the
        reliable 2D landmarks on small videos).
    use_2d=True: 2.5D from the image-space columns — x,y are the accurate
        2D landmarks (x scaled by the video aspect w/h so units match y),
        z is MediaPipe's image-space depth estimate (same scale as x).
        Same axis convention as world (x right, y down, z toward camera),
        so downstream direction math is unchanged.

    Returns:
        dict: {frame_idx: {joint_name: np.array([x, y, z])}}
    """
    frames_data = {}
    if not os.path.exists(file_path):
        print(f"Error: Coordinate log not found at {file_path}")
        sys.exit(1)

    with open(file_path, "r") as f:
        lines = f.readlines()

    for line in lines[1:]:
        parts = line.strip().split(",")
        if len(parts) < 9:
            continue
        try:
            frame = int(parts[0])
            joint = parts[1]
            if use_2d and not joint.endswith(("_MCP", "HAND_WRIST")):
                x_w = float(parts[2]) * aspect
                y_w = float(parts[3])
                z_w = float(parts[4]) * aspect
            else:
                # hand-model rows keep world coords (hand-centered metric):
                # their image-space z is per-hand relative and less useful.
                x_w = float(parts[6])
                y_w = float(parts[7])
                z_w = float(parts[8])

            if frame not in frames_data:
                frames_data[frame] = {}
            frames_data[frame][joint] = np.array([x_w, y_w, z_w])
        except ValueError:
            continue

    return frames_data


def preprocess_coordinates(coords_by_frame, frames, joint_names=None,
                           fc=0.6, max_step=0.01):
    """
    Stage 1-3: Despike + Butterworth low-pass filter on raw coordinates.
    Returns smoothed coordinate arrays indexed by joint name.
    """
    n_frames = len(frames)
    if joint_names is None:
        joint_names = ["LEFT_SHOULDER", "RIGHT_SHOULDER",
                       "LEFT_ELBOW", "RIGHT_ELBOW",
                       "LEFT_WRIST", "RIGHT_WRIST"]
    
    # Collect raw coordinates into arrays
    raw = {j: np.zeros((n_frames, 3)) for j in joint_names}
    for i, f in enumerate(frames):
        for j in joint_names:
            raw[j][i] = coords_by_frame[f][j]
    
    # Stage 2: Despike — clamp frame-to-frame change to 1.0 cm
    # This removes tracking glitches (up to 63 cm jumps in raw data)
    despiked = {j: np.zeros((n_frames, 3)) for j in joint_names}
    MAX_STEP_M = max_step
    for j in joint_names:
        despiked[j][0] = raw[j][0]
        for i in range(1, n_frames):
            diff = raw[j][i] - despiked[j][i-1]
            dist = np.linalg.norm(diff)
            if dist > MAX_STEP_M:
                despiked[j][i] = despiked[j][i-1] + (diff / dist) * MAX_STEP_M
            else:
                despiked[j][i] = raw[j][i]
    
    # Stage 3: Zero-phase Butterworth low-pass filter
    # filtfilt = forward + backward pass → zero phase lag, very smooth
    fs = 60.0  # sampling rate (frames per second)
    b, a = butter(2, fc / (0.5 * fs), btype='low')
    
    smooth = {}
    for j in joint_names:
        smooth[j] = np.zeros((n_frames, 3))
        for axis in range(3):
            smooth[j][:, axis] = filtfilt(b, a, despiked[j][:, axis])
    
    return smooth


def compute_cartesian_targets(smooth_coords, n_frames, L1, L2,
                               left_shoulder_base, right_shoulder_base):
    """
    Stage 4: Convert smoothed skeleton coordinates to robot-frame Cartesian targets.
    Returns arrays of shape (n_frames, 3) for each of 4 targets.
    """
    targets = {
        'l_elbow': np.zeros((n_frames, 3)),
        'l_wrist': np.zeros((n_frames, 3)),
        'r_elbow': np.zeros((n_frames, 3)),
        'r_wrist': np.zeros((n_frames, 3)),
    }
    
    for i in range(n_frames):
        sh_l = smooth_coords["LEFT_SHOULDER"][i]
        sh_r = smooth_coords["RIGHT_SHOULDER"][i]
        el_l = smooth_coords["LEFT_ELBOW"][i]
        el_r = smooth_coords["RIGHT_ELBOW"][i]
        wr_l = smooth_coords["LEFT_WRIST"][i]
        wr_r = smooth_coords["RIGHT_WRIST"][i]
        
        # Compute unit direction vectors for each limb segment
        rel_ub_l = el_l - sh_l  # upper arm left
        rel_fa_l = wr_l - el_l  # forearm left
        rel_ub_r = el_r - sh_r  # upper arm right
        rel_fa_r = wr_r - el_r  # forearm right
        
        d_ub_l = rel_ub_l / (np.linalg.norm(rel_ub_l) + 1e-6)
        d_fa_l = rel_fa_l / (np.linalg.norm(rel_fa_l) + 1e-6)
        d_ub_r = rel_ub_r / (np.linalg.norm(rel_ub_r) + 1e-6)
        d_fa_r = rel_fa_r / (np.linalg.norm(rel_fa_r) + 1e-6)
        
        # MediaPipe → Robot coordinate transform:
        #   Robot X (forward) = -MediaPipe Z (depth)
        #   Robot Y (left)    =  MediaPipe X (horizontal)
        #   Robot Z (up)      = -MediaPipe Y (vertical)
        def mp2rob(d):
            return np.array([-d[2], d[0], -d[1]])
        
        Rd_ub_l = mp2rob(d_ub_l)
        Rd_fa_l = mp2rob(d_fa_l)
        Rd_ub_r = mp2rob(d_ub_r)
        Rd_fa_r = mp2rob(d_fa_r)
        
        # Scale by robot link lengths
        t_le = left_shoulder_base + L1 * Rd_ub_l
        t_lw = t_le + L2 * Rd_fa_l
        t_re = right_shoulder_base + L1 * Rd_ub_r
        t_rw = t_re + L2 * Rd_fa_r
        
        # Workspace limits
        t_le = np.clip(t_le, [0.05, 0.02, 0.05], [0.50, 0.50, 0.90])
        t_lw = np.clip(t_lw, [0.05, 0.02, 0.05], [0.50, 0.50, 0.95])
        t_re = np.clip(t_re, [0.05, -0.50, 0.05], [0.50, -0.02, 0.90])
        t_rw = np.clip(t_rw, [0.05, -0.50, 0.05], [0.50, -0.02, 0.95])
        
        targets['l_elbow'][i] = t_le
        targets['l_wrist'][i] = t_lw
        targets['r_elbow'][i] = t_re
        targets['r_wrist'][i] = t_rw
    
    return targets


def solve_ik_trajectory(model, data, targets, n_frames, vla_keyframes):
    """
    Stage 5: Solve WBC IK for all frames.
    
    Key design choices to prevent chattering:
      - High damping (1e-2) prevents solution branch jumping near singularities
      - Low pose gain (1.2) + high posture gain (1.8) keeps joints smooth
      - Previous frame's q is used as warm-start (continuity prior)
      - Frame 0 gets 200 iterations for full convergence from neutral
    """
    left_elbow_jid = model.getJointId("openarm_left_joint4")
    left_wrist_jid = model.getJointId("openarm_left_joint7")
    right_elbow_jid = model.getJointId("openarm_right_joint4")
    right_wrist_jid = model.getJointId("openarm_right_joint7")
    
    q = pin.neutral(model)
    q_neutral = pin.neutral(model)
    
    # Solver hyperparameters (tuned to prevent branch jumping)
    damp = 1e-2       # High damping — prevents singular direction explosions
    Kp_pose = 1.2     # Low task gain — don't over-react to small position errors
    Kp_posture = 1.8  # High posture gain — strongly attract to VLA style guide
    
    # Task weights: wrists matter more than elbows for expressiveness
    W = np.array([0.8, 0.8, 0.8, 1.8, 1.8, 1.8,
                  0.8, 0.8, 0.8, 1.8, 1.8, 1.8])
    
    raw_trajectory = np.zeros((n_frames, model.nq))
    
    print(f"  Solving IK for {n_frames} frames...")
    for i in range(n_frames):
        if i % 200 == 0:
            print(f"    Frame {i}/{n_frames}...")
        
        t_le = targets['l_elbow'][i]
        t_lw = targets['l_wrist'][i]
        t_re = targets['r_elbow'][i]
        t_rw = targets['r_wrist'][i]
        
        # Interpolate VLA posture guide for this frame
        if vla_keyframes is not None and len(vla_keyframes) > 0:
            float_idx = (i / max(n_frames - 1, 1)) * (len(vla_keyframes) - 1)
            idx_lo = int(np.floor(float_idx))
            idx_hi = min(int(np.ceil(float_idx)), len(vla_keyframes) - 1)
            t = float_idx - idx_lo
            q_vla = (1 - t) * np.array(vla_keyframes[idx_lo]) + t * np.array(vla_keyframes[idx_hi])
        else:
            q_vla = q_neutral
        
        # Number of IK iterations: more for frame 0 to converge from neutral
        num_iters = 200 if i == 0 else 10
        step_size = 0.10 if i == 0 else 0.20
        
        for _ in range(num_iters):
            pin.forwardKinematics(model, data, q)
            pin.updateFramePlacements(model, data)
            pin.computeJointJacobians(model, data, q)
            
            # Current end-effector positions
            p_le = data.oMi[left_elbow_jid].translation.copy()
            p_lw = data.oMi[left_wrist_jid].translation.copy()
            p_re = data.oMi[right_elbow_jid].translation.copy()
            p_rw = data.oMi[right_wrist_jid].translation.copy()
            
            # Task error (12D)
            err = np.hstack([t_le - p_le, t_lw - p_lw, t_re - p_re, t_rw - p_rw])
            
            # Stacked Jacobian (12 × nv)
            J_le = pin.getJointJacobian(model, data, left_elbow_jid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:3, :]
            J_lw = pin.getJointJacobian(model, data, left_wrist_jid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:3, :]
            J_re = pin.getJointJacobian(model, data, right_elbow_jid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:3, :]
            J_rw = pin.getJointJacobian(model, data, right_wrist_jid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:3, :]
            J = np.vstack([J_le, J_lw, J_re, J_rw])
            
            # Damped pseudo-inverse
            J_pinv = J.T @ np.linalg.inv(J @ J.T + damp * np.eye(12))
            
            # Primary task: weighted position tracking
            dq_task = J_pinv @ (Kp_pose * (W * err))
            
            # Nullspace projector
            P = np.eye(model.nv) - J_pinv @ J
            
            # Secondary task: posture regularization toward VLA style
            dq_null = P @ (Kp_posture * (q_vla - q))
            
            # Integrate
            dq = dq_task + dq_null
            q = pin.integrate(model, q, dq * step_size)
            q = np.clip(q, model.lowerPositionLimit, model.upperPositionLimit)
        
        raw_trajectory[i] = q.copy()
    
    return raw_trajectory


def smooth_joint_trajectory(raw_trajectory, model, fs=60.0, fc=0.8):
    """
    Stage 6: Zero-phase Butterworth low-pass filter on the full joint trajectory.
    
    This is the KEY step that eliminates all remaining chattering.
    Unlike real-time EMA filters, filtfilt has:
      - Zero phase lag (no delay)
      - Much sharper frequency cutoff (clean separation of signal vs noise)
      - Applies to the COMPLETE trajectory (sees future frames too)
    """
    n_frames, n_joints = raw_trajectory.shape
    b, a = butter(2, fc / (0.5 * fs), btype='low')
    
    smooth = np.zeros_like(raw_trajectory)
    for j in range(n_joints):
        smooth[:, j] = filtfilt(b, a, raw_trajectory[:, j])
    
    # Re-enforce joint limits after filtering
    smooth = np.clip(smooth, model.lowerPositionLimit, model.upperPositionLimit)
    
    return smooth


def visualize_trajectory(model, smooth_trajectory, urdf_path, targets, headless=False):
    """
    Stage 9: Visualize the final smooth trajectory in PyBullet.
    """
    import pybullet as p_mod
    import pybullet_data as pd
    
    if headless:
        physicsClient = p_mod.connect(p_mod.DIRECT)
    else:
        physicsClient = p_mod.connect(p_mod.GUI)
    
    p_mod.setAdditionalSearchPath(pd.getDataPath())
    p_mod.setGravity(0, 0, -9.81)
    p_mod.loadURDF("plane.urdf")
    
    robot_id = p_mod.loadURDF(urdf_path, basePosition=[0, 0, 0], useFixedBase=True)
    
    # Map joint indices
    pb_joint_indices = []
    pin_joint_indices = []
    for pin_idx in range(1, model.njoints):
        name = model.names[pin_idx]
        for pb_idx in range(p_mod.getNumJoints(robot_id)):
            info = p_mod.getJointInfo(robot_id, pb_idx)
            pb_name = info[1].decode("utf-8")
            if pb_name == name:
                pb_joint_indices.append(pb_idx)
                pin_joint_indices.append(pin_idx - 1)
                break
    
    # Camera
    p_mod.resetDebugVisualizerCamera(
        cameraDistance=1.2, cameraYaw=60, cameraPitch=-20,
        cameraTargetPosition=[0.1, 0, 0.35]
    )
    
    # Target markers
    p_mod.createMultiBody(
        baseVisualShapeIndex=p_mod.createVisualShape(p_mod.GEOM_SPHERE, radius=0.015, rgbaColor=[0.8, 0.5, 0, 0.8]),
        basePosition=[0.1, 0.15, 0.4]
    )
    p_mod.createMultiBody(
        baseVisualShapeIndex=p_mod.createVisualShape(p_mod.GEOM_SPHERE, radius=0.02, rgbaColor=[1, 0, 0, 0.8]),
        basePosition=[0.15, 0.22, 0.3]
    )
    p_mod.createMultiBody(
        baseVisualShapeIndex=p_mod.createVisualShape(p_mod.GEOM_SPHERE, radius=0.015, rgbaColor=[0, 0.5, 0.8, 0.8]),
        basePosition=[0.1, -0.15, 0.4]
    )
    p_mod.createMultiBody(
        baseVisualShapeIndex=p_mod.createVisualShape(p_mod.GEOM_SPHERE, radius=0.02, rgbaColor=[0, 0, 1, 0.8]),
        basePosition=[0.15, -0.22, 0.3]
    )
    
    n_frames = len(smooth_trajectory)
    print(f"\n  Playing {n_frames} frames in PyBullet...")
    
    try:
        while p_mod.getConnectionInfo(physicsClient)["isConnected"]:
            for i in range(n_frames):
                if not p_mod.getConnectionInfo(physicsClient)["isConnected"]:
                    break
                    
                q = smooth_trajectory[i]
                positions = [q[idx] for idx in pin_joint_indices]
                p_mod.setJointMotorControlArray(
                    bodyUniqueId=robot_id,
                    jointIndices=pb_joint_indices,
                    controlMode=p_mod.POSITION_CONTROL,
                    targetPositions=positions,
                    forces=[50.0] * len(pb_joint_indices)
                )
                p_mod.stepSimulation()
                if not headless:
                    time.sleep(1.0 / 60.0)
            
            if headless:
                break
    except KeyboardInterrupt:
        pass
    finally:
        p_mod.disconnect()
        print("  PyBullet disconnected.")


def main():
    parser = argparse.ArgumentParser(description="Offline Dance Motion Retargeting Pipeline")
    parser.add_argument("--headless", action="store_true", help="Generate trajectory without GUI")
    parser.add_argument("--no-visualize", action="store_true", help="Skip PyBullet visualization")
    parser.add_argument("--coords", default="/home/shw/pinocchio/video/Screencast_skeleton_coordinates_slowed_2x.txt",
                        help="Input skeleton coordinate log (from extract_skeleton.py)")
    parser.add_argument("--output", default="/home/shw/pinocchio/output/gemini_retargeted_trajectory.json",
                        help="Output joint trajectory JSON")
    args = parser.parse_args()

    urdf_path = "/home/shw/pinocchio/openarm_description/assets/robot/openarm_v2.0/urdf/example/v2.urdf"
    coords_path = args.coords
    output_path = args.output
    vla_traj_path = "/home/shw/pinocchio/output/video_dance_trajectory.json"
    
    # Robot physical constants
    L1 = 0.2280  # upper arm link length
    L2 = 0.2160  # forearm link length
    left_shoulder_base = np.array([0.0, 0.0935, 0.698])
    right_shoulder_base = np.array([0.0, -0.0935, 0.698])

    # ================================================================
    # STAGE 1: Load skeleton coordinates
    # ================================================================
    print("=" * 60)
    print("STAGE 1: Loading skeleton coordinates")
    print("=" * 60)
    coords_by_frame = read_skeleton_coordinates(coords_path)
    frames = sorted(list(coords_by_frame.keys()))
    n_frames = len(frames)
    print(f"  Loaded {n_frames} frames.")

    # ================================================================
    # STAGE 2-3: Despike + Butterworth filter on coordinates
    # ================================================================
    print("\nSTAGE 2-3: Pre-processing coordinates (Despike + Butterworth 0.6 Hz)")
    smooth_coords = preprocess_coordinates(coords_by_frame, frames)
    print("  Done.")

    # ================================================================
    # STAGE 4: Compute Cartesian targets  
    # ================================================================
    print("\nSTAGE 4: Computing Cartesian targets")
    targets = compute_cartesian_targets(
        smooth_coords, n_frames, L1, L2,
        left_shoulder_base, right_shoulder_base
    )
    print("  Done.")

    # ================================================================
    # STAGE 5: Solve WBC IK
    # ================================================================
    print("\nSTAGE 5: Solving WBC IK (high-damping, posture-regularized)")
    model = pin.buildModelFromUrdf(urdf_path)
    data = model.createData()
    
    # Load VLA style guide
    vla_keyframes = None
    if os.path.exists(vla_traj_path):
        with open(vla_traj_path, "r") as f:
            vla_data = json.load(f)
        vla_keyframes = vla_data.get("keyframes")
        print(f"  Loaded {len(vla_keyframes)} VLA keyframes for posture guidance.")
    
    raw_trajectory = solve_ik_trajectory(model, data, targets, n_frames, vla_keyframes)
    
    # Diagnostics
    diffs = np.abs(raw_trajectory[1:] - raw_trajectory[:-1])
    print(f"  Raw trajectory max joint change/frame: {np.max(diffs):.4f} rad ({np.degrees(np.max(diffs)):.1f}°)")

    # ================================================================
    # STAGE 6: Butterworth low-pass filter on joint trajectory
    # ================================================================
    print("\nSTAGE 6: Smoothing joint trajectory (Butterworth 0.8 Hz, zero-phase)")
    smooth_trajectory = smooth_joint_trajectory(raw_trajectory, model, fs=60.0, fc=0.8)
    
    diffs_s = np.abs(smooth_trajectory[1:] - smooth_trajectory[:-1])
    print(f"  Smoothed trajectory max joint change/frame: {np.max(diffs_s):.4f} rad ({np.degrees(np.max(diffs_s)):.1f}°)")
    print(f"  Smoothed trajectory jitter std: {np.std(diffs_s):.6f} rad")

    # ================================================================
    # STAGE 7-8: Save trajectory
    # ================================================================
    print(f"\nSTAGE 7-8: Saving trajectory to {output_path}")
    dance_data = {
        "dance_name": "mimic_skeleton_dance_wbc_smooth",
        "keyframes": smooth_trajectory.tolist(),
        "transition_time": 1.0 / 60.0,
        "loop": True
    }
    with open(output_path, "w") as f:
        json.dump(dance_data, f, indent=2)
    print(f"  Saved {n_frames} keyframes.")

    # ================================================================
    # STAGE 9: Visualize (optional)
    # ================================================================
    if not args.no_visualize:
        print("\nSTAGE 9: Visualizing in PyBullet")
        visualize_trajectory(model, smooth_trajectory, urdf_path, targets, headless=args.headless)
    
    print("\n✅ Pipeline complete!")


if __name__ == "__main__":
    main()
