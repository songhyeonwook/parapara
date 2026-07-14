#!/usr/bin/env python3
import os
import sys
import json
import cv2
import numpy as np
import pinocchio as pin
import pybullet as p
import pybullet_data
from PIL import Image

def main():
    video_path = "/home/shw/pinocchio/video/Screencast_skeleton_output.mp4"
    if not os.path.exists(video_path):
        video_path = "/home/shw/pinocchio/video/Screencast from 07-02-2026 05:58:19 PM.webm"
        
    traj_path = "/home/shw/pinocchio/gemini_retargeted_trajectory.json"
    urdf_path = "/home/shw/pinocchio/openarm_description/assets/robot/openarm_v2.0/urdf/example/v2.urdf"
    
    if not os.path.exists(traj_path):
        print(f"Error: Trajectory not found at {traj_path}")
        sys.exit(1)
        
    # Create scratch/artifacts directory if not exists
    artifact_dir = "/home/shw/.gemini/antigravity/brain/1851b08d-afcf-4bfa-bb01-205c1433cd51"
    os.makedirs(artifact_dir, exist_ok=True)

    # 1. Load trajectory
    with open(traj_path, "r") as f:
        dance_data = json.load(f)
    keyframes = dance_data["keyframes"]
    num_keyframes = len(keyframes)
    print(f"Loaded {num_keyframes} robot keyframes.")

    # 2. Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video {video_path}")
        sys.exit(1)
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Loaded video with {total_video_frames} frames.")

    # 3. Setup Headless PyBullet
    physicsClient = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")
    robot_id = p.loadURDF(urdf_path, basePosition=[0, 0, 0], useFixedBase=True)

    # Map Joint Indices
    model = pin.buildModelFromUrdf(urdf_path)
    pb_joint_indices = []
    pin_joint_indices = []
    for pin_idx in range(1, model.njoints):
        name = model.names[pin_idx]
        for pb_idx in range(p.getNumJoints(robot_id)):
            info = p.getJointInfo(robot_id, pb_idx)
            pb_name = info[1].decode("utf-8")
            if pb_name == name:
                pb_joint_indices.append(pb_idx)
                pin_joint_indices.append(pin_idx - 1)
                break

    # Camera settings for robot rendering (matching human perspective)
    width, height = 480, 480
    view_matrix = p.computeViewMatrix(
        cameraEyePosition=[1.0, 0.0, 0.7],
        cameraTargetPosition=[0.0, 0.0, 0.65],
        cameraUpVector=[0, 0, 1],
    )
    projection_matrix = p.computeProjectionMatrixFOV(
        fov=50, aspect=1.0, nearVal=0.1, farVal=2.0
    )

    # We will render 6 comparison frames evenly spaced
    sample_indices = [0, int(num_keyframes * 0.2), int(num_keyframes * 0.4), 
                      int(num_keyframes * 0.6), int(num_keyframes * 0.8), num_keyframes - 1]

    comparison_paths = []

    for idx in sample_indices:
        # A. Get corresponding video frame
        video_frame_idx = int(idx * (total_video_frames - 1) / (num_keyframes - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, video_frame_idx)
        ret, frame = cap.read()
        if not ret:
            print(f"Warning: Failed to read video frame {video_frame_idx}")
            continue
            
        # Convert video frame from BGR to RGB, crop to square to match robot image
        h_v, w_v, _ = frame.shape
        crop_size = min(h_v, w_v)
        start_x = (w_v - crop_size) // 2
        start_y = (h_v - crop_size) // 2
        cropped_video_frame = frame[start_y:start_y+crop_size, start_x:start_x+crop_size]
        resized_video_frame = cv2.resize(cropped_video_frame, (width, height))
        resized_video_frame = cv2.cvtColor(resized_video_frame, cv2.COLOR_BGR2RGB)

        # B. Set robot joint angles
        q_kf = keyframes[idx]
        # Reset joints in bullet
        for i, pb_idx in enumerate(pb_joint_indices):
            pin_idx = pin_joint_indices[i]
            p.resetJointState(robot_id, pb_idx, q_kf[pin_idx])
            
        # C. Render Robot Frame
        img_data = p.getCameraImage(
            width, height, view_matrix, projection_matrix,
            renderer=p.ER_BULLET_HARDWARE_OPENGL
        )
        rgb_buffer = np.reshape(img_data[2], (height, width, 4))[:, :, :3]

        # D. Combine Side-by-Side
        combined = np.hstack([resized_video_frame, rgb_buffer])
        
        # Save combined image
        combined_img = Image.fromarray(combined)
        out_path = os.path.join(artifact_dir, f"comparison_kf_{idx}.png")
        combined_img.save(out_path)
        comparison_paths.append(out_path)
        print(f"Saved comparison for keyframe {idx} (video frame {video_frame_idx}) to {out_path}")

    cap.release()
    p.disconnect()
    print("Comparison rendering complete.")

if __name__ == "__main__":
    main()
