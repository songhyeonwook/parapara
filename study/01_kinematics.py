import os
import numpy as np
import pinocchio as pin

def main():
    # 1. Paths configuration
    urdf_path = "/home/shw/pinocchio/openarm_description/assets/robot/openarm_v2.0/urdf/example/v2.urdf"
    mesh_dir = "/home/shw/pinocchio"

    print("==================================================")
    print("Part 1: Loading Model and Kinematic Tree Inspection")
    print("==================================================")

    # 2. Build the model and data
    model = pin.buildModelFromUrdf(urdf_path)
    data = model.createData()

    print(f"Successfully built model for robot: {model.name}")
    print(f"Number of joints: {model.njoints} (including universe)")
    print(f"Number of frames: {len(model.frames)}")
    print(f"Degrees of freedom (nq): {model.nq}")
    print(f"Velocity vector size (nv): {model.nv}")

    # 3. List all joints
    print("\n--- Joint List ---")
    for i, joint_name in enumerate(model.names):
        print(f"Joint {i:2d}: {joint_name} (Type: {model.joints[i].shortname()})")

    # 4. Find key end-effector/gripper frames
    print("\n--- Important Frames ---")
    left_ee_name = "openarm_left_hand"
    right_ee_name = "openarm_right_hand"
    
    # Let's search for frames containing 'hand' or 'ee' or 'finger' to see their names and IDs
    matching_frames = []
    for f_idx, frame in enumerate(model.frames):
        name = frame.name
        if "hand" in name or "ee" in name or "finger" in name or "gripper" in name:
            matching_frames.append((f_idx, name))
            
    for idx, name in matching_frames[:15]:
        print(f"Frame {idx:3d}: {name}")
    if len(matching_frames) > 15:
        print(f"... and {len(matching_frames) - 15} more frames.")

    # 5. Define a configuration (Neutral / Home)
    q = pin.neutral(model)
    print(f"\nNeutral configuration (q_neutral):\n{q}")

    # 6. Compute Forward Kinematics
    # forwardKinematics computes the joint placements.
    pin.forwardKinematics(model, data, q)
    # updateFramePlacements computes all operational frame placements based on joint placements.
    pin.updateFramePlacements(model, data)

    print("\n--- End Effector Placements (Neutral Config) ---")
    # Let's try to locate the left and right hand/ee frame names
    left_ee_candidates = ["openarm_left_hand", "openarm_left_ee", "openarm_left_pinch_gripper_base_link", "openarm_left_finger_joint1"]
    right_ee_candidates = ["openarm_right_hand", "openarm_right_ee", "openarm_right_pinch_gripper_base_link", "openarm_right_finger_joint1"]

    left_ee_frame_id = None
    right_ee_frame_id = None

    for cand in left_ee_candidates:
        if model.existFrame(cand):
            left_ee_frame_id = model.getFrameId(cand)
            left_ee_name = cand
            break
            
    for cand in right_ee_candidates:
        if model.existFrame(cand):
            right_ee_frame_id = model.getFrameId(cand)
            right_ee_name = cand
            break

    # If not found, use the last joint's frame or search
    if left_ee_frame_id is None:
        # fallback to a known frame or search
        for f in model.frames:
            if "left" in f.name and "link" in f.name:
                left_ee_frame_id = model.getFrameId(f.name)
                left_ee_name = f.name
    if right_ee_frame_id is None:
        for f in model.frames:
            if "right" in f.name and "link" in f.name:
                right_ee_frame_id = model.getFrameId(f.name)
                right_ee_name = f.name

    if left_ee_frame_id is not None:
        # Get frame placement (SE3 object)
        left_ee_placement = data.oMf[left_ee_frame_id]
        print(f"Left End Effector ('{left_ee_name}', ID: {left_ee_frame_id}):")
        print(f"  Translation (x, y, z): {left_ee_placement.translation}")
        print(f"  Rotation matrix:\n{left_ee_placement.rotation}")
        
    if right_ee_frame_id is not None:
        right_ee_placement = data.oMf[right_ee_frame_id]
        print(f"Right End Effector ('{right_ee_name}', ID: {right_ee_frame_id}):")
        print(f"  Translation (x, y, z): {right_ee_placement.translation}")
        print(f"  Rotation matrix:\n{right_ee_placement.rotation}")

if __name__ == "__main__":
    main()
