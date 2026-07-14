import numpy as np
import pinocchio as pin

def main():
    urdf_path = "/home/shw/pinocchio/openarm_description/assets/robot/openarm_v2.0/urdf/example/v2.urdf"
    mesh_dir = "/home/shw/pinocchio"

    print("==================================================")
    print("Part 3: Jacobians and Kinematic Derivatives")
    print("==================================================")

    # 1. Build model and data
    model = pin.buildModelFromUrdf(urdf_path)
    data = model.createData()

    # 2. Get frame ID for left and right end-effectors
    left_ee_name = "openarm_left_finger_joint1"
    right_ee_name = "openarm_right_finger_joint1"
    
    left_ee_id = model.getFrameId(left_ee_name)
    right_ee_id = model.getFrameId(right_ee_name)

    print(f"Left End-Effector Frame: {left_ee_name} (ID: {left_ee_id})")
    print(f"Right End-Effector Frame: {right_ee_name} (ID: {right_ee_id})")

    # 3. Define a non-zero configuration and joint velocity vector
    q = np.array([
        0.1, -0.2, 0.3, 0.4, -0.5, 0.6, -0.7, 0.05, -0.05,  # Left arm + gripper
        -0.1, 0.2, -0.3, -0.4, 0.5, -0.6, 0.7, 0.05, -0.05   # Right arm + gripper
    ])
    v = np.array([
        0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, 0.1, -0.1,    # Left arm + gripper velocities
        -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.1, -0.1    # Right arm + gripper velocities
    ])

    # 4. Compute all kinematics and Jacobians
    # Note: pin.computeJointJacobians only computes the joint-level Jacobians.
    # To get operational frame Jacobians, we must also run forwardKinematics and updateFramePlacements.
    # A safer way to compute everything is:
    pin.forwardKinematics(model, data, q, v) # Computes joint placements and velocities
    pin.updateFramePlacements(model, data)
    pin.computeJointJacobians(model, data, q) # Computes the joint Jacobians

    # 5. Retrieve Jacobians in different reference frames
    # Pinocchio supports three reference frames for getFrameJacobian:
    # - pin.ReferenceFrame.LOCAL: Expressed in the EE frame.
    # - pin.ReferenceFrame.WORLD: Expressed in the world frame, centered at the world origin.
    # - pin.ReferenceFrame.LOCAL_WORLD_ALIGNED: Expressed in a frame centered at the EE, but aligned with the world axes.
    #   (This is the most common frame for task space controllers).

    print("\n--- Left End-Effector Jacobians ---")
    J_local = pin.getFrameJacobian(model, data, left_ee_id, pin.ReferenceFrame.LOCAL)
    J_world = pin.getFrameJacobian(model, data, left_ee_id, pin.ReferenceFrame.WORLD)
    J_lwa   = pin.getFrameJacobian(model, data, left_ee_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)

    print(f"J_local shape: {J_local.shape}")
    print(f"J_local (first 3 rows - linear mapping):\n{J_local[:3, :9].round(3)} ... (Left arm joints only)")

    # 6. Verify relation: V_ee = J * v
    # Let's get the velocity of the left end effector frame using the classical formula: V = J * v
    V_ee_from_J_local = J_local @ v
    V_ee_from_J_lwa   = J_lwa @ v

    # Let's get the frame velocity calculated directly by Pinocchio's kinematics:
    # pin.getFrameVelocity(model, data, frame_id, reference_frame)
    V_ee_direct_local = pin.getFrameVelocity(model, data, left_ee_id, pin.ReferenceFrame.LOCAL)
    V_ee_direct_lwa   = pin.getFrameVelocity(model, data, left_ee_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)

    print("\n--- Verification: V_ee = J * v ---")
    print(f"Direct local velocity (linear):            {V_ee_direct_local.linear.round(5)}")
    print(f"Jacobian local velocity (J_local @ v):     {V_ee_from_J_local[:3].round(5)}")
    print(f"Direct LWA velocity (linear):             {V_ee_direct_lwa.linear.round(5)}")
    print(f"Jacobian LWA velocity (J_lwa @ v):        {V_ee_from_J_lwa[:3].round(5)}")

    assert np.allclose(V_ee_from_J_local, V_ee_direct_local.vector), "Jacobian LOCAL mapping fails!"
    assert np.allclose(V_ee_from_J_lwa, V_ee_direct_lwa.vector), "Jacobian LOCAL_WORLD_ALIGNED mapping fails!"
    print("\nAssertion passed: Jacobian and direct frame velocities match perfectly!")

if __name__ == "__main__":
    main()
