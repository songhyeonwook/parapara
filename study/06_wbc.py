import os
import time
import numpy as np
import pinocchio as pin
import pybullet as p
import pybullet_data

def main():
    urdf_path = "/home/shw/pinocchio/openarm_description/assets/robot/openarm_v2.0/urdf/example/v2.urdf"
    
    # 1. Load Pinocchio model
    model = pin.buildModelFromUrdf(urdf_path)
    data = model.createData()

    left_ee_name = "openarm_left_finger_joint1"
    right_ee_name = "openarm_right_finger_joint1"
    left_ee_id = model.getFrameId(left_ee_name)
    right_ee_id = model.getFrameId(right_ee_name)

    # 2. Initialize PyBullet
    physicsClient = p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")
    robot_id = p.loadURDF(urdf_path, basePosition=[0, 0, 0], useFixedBase=True)

    # 3. Create Joint Mappings
    pb_joint_indices = []
    pin_joint_indices = []
    for pin_idx in range(1, model.njoints):
        name = model.names[pin_idx]
        for pb_idx in range(p.getNumJoints(robot_id)):
            info = p.getJointInfo(robot_id, pb_idx)
            pb_name = info[1].decode('utf-8')
            if pb_name == name:
                pb_joint_indices.append(pb_idx)
                pin_joint_indices.append(pin_idx - 1)
                break

    # Target Markers
    left_target_visual = p.createVisualShape(p.GEOM_SPHERE, radius=0.03, rgbaColor=[1, 0, 0, 0.8])
    left_target_body = p.createMultiBody(baseVisualShapeIndex=left_target_visual, basePosition=[0.15, 0.25, 0.35])

    right_target_visual = p.createVisualShape(p.GEOM_SPHERE, radius=0.03, rgbaColor=[0, 0, 1, 0.8])
    right_target_body = p.createMultiBody(baseVisualShapeIndex=right_target_visual, basePosition=[0.15, -0.25, 0.35])

    # 4. Controller Setup
    q = pin.neutral(model)
    q_neutral = pin.neutral(model)
    
    # Task control gains
    Kp_task = 5.0
    Kp_posture = 1.0  # Low gain for posture task
    damp = 1e-4

    p.resetDebugVisualizerCamera(cameraDistance=1.2, cameraYaw=50, cameraPitch=-25, cameraTargetPosition=[0, 0, 0.3])
    print("\nWhole-Body Control (WBC) active. Priority: Left Arm -> Right Arm -> Posture.")

    t = 0.0
    dt = 0.01

    while p.getConnectionInfo(physicsClient)['isConnected']:
        t += dt
        
        # Moving goals
        left_target_pos = np.array([
            0.15 + 0.08 * np.sin(2 * t),
            0.22 + 0.08 * np.cos(2 * t),
            0.30 + 0.05 * np.sin(t)
        ])
        right_target_pos = np.array([
            0.15 + 0.08 * np.sin(2 * t + np.pi),
            -0.22 - 0.08 * np.cos(2 * t),
            0.30 + 0.05 * np.cos(t)
        ])

        p.resetBasePositionAndOrientation(left_target_body, left_target_pos, [0, 0, 0, 1])
        p.resetBasePositionAndOrientation(right_target_body, right_target_pos, [0, 0, 0, 1])

        # 5. Whole Body Control Computation
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        pin.computeJointJacobians(model, data, q)

        # Operational frames
        oMi_left = data.oMf[left_ee_id]
        oMi_right = data.oMf[right_ee_id]

        # Task 1: Left End-Effector Position (Priority 1)
        err_L = left_target_pos - oMi_left.translation
        J_L = pin.getFrameJacobian(model, data, left_ee_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:3, :]
        
        # Solve Task 1
        J_L_pinv = J_L.T @ np.linalg.inv(J_L @ J_L.T + damp * np.eye(3))
        dq1 = J_L_pinv @ (Kp_task * err_L)
        P1 = np.eye(model.nv) - J_L_pinv @ J_L

        # Task 2: Right End-Effector Position (Priority 2)
        err_R = right_target_pos - oMi_right.translation
        J_R = pin.getFrameJacobian(model, data, right_ee_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:3, :]

        # Project Task 2 into the Null-space of Task 1
        J_R_proj = J_R @ P1
        J_R_proj_pinv = J_R_proj.T @ np.linalg.inv(J_R_proj @ J_R_proj.T + damp * np.eye(3))
        
        # Combined Task 1 + Task 2 speed command
        dq2 = dq1 + J_R_proj_pinv @ (Kp_task * err_R - J_R @ dq1)
        P2 = P1 - J_R_proj_pinv @ J_R_proj

        # Task 3: Posture control (Priority 3 - Null-space of Task 1 & 2)
        # Pull joints back to neutral posture
        err_posture = q_neutral - q
        dq_posture = P2 @ (Kp_posture * err_posture)

        # Final joint velocity command
        dq = dq2 + dq_posture

        # Integrate to get configuration
        q = pin.integrate(model, q, dq * dt)

        # 6. Apply to PyBullet
        target_positions = [q[i] for i in pin_joint_indices]
        p.setJointMotorControlArray(
            bodyUniqueId=robot_id,
            jointIndices=pb_joint_indices,
            controlMode=p.POSITION_CONTROL,
            targetPositions=target_positions,
            forces=[50.0] * len(pb_joint_indices)
        )

        p.stepSimulation()
        time.sleep(dt)

    p.disconnect()

if __name__ == "__main__":
    main()
