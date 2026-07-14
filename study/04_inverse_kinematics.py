import numpy as np
import pinocchio as pin

def main():
    urdf_path = "/home/shw/pinocchio/openarm_description/assets/robot/openarm_v2.0/urdf/example/v2.urdf"
    mesh_dir = "/home/shw/pinocchio"

    print("==================================================")
    print("Part 4: Bimanual Numerical Inverse Kinematics (CLIK)")
    print("==================================================")

    # 1. Build model and data
    model = pin.buildModelFromUrdf(urdf_path)
    data = model.createData()

    left_ee_name = "openarm_left_finger_joint1"
    right_ee_name = "openarm_right_finger_joint1"
    
    left_ee_id = model.getFrameId(left_ee_name)
    right_ee_id = model.getFrameId(right_ee_name)

    # 2. Define target positions and orientations (SE3 objects)
    # Left arm target: translation x=0.15, y=0.25, z=0.35, orientation: identity
    oMdes_left = pin.SE3(np.eye(3), np.array([0.15, 0.25, 0.35]))
    
    # Right arm target: translation x=0.15, y=-0.25, z=0.35, orientation: identity
    oMdes_right = pin.SE3(np.eye(3), np.array([0.15, -0.25, 0.35]))

    print(f"Left Target Position:  {oMdes_left.translation}")
    print(f"Right Target Position: {oMdes_right.translation}")

    # 3. Solver settings
    q = pin.neutral(model) # Initial guess
    eps = 1e-4             # Convergence tolerance
    IT_MAX = 500           # Maximum iterations
    DT = 1e-1              # Integration step size (gain)
    damp = 1e-6            # Damping factor for pseudo-inverse (singularity protection)

    success = False
    
    # 4. Iterative loop
    for i in range(IT_MAX):
        # Update forward kinematics and frame placements
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        pin.computeJointJacobians(model, data, q)

        # Get current placements
        oMi_left = data.oMf[left_ee_id]
        oMi_right = data.oMf[right_ee_id]

        # Compute error in LOCAL frame of each end-effector
        # error_local = log( oMi.inverse() * oMdes )
        dMi_left = oMi_left.inverse() * oMdes_left
        err_left = pin.log(dMi_left).vector # 6D vector [v, w]

        dMi_right = oMi_right.inverse() * oMdes_right
        err_right = pin.log(dMi_right).vector # 6D vector [v, w]

        # Stack error vectors (12x1)
        err = np.hstack([err_left, err_right])

        # Check convergence
        err_norm = np.linalg.norm(err)
        if err_norm < eps:
            print(f"\nConverged in {i} iterations!")
            success = True
            break

        # Compute Jacobians in LOCAL frame
        J_left = pin.getFrameJacobian(model, data, left_ee_id, pin.ReferenceFrame.LOCAL)
        J_right = pin.getFrameJacobian(model, data, right_ee_id, pin.ReferenceFrame.LOCAL)

        # Stack Jacobians (12x18)
        J = np.vstack([J_left, J_right])

        # Compute pseudo-inverse with damping (Levenberg-Marquardt style)
        # J_pinv = J^T * (J * J^T + damp * I)^(-1)
        JJt = J @ J.T
        JJt_damped = JJt + damp * np.eye(12)
        J_pinv = J.T @ np.linalg.inv(JJt_damped)

        # Calculate joint velocity update
        dq = J_pinv @ err

        # Integrate
        q = pin.integrate(model, q, dq * DT)

        if i % 50 == 0:
            print(f"Iteration {i:3d}: Error Norm = {err_norm:.6f}")

    if not success:
        print(f"\nDid not converge within {IT_MAX} iterations. Final Error Norm = {err_norm:.6f}")

    # 5. Final status check
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    
    pos_left_final = data.oMf[left_ee_id].translation
    pos_right_final = data.oMf[right_ee_id].translation

    print("\n--- Final Results ---")
    print(f"Final Configuration q:\n{q.round(4)}")
    print(f"Left EE Final Position:  {pos_left_final.round(5)} (Target Error: {np.linalg.norm(pos_left_final - oMdes_left.translation):.6f})")
    print(f"Right EE Final Position: {pos_right_final.round(5)} (Target Error: {np.linalg.norm(pos_right_final - oMdes_right.translation):.6f})")

if __name__ == "__main__":
    main()
