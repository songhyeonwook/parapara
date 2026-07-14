import numpy as np
import pinocchio as pin

def main():
    urdf_path = "/home/shw/pinocchio/openarm_description/assets/robot/openarm_v2.0/urdf/example/v2.urdf"
    mesh_dir = "/home/shw/pinocchio"

    print("==================================================")
    print("Part 5: Robot Dynamics (RNEA and ABA)")
    print("==================================================")

    # 1. Build model and data
    model = pin.buildModelFromUrdf(urdf_path)
    data = model.createData()

    # 2. Gravity Compensation
    # Let's find the joint torques needed to keep the robot stationary at the neutral configuration (q = 0, v = 0, a = 0)
    q0 = pin.neutral(model)
    v0 = np.zeros(model.nv)
    a0 = np.zeros(model.nv)

    # Gravity force vector g(q) is computed using rnea(q, 0, 0)
    tau_gravity = pin.rnea(model, data, q0, v0, a0)
    print("--- Gravity Compensation Torques at Neutral Configuration ---")
    print(f"Torques (tau_g):\n{tau_gravity.round(4)}")

    # 3. Mass Matrix (CRBA) and Non-linear Effects (NLE)
    # Let's define a non-zero configuration, velocity, and acceleration
    q = np.array([
        0.1, -0.2, 0.3, 0.4, -0.5, 0.6, -0.7, 0.05, -0.05,
        -0.1, 0.2, -0.3, -0.4, 0.5, -0.6, 0.7, 0.05, -0.05
    ])
    v = np.random.uniform(-1.0, 1.0, model.nv)
    a = np.random.uniform(-1.0, 1.0, model.nv)

    # Compute Joint Space Inertia Matrix M(q) using CRBA
    # Results are saved in data.M
    pin.crba(model, data, q)
    M = data.M  # nv x nv symmetric positive-definite matrix
    
    # Compute Non-linear Effects h(q, v) = C(q, v)v + g(q)
    # Results are saved in data.nle
    pin.nonLinearEffects(model, data, q, v)
    h = data.nle

    # Verify Equation of Motion: tau = M * a + h
    # Let's compute tau using RNEA
    tau_rnea = pin.rnea(model, data, q, v, a)
    tau_equations = M @ a + h

    print("\n--- Equation of Motion Verification (tau = M*a + h) ---")
    print(f"RNEA computed torque (first 6 joints):      {tau_rnea[:6].round(4)}")
    print(f"M*a + h computed torque (first 6 joints):   {tau_equations[:6].round(4)}")
    
    assert np.allclose(tau_rnea, tau_equations), "Equation of motion components do not match RNEA!"
    print("Assertion passed: Equation of motion components match RNEA perfectly!")

    # 4. Forward Dynamics (ABA)
    # Given the torque tau_rnea, the joint acceleration should be exactly 'a'.
    # pin.aba computes the forward dynamics.
    a_aba = pin.aba(model, data, q, v, tau_rnea)

    print("\n--- Forward Dynamics Verification (ABA) ---")
    print(f"Desired acceleration 'a' (first 6 joints):  {a[:6].round(4)}")
    print(f"ABA computed acceleration (first 6 joints): {a_aba[:6].round(4)}")

    assert np.allclose(a, a_aba), "Forward Dynamics (ABA) does not match desired acceleration!"
    print("Assertion passed: Forward Dynamics matches Inverse Dynamics!")

if __name__ == "__main__":
    main()
