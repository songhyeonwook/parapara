import numpy as np
import pinocchio as pin

def main():
    print("==================================================")
    print("Part 2: Lie Groups and SE(3) Operations")
    print("==================================================")

    # 1. Creating SE(3) Transformations
    # An SE3 object represents a rigid transformation (rotation + translation).
    # Let's create a transformation: Translation of (0.1, 0.2, 0.3) and no rotation (Identity).
    T1 = pin.SE3.Identity()
    T1.translation = np.array([0.1, 0.2, 0.3])
    print(f"T1 (Translation only):\n{T1}\n")

    # Let's create a rotation of 90 degrees around Z axis.
    theta = np.pi / 2
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    R_z = np.array([
        [cos_t, -sin_t, 0.0],
        [sin_t,  cos_t, 0.0],
        [  0.0,    0.0, 1.0]
    ])
    T2 = pin.SE3(R_z, np.array([0.0, 0.0, 0.0]))
    print(f"T2 (Rotation 90 deg around Z):\n{T2}\n")

    # 2. Composition and Inverse
    # Composing transformations is simply done by matrix multiplication operator '*'
    T_comp = T1 * T2
    print(f"T_comp = T1 * T2:\n{T_comp}\n")

    # Inverse transformation
    T_inv = T_comp.inverse()
    print(f"T_comp.inverse():\n{T_inv}\n")
    print(f"Verify Identity (T_comp * T_inv):\n{T_comp * T_inv}\n")

    # 3. Spatial Velocities (Motion) and Spatial Forces (Force)
    # Spatial velocity (Motion) is a 6D vector [linear_velocity, angular_velocity]
    # Represented by pin.Motion.
    v = pin.Motion(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.5]))
    print(f"Spatial Velocity v (linear: x=1, angular: z=0.5):\n{v}\n")

    # We can transform a spatial velocity to another frame using the action of SE3
    # v_in_new_frame = T1.act(v) or T1.actOn(v) or T1.inverse().act(v) depending on reference frame
    v_transformed = T1.act(v)
    print(f"T1.act(v) (velocity in a shifted frame):\n{v_transformed}\n")

    # Spatial force (Force) is a 6D vector [linear_force, angular_torque]
    # Represented by pin.Force.
    f = pin.Force(np.array([0.0, 0.0, 9.81]), np.array([0.0, 0.0, 0.0]))
    print(f"Spatial Force f (force: z=9.81):\n{f}\n")
    f_transformed = T1.act(f)
    print(f"T1.act(f) (force in a shifted frame):\n{f_transformed}\n")

    # 4. Lie Group operations on robot configuration space: integrate & difference
    # Load OpenArm model to get its configuration space properties
    urdf_path = "/home/shw/pinocchio/openarm_description/assets/robot/openarm_v2.0/urdf/example/v2.urdf"
    model = pin.buildModelFromUrdf(urdf_path)
    
    q0 = pin.neutral(model)
    print(f"Robot Neutral configuration q0: {q0}")

    # Let's define a joint velocity vector (dq) of dimension nv (18)
    dq = np.zeros(model.nv)
    dq[0] = 0.5   # Left joint 1 velocity
    dq[10] = -0.5 # Right joint 1 velocity
    
    # pin.integrate(model, q, dq * dt) integrates a velocity dq over a time step dt.
    dt = 1.0 # 1 second
    q_new = pin.integrate(model, q0, dq * dt)
    print(f"\nConfiguration after integration of dq = [0.5, 0, ..., -0.5, 0, ...] for 1s:\n{q_new}")

    # pin.difference(model, q1, q2) calculates the velocity vector (dq) that drives 
    # the robot from configuration q1 to q2 in 1 unit of time.
    dq_recovered = pin.difference(model, q0, q_new)
    print(f"\nRecovered velocity using pin.difference(model, q0, q_new):\n{dq_recovered}")
    assert np.allclose(dq, dq_recovered), "Integration and difference are mathematical inverses!"
    print("\nAssertion passed: pin.integrate and pin.difference are inverses.")

if __name__ == "__main__":
    main()
