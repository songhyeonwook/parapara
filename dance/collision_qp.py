#!/usr/bin/env python3
"""
QP-based self-collision filter for retargeted trajectories (WBC-style).
=======================================================================
Runs after retargeting: tracks the reference joint trajectory as closely
as possible while enforcing self-collision distance constraints as
inequality constraints in a per-frame QP — the standard whole-body
control formulation, solved with Pinocchio (Jacobians, coal distances)
and ProxSuite (QP).

Per frame, with decision variable dq (18):

    min   1/2 || (q_prev + dq) - q_ref ||^2  +  eps ||dq||^2
    s.t.  n^T (J_w2 - J_w1) dq  >=  -gamma * (d - d_margin)   (per near pair)
          q_lo <= q_prev + dq <= q_hi
          |dq| <= dq_max

The collision constraint is a discrete-time control barrier function
(CBF): it lets the arm approach no faster than the barrier allows and
pushes it out when the reference itself penetrates. Witness-point
Jacobians: J_w = J_lin - skew(w - o) @ J_ang of the geometry's parent
joint (LOCAL_WORLD_ALIGNED at the joint origin o).

Usage (standalone):
    python3 collision_qp.py --traj output/foo_trajectory.json [--check-only]
"""
import argparse
import json
import numpy as np
import pinocchio as pin
import proxsuite

URDF_PATH = "/home/shw/pinocchio/openarm_description/assets/robot/openarm_v2.0/urdf/example/v2.urdf"
PKG_DIR = "/home/shw/pinocchio"

D_MARGIN = 0.015    # keep >= 1.5 cm between the two arms
D_ACTIVE = 0.06     # pairs closer than this enter the QP
GAMMA = 0.15        # CBF gain per frame (0..1): approach speed limit
DQ_MAX = 0.06       # rad/frame freedom for the avoidance maneuver
EPS_REG = 1e-3


def build_cross_arm_geometry(model, urdf=URDF_PATH):
    """Collision model with only left-arm x right-arm pairs."""
    gm = pin.buildGeomFromUrdf(model, urdf, pin.GeometryType.COLLISION,
                               package_dirs=[PKG_DIR])
    gm.removeAllCollisionPairs()
    # classify by arm PREFIX: v1 finger links are named e.g.
    # "openarm_left_right_finger" (the right finger of the LEFT arm)
    names = [g.name for g in gm.geometryObjects]
    left = [i for i, n in enumerate(names) if n.startswith("openarm_left_")]
    right = [i for i, n in enumerate(names) if n.startswith("openarm_right_")]
    for i in left:
        for j in right:
            gm.addCollisionPair(pin.CollisionPair(i, j))
    return gm


def witness_jacobian(model, data, joint_id, w):
    """Position Jacobian of world point w rigidly attached to joint_id."""
    J = pin.getJointJacobian(model, data, joint_id,
                             pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
    o = data.oMi[joint_id].translation
    return J[:3, :] - pin.skew(w - o) @ J[3:, :]


def collision_rows(model, data, gm, gd, q):
    """Linearized distance constraints at q: (A, lb) with A dq >= lb."""
    pin.computeDistances(model, data, gm, gd, q)
    rows, lbs, dists = [], [], []
    for k, pair in enumerate(gm.collisionPairs):
        res = gd.distanceResults[k]
        d = res.min_distance
        if d >= D_ACTIVE:
            continue
        w1 = np.array(res.getNearestPoint1())
        w2 = np.array(res.getNearestPoint2())
        n = w2 - w1
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n = n / nn if d >= 0 else -n / nn      # n: direction that separates
        j1 = gm.geometryObjects[pair.first].parentJoint
        j2 = gm.geometryObjects[pair.second].parentJoint
        Jw1 = witness_jacobian(model, data, j1, w1)
        Jw2 = witness_jacobian(model, data, j2, w2)
        rows.append(n @ (Jw2 - Jw1))           # d_dot = n^T (w2_dot - w1_dot)
        lbs.append(-GAMMA * (d - D_MARGIN))
        dists.append(d)
    return rows, lbs, dists


def enforce_self_collision(traj, model=None, verbose=True, dq_max=DQ_MAX,
                           urdf=URDF_PATH):
    """Filter a joint trajectory so no cross-arm pair dips below D_MARGIN.

    Returns (safe_traj, report dict).
    """
    if model is None:
        model = pin.buildModelFromUrdf(URDF_PATH)
    data = model.createData()
    gm = build_cross_arm_geometry(model, urdf)
    gd = gm.createData()

    n_frames, nq = traj.shape
    lo, hi = model.lowerPositionLimit, model.upperPositionLimit
    safe = np.zeros_like(traj)
    q = traj[0].copy()

    n_active_frames = 0
    max_dev = 0.0
    min_dist_seen = np.inf

    for i in range(n_frames):
        if verbose and i % 500 == 0:
            print(f"    QP collision filter: frame {i}/{n_frames}")
        pin.forwardKinematics(model, data, q)
        pin.computeJointJacobians(model, data, q)
        rows, lbs, dists = collision_rows(model, data, gm, gd, q)
        if dists:
            min_dist_seen = min(min_dist_seen, min(dists))

        step_ref = traj[i] - q
        if not rows:
            # nothing nearby: follow the reference exactly (rate-limited)
            q = q + np.clip(step_ref, -dq_max, dq_max)
            q = np.clip(q, lo, hi)
            safe[i] = q
            continue

        n_active_frames += 1
        H = np.eye(nq) * (1.0 + EPS_REG)
        g = -step_ref
        C = np.vstack(rows)
        cl = np.array(lbs)
        cu = np.full(len(lbs), 1e20)
        box_lo = np.maximum(lo - q, -dq_max)
        box_hi = np.minimum(hi - q, dq_max)

        qp = proxsuite.proxqp.dense.QP(nq, 0, len(lbs), True)
        qp.init(H, g, None, None, C, cl, cu, box_lo, box_hi)
        qp.solve()
        dq = np.array(qp.results.x)
        q = np.clip(q + dq, lo, hi)
        safe[i] = q
        max_dev = max(max_dev, np.max(np.abs(q - traj[i])))

    report = {
        "frames_with_active_constraints": n_active_frames,
        "max_deviation_rad": float(max_dev),
        "min_pair_distance_seen_m": float(min_dist_seen),
    }
    return safe, report


def check_min_distance(traj, model, step=5, urdf=URDF_PATH):
    """Post-check: minimum cross-arm distance over the trajectory."""
    data = model.createData()
    gm = build_cross_arm_geometry(model, urdf)
    gd = gm.createData()
    dmin, bad = np.inf, 0
    for i in range(0, len(traj), step):
        pin.computeDistances(model, data, gm, gd, traj[i])
        d = min(gd.distanceResults[k].min_distance
                for k in range(len(gm.collisionPairs)))
        dmin = min(dmin, d)
        if d < 0:
            bad += 1
    return dmin, bad


def main():
    parser = argparse.ArgumentParser(description="QP self-collision filter")
    parser.add_argument("--traj", required=True, help="Trajectory JSON (in-place)")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    with open(args.traj) as f:
        dance = json.load(f)
    traj = np.array(dance["keyframes"])
    model = pin.buildModelFromUrdf(URDF_PATH)

    dmin, bad = check_min_distance(traj, model)
    print(f"Before: min cross-arm distance {dmin*100:.1f} cm, "
          f"{bad} sampled frames in penetration")
    if args.check_only:
        return

    safe, report = enforce_self_collision(traj, model)
    print(f"QP filter: {report['frames_with_active_constraints']} frames had "
          f"active constraints, max deviation "
          f"{np.degrees(report['max_deviation_rad']):.1f} deg")

    dmin, bad = check_min_distance(safe, model)
    print(f"After: min cross-arm distance {dmin*100:.1f} cm, "
          f"{bad} sampled frames in penetration")

    dance["keyframes"] = safe.tolist()
    with open(args.traj, "w") as f:
        json.dump(dance, f, indent=2)
    print(f"Saved (in-place): {args.traj}")


if __name__ == "__main__":
    main()
