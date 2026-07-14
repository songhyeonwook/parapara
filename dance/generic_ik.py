#!/usr/bin/env python3
"""
Robot-generic closed-form arm/wrist retargeting (Paden-Kahan based).
====================================================================
Replaces the OpenArm-v2-specific hand-derived formulas with solvers that
read the kinematic structure (joint axes at neutral, rest direction
vectors) directly from the URDF. Works for any 7-DoF arm whose first two
joints orient the upper arm, joints 3-4 orient the forearm, and joints
5-7 orient the hand — including chains with link offsets (direction
mapping is exact regardless of where the axes are located, because
rotations act on directions independently of axis position; product of
exponentials with world axes at the neutral configuration).

Building blocks:
  pk1(axis, v_from, v_to)      angle about one axis aligning projections
  pk2_dir(a1, a2, v0, target)  Rot(a1,x) Rot(a2,y) v0 = target, <=2 sols

Arm candidates:   (q1,q2) = pk2_dir(a1, a2, u0, u)      [+ 2pi twins]
                  (q3,q4) = pk2_dir(a3, a4, w0, R12^T f)
Wrist decompose:  (q5,q6) = pk2_dir(a5, a6, a7, R_rel a7)
                  q7      = pk1(a7, ., .) from the residual rotation
"""
import numpy as np
import pinocchio as pin

_AX = {"JointModelRX": [1.0, 0, 0], "JointModelRY": [0, 1.0, 0],
       "JointModelRZ": [0, 0, 1.0]}

ROBOTS = {
    "v1": "/home/shw/pinocchio/openarm_description/assets/robot/openarm_v1.0/urdf/example/v1.urdf",
    "v2": "/home/shw/pinocchio/openarm_description/assets/robot/openarm_v2.0/urdf/example/v2.urdf",
}


def rot(axis, th):
    """Rodrigues rotation matrix about a unit axis."""
    a = np.asarray(axis, dtype=float)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def pk1(axis, v_from, v_to):
    """Angle about `axis` rotating v_from's normal component onto v_to's.

    Returns (theta, residual): residual is the mismatch of the axis
    components (0 if the alignment is exactly achievable).
    """
    a = np.asarray(axis, dtype=float)
    u = v_from - a * (a @ v_from)
    v = v_to - a * (a @ v_to)
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-9 or nv < 1e-9:
        return 0.0, 0.0
    th = float(np.arctan2(a @ np.cross(u, v), u @ v))
    residual = abs(float(a @ v_from - a @ v_to))
    return th, residual


def pk2_dir(a1, a2, v0, t):
    """Solve Rot(a1, x) Rot(a2, y) v0 = t for unit direction vectors.

    Returns a list of (x, y, residual). residual > 0 when t is outside
    the reachable cone (the closest attainable y is used).
    """
    a1 = np.asarray(a1, float)
    a2 = np.asarray(a2, float)
    v0 = np.asarray(v0, float)
    t = np.asarray(t, float)
    # a1 . Rot(a2,y) v0 = A cos y + B sin y + C  must equal  a1 . t
    A = float(a1 @ v0 - (a1 @ a2) * (a2 @ v0))
    B = float(a1 @ np.cross(a2, v0))
    C = float((a1 @ a2) * (a2 @ v0))
    D = float(a1 @ t) - C
    R = np.hypot(A, B)
    sols = []
    if R < 1e-9:
        ys = [0.0]
        res0 = abs(D)
    else:
        r = np.clip(D / R, -1.0, 1.0)
        res0 = max(0.0, abs(D) - R)
        phi = np.arctan2(B, A)
        d = np.arccos(r)
        ys = [phi + d, phi - d]
    for y in ys:
        v = rot(a2, y) @ v0
        x, res1 = pk1(a1, v, t)
        sols.append((float(x), float(np.arctan2(np.sin(y), np.cos(y))),
                     res0 + res1))
    return sols


class RobotConfig:
    """Kinematic description read from the URDF at neutral pose."""

    _cache = {}

    def __init__(self, urdf_path):
        self.urdf = urdf_path
        m = pin.buildModelFromUrdf(urdf_path)
        self.model = m
        d = m.createData()
        pin.forwardKinematics(m, d, pin.neutral(m))
        self.side = {}
        for side in ("left", "right"):
            jid = [m.getJointId(f"openarm_{side}_joint{k}") for k in range(1, 8)]
            cols = [j - 1 for j in jid]
            axes = []
            for j in jid:
                jm = m.joints[j]
                local = _AX.get(jm.shortname())
                if local is None:
                    local = np.array(jm.extract().axis)
                axes.append(d.oMi[j].rotation @ np.asarray(local, float))
            p2 = d.oMi[jid[1]].translation
            p4 = d.oMi[jid[3]].translation
            p6 = d.oMi[jid[5]].translation
            p7 = d.oMi[jid[6]].translation
            fj1 = m.getJointId(f"openarm_{side}_finger_joint1")
            fj2 = m.getJointId(f"openarm_{side}_finger_joint2")
            tip = 0.5 * (d.oMi[fj1].translation + d.oMi[fj2].translation)
            palm_l = _AX.get(m.joints[fj1].shortname())
            if palm_l is None:
                palm_l = np.array(m.joints[fj1].extract().axis)
            self.side[side] = {
                "cols": cols,
                "axes": [a / np.linalg.norm(a) for a in axes],
                "u0": (p4 - p2) / np.linalg.norm(p4 - p2),
                "w0": (p6 - p4) / np.linalg.norm(p6 - p4),
                "h0": (tip - p7) / max(np.linalg.norm(tip - p7), 1e-9),
                "palm0": d.oMi[fj1].rotation @ np.asarray(palm_l, float),
                "R4n": np.array(d.oMi[jid[3]].rotation),   # forearm frame at neutral
                "lo": np.array([m.lowerPositionLimit[c] for c in cols]),
                "hi": np.array([m.upperPositionLimit[c] for c in cols]),
            }

    @classmethod
    def get(cls, name_or_path):
        path = ROBOTS.get(name_or_path, name_or_path)
        if path not in cls._cache:
            cls._cache[path] = cls(path)
        return cls._cache[path]


def _viol(x, lo, hi):
    return max(0.0, lo - x) + max(0.0, x - hi)


def _arm_dirs(cfg, side, q4vec, q_buf, data):
    s = cfg.side[side]
    for k in range(4):
        q_buf[s["cols"][k]] = q4vec[k]
    pin.forwardKinematics(cfg.model, data, q_buf)
    m = cfg.model
    jid = s.get("_jid")
    if jid is None:
        jid = [m.getJointId(f"openarm_{side}_joint{k}") for k in (2, 4, 6)]
        s["_jid"] = jid
    p2 = data.oMi[jid[0]].translation
    p4 = data.oMi[jid[1]].translation
    p6 = data.oMi[jid[2]].translation
    u = (p4 - p2) / np.linalg.norm(p4 - p2)
    f = (p6 - p4) / max(np.linalg.norm(p6 - p4), 1e-9)
    return u, f


def refine_arm(q4vec, u_t, f_t, side, cfg, iters=6):
    """Damped Gauss-Newton polish on the EXACT FK direction residuals.

    The PK closed form assumes concentric axes; chains with link offsets
    (OpenArm v1: elbow 3.1 cm / wrist 3.8 cm off-axis) leave a ~8-10 deg
    direction error which this removes. Cheap: 4 params, finite-diff
    Jacobian, runs only on keyframe candidates.
    """
    data = cfg.model.createData()
    q_buf = pin.neutral(cfg.model)
    q = np.asarray(q4vec, float).copy()
    eps = 1e-5
    for _ in range(iters):
        u, f = _arm_dirs(cfg, side, q, q_buf, data)
        r = np.concatenate([u - u_t, f - f_t])
        if np.linalg.norm(r) < 1e-7:
            break
        J = np.zeros((6, 4))
        for k in range(4):
            qk = q.copy()
            qk[k] += eps
            u2, f2 = _arm_dirs(cfg, side, qk, q_buf, data)
            J[:, k] = (np.concatenate([u2 - u_t, f2 - f_t]) - r) / eps
        dq = np.linalg.solve(J.T @ J + 1e-8 * np.eye(4), -J.T @ r)
        q = q + np.clip(dq, -0.5, 0.5)
    return q


def arm_candidates(u, f, side, cfg):
    """All (q1..q4, cost) candidates mapping upper-arm/forearm directions.

    Same interface/cost philosophy as the old analytic_arm_candidates:
    limit violations (elbow-plane q3 weighted lower), over-rotation style
    penalty on q1, plus PK residuals for unreachable directions.
    Returned q is CLIPPED to limits; the cost prices the violation.
    """
    s = cfg.side[side]
    a1, a2, a3, a4 = s["axes"][:4]
    lo, hi = s["lo"], s["hi"]
    out = []
    for q1b, q2b, res12 in pk2_dir(a1, a2, s["u0"], u):
        for dq1 in (0.0, -2 * np.pi, 2 * np.pi):
            q1 = q1b + dq1
            for dq2 in (0.0, -2 * np.pi, 2 * np.pi):
                q2 = q2b + dq2
                if _viol(q1, lo[0], hi[0]) > 2.5 or _viol(q2, lo[1], hi[1]) > 2.5:
                    continue
                R12 = rot(a1, q1b) @ rot(a2, q2b)
                g = R12.T @ f
                for q3, q4, res34 in pk2_dir(a3, a4, s["w0"], g):
                    qr = refine_arm(np.array([q1, q2, q3, q4]), u, f, side, cfg)
                    cost = (3.0 * (_viol(qr[0], lo[0], hi[0]) + _viol(qr[1], lo[1], hi[1]))
                            + 1.0 * _viol(qr[2], lo[2], hi[2])
                            + 3.0 * _viol(qr[3], lo[3], hi[3])
                            + 10.0 * max(0.0, abs(qr[0]) - 2.0)
                            + 5.0 * (res12 + res34))
                    out.append((np.clip(qr, lo[:4], hi[:4]), float(cost)))
    return out


def hand_rotation_target(h, p, side, cfg):
    """Desired hand rotation D: D h0 = h, D palm0(perp) = p(perp)."""
    s = cfg.side[side]
    h0, p0 = s["h0"], s["palm0"]
    p0p = p0 - (p0 @ h0) * h0
    p0p /= np.linalg.norm(p0p)
    pp = p - (p @ h) * h
    n = np.linalg.norm(pp)
    if n < 1e-6:
        return None
    pp /= n
    B0 = np.column_stack([h0, p0p, np.cross(h0, p0p)])
    B1 = np.column_stack([h, pp, np.cross(h, pp)])
    return B1 @ B0.T


def wrist_angles_generic(R_fore, R_d, side, cfg, q_prev3):
    """Decompose R_fore^T R_d into rotations about axes a5, a6, a7.

    (q5,q6) orient a7; q7 is the residual rotation about a7. Branch
    closest to q_prev3 wins; roll-like angles are seam-unwrapped.
    """
    s = cfg.side[side]
    a5, a6, a7 = s["axes"][4:7]
    lo, hi = s["lo"][4:7], s["hi"][4:7]
    R_rel = R_fore.T @ R_d
    best = None
    for q5, q6, res in pk2_dir(a5, a6, a7, R_rel @ a7):
        R56 = rot(a5, q5) @ rot(a6, q6)
        R7 = R56.T @ R_rel
        ref = s["h0"] - a7 * (a7 @ s["h0"])
        if np.linalg.norm(ref) < 1e-6:
            ref = np.cross(a7, [1.0, 0, 0])
        q7, _ = pk1(a7, ref, R7 @ ref)
        q = np.array([q5, q6, q7])
        for k in range(3):
            q[k] += 2 * np.pi * np.round((q_prev3[k] - q[k]) / (2 * np.pi))
        score = res * 5.0 + np.sum(np.abs(q - q_prev3)) \
            + 3.0 * sum(_viol(q[k], lo[k], hi[k]) for k in range(3))
        if best is None or score < best[0]:
            best = (score, q)
    return np.clip(best[1], lo, hi)


def human_hand_vectors(sc, i, side_u, source="hands"):
    """Hand direction + palm normal from human landmarks (robot frame).

    Mirrors the old hand_frame_from_landmarks landmark handling but
    returns raw vectors; pair with hand_rotation_target(...) which knows
    the robot's own rest-hand convention.
    """
    if source == "hands":
        wr = sc[f"{side_u}_HAND_WRIST"][i]
        idx = sc[f"{side_u}_HAND_INDEX_MCP"][i]
        pnk = sc[f"{side_u}_HAND_PINKY_MCP"][i]
    else:
        wr = sc[f"{side_u}_WRIST"][i]
        idx = sc[f"{side_u}_INDEX"][i]
        pnk = sc[f"{side_u}_PINKY"][i]

    def mp2rob(d):
        return np.array([-d[2], d[0], -d[1]])

    v_i = mp2rob(idx - wr)
    v_p = mp2rob(pnk - wr)
    h = 0.5 * (v_i + v_p)
    hand_len = float(np.linalg.norm(h))
    if hand_len < 1e-6:
        return None, None, 0.0
    h = h / hand_len
    p = np.cross(v_i, v_p) if side_u == "LEFT" else np.cross(v_p, v_i)
    n = np.linalg.norm(p)
    if n < 1e-9:
        return None, None, hand_len
    return h, p / n, hand_len
