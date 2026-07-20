#!/usr/bin/env python3
"""
Dense position-tracking IK retargeter for clean generated motion (Kimodo).

The analytic Paden-Kahan retargeter reaches limb *directions* but picks
discrete branches and flips sign at elbow/shoulder singularities, so a
smooth human dance comes out with the elbow snapping the wrong way. For
clean, low-noise input a warm-started damped-least-squares IK that tracks
the elbow AND wrist *positions* is continuous by construction, stays away
from awkward configurations (nullspace posture bias), and needs no median/
velocity-clamp post-hoc distortion.

Per frame, per arm:
  q1..q4  : damped LS tracking [elbow_pos; wrist_pos] (targets built from
            the human unit limb directions scaled to the robot's own link
            lengths, so directions are preserved exactly).
  q5..q7  : wrist orientation from the human hand frame (reuses the
            generic wrist decomposition).
"""
import numpy as np
import pinocchio as pin

from retarget_dance import read_skeleton_coordinates, preprocess_coordinates
from retarget_dance_v2 import mp2rob
from generic_ik import (RobotConfig, ROBOTS, wrist_angles_generic,
                        hand_rotation_target, human_hand_vectors)

FPS = 60.0


def _arm_geom(cfg, model, data, side):
    """Robot shoulder position + upper-arm / forearm link lengths (neutral)."""
    J = [model.getJointId(f"openarm_{side}_joint{k}") for k in range(1, 8)]
    pin.forwardKinematics(model, data, pin.neutral(model))
    p2 = np.array(data.oMi[J[1]].translation)   # shoulder (joint2)
    p4 = np.array(data.oMi[J[3]].translation)   # elbow (joint4)
    p6 = np.array(data.oMi[J[5]].translation)   # wrist (joint6)
    return J, p2, np.linalg.norm(p4 - p2), np.linalg.norm(p6 - p4)


def _ik_arm_positions(model, data, J, cols, q, p_elbow_t, p_wrist_t,
                      lo, hi, q_rest, iters=30, lam=0.06, k_post=0.02):
    """Damped LS on q1..q4 tracking elbow+wrist positions (warm start q).

    Returns (q, wrist_residual_m)."""
    c4 = cols[:4]
    res = np.inf
    for _ in range(iters):
        pin.forwardKinematics(model, data, q)
        pin.computeJointJacobians(model, data, q)
        pe = np.array(data.oMi[J[3]].translation)
        pw = np.array(data.oMi[J[5]].translation)
        Je = pin.getJointJacobian(model, data, J[3],
                                  pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:3]
        Jw = pin.getJointJacobian(model, data, J[5],
                                  pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:3]
        Js = np.vstack([Je[:, c4], Jw[:, c4]])          # 6 x 4
        err = np.concatenate([p_elbow_t - pe, p_wrist_t - pw])
        res = float(np.linalg.norm(p_wrist_t - pw))
        JJt = Js @ Js.T + (lam ** 2) * np.eye(6)
        dq = Js.T @ np.linalg.solve(JJt, err)
        # nullspace posture bias toward q_rest (keeps configs natural)
        Nproj = np.eye(4) - np.linalg.pinv(Js) @ Js
        dq += k_post * Nproj @ (q_rest - q[c4])
        for i, cc in enumerate(c4):
            q[cc] = np.clip(q[cc] + dq[i], lo[cc], hi[cc])
    return q, res


def _solve_arm(model, data, J, cols, q_warm, p_el, p_wr, lo, hi,
               p_el_prev=None, p_wr_prev=None):
    """Warm-start IK. If it gets trapped in a bad local minimum (large
    residual) on a fast pose change, walk the target in from the previous
    (reachable) target via homotopy sub-steps so the arm follows a
    CONTINUOUS path into the new basin instead of jumping branches."""
    q = q_warm.copy()
    q, res = _ik_arm_positions(model, data, J, cols, q, p_el, p_wr, lo, hi,
                               np.zeros(4))
    if res > 0.03 and p_el_prev is not None:
        q = q_warm.copy()
        for a in np.linspace(0.25, 1.0, 4):
            pe = (1 - a) * p_el_prev + a * p_el
            pw = (1 - a) * p_wr_prev + a * p_wr
            q, res = _ik_arm_positions(model, data, J, cols, q, pe, pw,
                                       lo, hi, np.zeros(4))
    return q, res


def retarget_ik_dense(coords_path, robot="v1", stride=2):
    """Return per-key (q_full) list + keys + model for clean input."""
    cfg = RobotConfig.get(robot)
    model = cfg.model
    data = model.createData()
    lo, hi = model.lowerPositionLimit, model.upperPositionLimit

    coords = read_skeleton_coordinates(coords_path, use_2d=False, aspect=1.0)
    frames = sorted(coords.keys())
    n = len(frames)
    body = ["LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_ELBOW", "RIGHT_ELBOW",
            "LEFT_WRIST", "RIGHT_WRIST"]
    hm = [f"{s}_HAND_{p}" for s in ("LEFT", "RIGHT")
          for p in ("WRIST", "INDEX_MCP", "PINKY_MCP")]
    sc = preprocess_coordinates(coords, frames, body, fc=1.8, max_step=0.25)
    have_hands = sum(1 for f in frames
                     if all(x in coords[f] for x in hm)) > 0.5 * n
    if have_hands:
        for name in hm:
            last = None
            for f in frames:
                if name in coords[f]:
                    last = coords[f][name]
                elif last is not None:
                    coords[f][name] = last
            for f in reversed(frames):
                if name in coords[f]:
                    last = coords[f][name]
                elif last is not None:
                    coords[f][name] = last
        sc.update(preprocess_coordinates(coords, frames, hm, fc=1.8,
                                         max_step=0.25))

    geom = {}
    for side in ("left", "right"):
        J, p2, Lu, Lf = _arm_geom(cfg, model, data, side)
        geom[side] = dict(J=J, p2=p2, Lu=Lu, Lf=Lf,
                          cols=cfg.side[side]["cols"])

    j4id = {s: model.getJointId(f"openarm_{s}_joint4")
            for s in ("left", "right")}
    keys = list(range(0, n, int(stride)))
    if keys[-1] != n - 1:
        keys.append(n - 1)

    q = pin.neutral(model)
    prev3 = {"left": np.zeros(3), "right": np.zeros(3)}
    prev_t = {"left": None, "right": None}
    key_q = []
    for k in keys:
        for side, S in (("left", "LEFT"), ("right", "RIGHT")):
            g = geom[side]
            sh = mp2rob(sc[f"{S}_SHOULDER"][k])
            el = mp2rob(sc[f"{S}_ELBOW"][k])
            wr = mp2rob(sc[f"{S}_WRIST"][k])
            u = el - sh
            u /= np.linalg.norm(u) + 1e-9
            f = wr - el
            f /= np.linalg.norm(f) + 1e-9
            p_el_t = g["p2"] + g["Lu"] * u
            p_wr_t = p_el_t + g["Lf"] * f
            pep, pwp = (prev_t[side] if prev_t[side] else (None, None))
            q, _ = _solve_arm(model, data, g["J"], g["cols"], q,
                              p_el_t, p_wr_t, lo, hi, pep, pwp)
            prev_t[side] = (p_el_t, p_wr_t)
            if have_hands:
                h, p_n, hl = human_hand_vectors(sc, k, S, "hands")
                if h is not None and hl > 0.04:
                    R_d = hand_rotation_target(h, p_n, side, cfg)
                    if R_d is not None:
                        pin.forwardKinematics(model, data, q)
                        R_f = (np.array(data.oMi[j4id[side]].rotation)
                               @ cfg.side[side]["R4n"].T)
                        q567 = wrist_angles_generic(R_f, R_d, side, cfg,
                                                    prev3[side])
                        prev3[side] = q567.copy()
                        for j, v in enumerate(q567):
                            q[g["cols"][4 + j]] = v
        key_q.append(q.copy())
    return keys, key_q, model, ROBOTS[robot]
