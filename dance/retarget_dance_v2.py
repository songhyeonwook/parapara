#!/usr/bin/env python3
"""
Geometric Dance Retargeting v2 (literature-informed)
====================================================
Replaces the 18-DoF whole-body IK of retarget_dance.py with a per-arm
geometric approach, following:

  - "Multi-Humanoid Robot Arm Motion Imitation and Collaboration Based on
    Improved Retargeting" (Biomimetics 2025): compute arm joint angles
    geometrically from shoulder/elbow/wrist vectors, then refine with a
    small constrained solve — preserves the human arm *configuration*
    instead of only chasing end-effector positions.
  - "Olaf: Bringing an Animated Character to Life in the Physical World"
    (Disney Research, arXiv 2512.16705): enforce hardware limits offline —
    joint-limit margins, velocity clamping, acceleration-aware smoothing.

Why this fixes the flailing arms:
  The old pipeline solved one 12D position task over all 18 joints with a
  nullspace posture pull toward Gemini keyframes. Near singular poses the
  solver hopped IK branches and the wrist joints flailed to help reach
  position targets. Here each arm uses ONLY its 4 proximal joints
  (shoulder x3 + elbow), seeded from analytic angles, so the robot pose
  mirrors the human pose by construction and cannot branch-jump.

Pipeline:
  1. Load + despike + Butterworth-filter skeleton coordinates (reused)
  2. Human limb direction vectors -> robot frame
  3. Analytic elbow flexion (arccos of segment vectors) as seed
  4. Per-arm 4-DoF damped-least-squares IK on elbow+wrist positions
  5. Velocity clamp (rad/frame) -> zero-phase Butterworth -> limit margins
  6. Append loop-closure blend so looped playback doesn't snap
  7. Save trajectory JSON (same format as before)
"""
import os
import sys
import json
import argparse
import numpy as np
import pinocchio as pin
from scipy.signal import butter, filtfilt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from retarget_dance import read_skeleton_coordinates, preprocess_coordinates

URDF_PATH = "/home/shw/pinocchio/openarm_description/assets/robot/openarm_v2.0/urdf/example/v2.urdf"

# Robot geometry (from URDF at neutral pose)
L1 = 0.220   # shoulder(joint2) -> elbow(joint4)
L2 = 0.216   # elbow(joint4) -> wrist(joint6)
SHOULDER = {"left": np.array([0.0, 0.154, 0.698]),
            "right": np.array([0.0, -0.154, 0.698])}

FPS = 60.0
MAX_DQ_PER_FRAME = 0.035     # ~2.1 rad/s velocity clamp (Olaf: respect actuator limits)
LIMIT_MARGIN = 0.1           # rad, Olaf-style margin from hard joint limits
LOOP_BLEND_SEC = 1.5         # loop-closure blend duration


def mp2rob(d):
    """MediaPipe world -> robot base frame (x fwd, y left, z up)."""
    return np.array([-d[2], d[0], -d[1]])


def limb_directions(smooth_coords, i, side):
    """Unit direction vectors of upper arm and forearm in robot frame."""
    sh = smooth_coords[f"{side}_SHOULDER"][i]
    el = smooth_coords[f"{side}_ELBOW"][i]
    wr = smooth_coords[f"{side}_WRIST"][i]
    u = mp2rob(el - sh)
    f = mp2rob(wr - el)
    u /= (np.linalg.norm(u) + 1e-9)
    f /= (np.linalg.norm(f) + 1e-9)
    return u, f


def analytic_arm_angles(u, f, side, q_prev4):
    """Closed-form joint angles (q1..q4) from human limb directions.

    Kinematic chain (both arms): joint1 about ±y, joint2 about -x,
    joint3 about -z, joint4 about -y; upper arm rest direction (0,0,-1).
    With phi1 = q1 (left) / -q1 (right):
        u = ( -cos(q2) sin(phi1), -sin(q2), -cos(q2) cos(phi1) )
    q3 aligns the elbow axis with the human arm-plane normal n = u x f,
    so that positive elbow flexion q4 = arccos(u.f) reproduces the forearm.
    Branch selection is explicit (closest to previous frame) -> no IK
    branch jumping, per the geometric method of the Biomimetics 2025 paper.
    """
    sgn = 1.0 if side == "left" else -1.0
    phi1_prev = sgn * q_prev4[0]
    q2_prev, q3_prev = q_prev4[1], q_prev4[2]

    # limits for scoring (q1 limit mapped into phi1 space)
    if side == "left":
        phi1_lim = (-3.49, 1.40)
        q2_lim = (-3.32, 0.17)
    else:
        phi1_lim = (-3.49, 1.40)   # right q1 in [-1.40, 3.49], phi1 = -q1
        q2_lim = (-0.17, 3.32)     # right q2 in [-0.17, 3.32]
    q3_lim = (-1.57, 1.57)

    def viol(x, lim):
        return max(0.0, lim[0] - x) + max(0.0, x - lim[1])

    def angdiff(a, b):
        return abs((a - b + np.pi) % (2 * np.pi) - np.pi)

    # --- elbow flexion (branch-independent) ---
    q4 = float(np.arccos(np.clip(u @ f, -1.0, 1.0)))
    cross = np.cross(u, f)
    nrm = np.linalg.norm(cross)
    n = cross / nrm if nrm > 1e-3 else None
    plane_ok = (q4 >= 0.3) and (n is not None)

    # --- shoulder branches; score by limit violation + continuity ---
    # The sin equation has two mathematical branches (cos(q2) >= 0 and < 0),
    # and each angle also has a 2*pi-shifted twin. Both joint1 and joint2
    # span ranges wider than pi (e.g. left q2 in [-3.32, 0.17]), so the
    # in-limit representation of an arms-up pose can be the shifted twin
    # (q2 = -pi instead of +pi). Enumerate all and let the score decide.
    s2 = np.clip(-u[1], -1.0, 1.0)
    q2_a = np.arcsin(s2)                                   # cos(q2) >= 0
    q2_cands = (q2_a, np.pi - q2_a, -np.pi - q2_a)         # + cos(q2) < 0 twins
    best = None
    for q2c in q2_cands:
        c2 = np.cos(q2c)
        if abs(c2) < 1e-6:
            phi1_base = phi1_prev              # arm along +-y: phi1 undefined
        elif c2 > 0:
            phi1_base = float(np.arctan2(-u[0], -u[2]))
        else:
            phi1_base = float(np.arctan2(u[0], u[2]))
        for phi1 in (phi1_base, phi1_base - 2 * np.pi, phi1_base + 2 * np.pi):
            if plane_ok:
                cph, sph = np.cos(phi1), np.sin(phi1)
                s2v = np.sin(q2c)
                # elbow axis = A cos(q3) + B sin(q3), A,B orthonormal
                A = np.array([s2v * sph, -c2, s2v * cph])  # R1 R2 (0,-1,0)
                B = np.array([-cph, 0.0, sph])             # R1 R2 (-1,0,0)
                q3 = float(np.arctan2(n @ B, n @ A))
            else:
                # near-straight arm: plane normal is noise -> hold previous
                q3 = q3_prev
            # Style: humans raise arms laterally (large q2), not by swinging
            # them sagittally over the top (|phi1| near pi), which reads as
            # the arm bending backwards. Treat |phi1| > 2.0 as a soft limit.
            # q1/q2 violations distort the whole upper-arm direction when
            # clipped, but a q3 violation only tilts the elbow-bend plane —
            # weight it lower, or the solver picks a backwards-wrapped arm
            # just to keep the forearm plane exact.
            style = 3.0 * viol(phi1, (-2.0, 2.0))
            score = (3.0 * (viol(phi1, phi1_lim) + viol(q2c, q2_lim))
                     + 1.0 * viol(q3, q3_lim)
                     + angdiff(phi1, phi1_prev) + angdiff(q2c, q2_prev) + angdiff(q3, q3_prev)
                     + style)
            if best is None or score < best[0]:
                best = (score, phi1, q2c, q3)

    _, phi1, q2, q3 = best
    # q3 outside its +-90deg range cannot be reached; pin it to the limit
    # endpoint nearest the previous commanded value so the atan2 +-pi seam
    # cannot flip the sign between consecutive frames (hysteresis).
    if q3 < q3_lim[0] or q3 > q3_lim[1]:
        q3 = min(q3_lim, key=lambda e: abs(e - q3_prev))
    return np.array([sgn * phi1, q2, q3, q4])


def hand_frame_from_landmarks(smooth_coords, i, side_u, source="pose"):
    """Desired hand rotation (robot base frame) from MediaPipe hand landmarks.

    source="hands": dedicated MediaPipe Hands model (21-point, stable) —
    wrist/knuckles come from {SIDE}_HAND_* joints (hand-centered metric
    frame; only differences are used, so the offset is irrelevant).
    source="pose": coarse hand points of the Pose model (fallback).

    Hand direction h: wrist -> midpoint(index, pinky) knuckles.
    Palm normal p: cross of the two knuckle vectors (mirrored per side so
    both hands use a consistent convention).
    Returns (R_d, hand_len). R_d maps the rest hand axes to the desired
    ones: rest hand direction (0,0,-1) -> h, rest palm axis (-1,0,0) -> p.
    """
    if source == "hands":
        wr = smooth_coords[f"{side_u}_HAND_WRIST"][i]
        idx = smooth_coords[f"{side_u}_HAND_INDEX_MCP"][i]
        pnk = smooth_coords[f"{side_u}_HAND_PINKY_MCP"][i]
    else:
        wr = smooth_coords[f"{side_u}_WRIST"][i]
        idx = smooth_coords[f"{side_u}_INDEX"][i]
        pnk = smooth_coords[f"{side_u}_PINKY"][i]
    v_i = mp2rob(idx - wr)
    v_p = mp2rob(pnk - wr)
    h = 0.5 * (v_i + v_p)
    hand_len = np.linalg.norm(h)
    if hand_len < 1e-6:
        return None, 0.0
    h = h / hand_len
    p = np.cross(v_i, v_p) if side_u == "LEFT" else np.cross(v_p, v_i)
    nrm = np.linalg.norm(p)
    if nrm < 1e-9:
        return None, hand_len
    p = p / nrm
    # orthonormalize palm axis against hand direction
    p = p - (p @ h) * h
    nrm = np.linalg.norm(p)
    if nrm < 1e-6:
        return None, hand_len
    p = p / nrm
    col_z = -h                      # image of rest +z
    col_x = -p                      # image of rest +x (rest palm axis is -x)
    col_y = np.cross(col_z, col_x)
    return np.column_stack([col_x, col_y, col_z]), hand_len


def wrist_angles(R4, R_d, side, q_prev3):
    """Decompose the desired hand rotation into wrist joints (q5, q6, q7).

    In the forearm (joint4) frame the wrist chain is
        R_rel = R_z(-q5) * R_y(-+q6) * R_x(q7)     (left: -q6, right: +q6)
    which is a ZYX Euler decomposition:
        beta = -asin(R31), alpha = atan2(R21, R11), gamma = atan2(R32, R33)
    Roll angles (q5, q7) are unwrapped toward the previous frame before
    clipping so the atan2 +-pi seam cannot flip them between frames.
    """
    R = R4.T @ R_d
    beta = -np.arcsin(np.clip(R[2, 0], -1.0, 1.0))
    if abs(abs(beta) - np.pi / 2) < 0.05:          # gimbal lock: hold previous
        return q_prev3.copy()
    alpha = np.arctan2(R[1, 0], R[0, 0])
    gamma = np.arctan2(R[2, 1], R[2, 2])
    q5 = -alpha
    q6 = -beta if side == "left" else beta
    q7 = gamma

    out = np.array([q5, q6, q7])
    lims = np.array([1.57, 0.78, 1.57])
    for k in (0, 2):                               # roll seam continuity
        out[k] += 2 * np.pi * np.round((q_prev3[k] - out[k]) / (2 * np.pi))
    return np.clip(out, -lims, lims)


def analytic_arm_candidates(u, f, side):
    """All shoulder-branch candidates for one pose, with intrinsic cost.

    Returns a list of (q14, cost) where cost covers joint-limit violations
    and the over-the-top style penalty but NOT continuity — callers that
    know the whole sequence (keyframe choreography) can pick the branch
    per keyframe globally (Viterbi) instead of greedily.
    """
    sgn = 1.0 if side == "left" else -1.0
    phi1_lim = (-3.49, 1.40)
    q2_lim = (-3.32, 0.17) if side == "left" else (-0.17, 3.32)
    q3_lim = (-1.57, 1.57)

    def viol(x, lim):
        return max(0.0, lim[0] - x) + max(0.0, x - lim[1])

    q4 = float(np.arccos(np.clip(u @ f, -1.0, 1.0)))
    cross = np.cross(u, f)
    nrm = np.linalg.norm(cross)
    n = cross / nrm if (nrm > 1e-3 and q4 >= 0.3) else None

    s2 = np.clip(-u[1], -1.0, 1.0)
    q2_a = np.arcsin(s2)
    cands = []
    for q2c in (q2_a, np.pi - q2_a, -np.pi - q2_a):
        c2 = np.cos(q2c)
        if abs(c2) < 1e-6:
            continue
        base = float(np.arctan2(-u[0], -u[2])) if c2 > 0 else float(np.arctan2(u[0], u[2]))
        for phi1 in (base, base - 2 * np.pi, base + 2 * np.pi):
            if n is not None:
                s2v = np.sin(q2c)
                A = np.array([s2v * np.sin(phi1), -c2, s2v * np.cos(phi1)])
                B = np.array([-np.cos(phi1), 0.0, np.sin(phi1)])
                q3 = float(np.arctan2(n @ B, n @ A))
            else:
                q3 = 0.0
            # Style weight 10: an over-the-top shoulder (|phi1| > 2) reads
            # as the arm bending backwards — worth paying considerable
            # transition cost to avoid, so it must dominate the ~4-5 rad of
            # joint distance a branch switch typically costs in the Viterbi.
            cost = (3.0 * (viol(phi1, phi1_lim) + viol(q2c, q2_lim))
                    + 1.0 * viol(q3, q3_lim)
                    + 10.0 * viol(phi1, (-2.0, 2.0)))
            # Return the CLIPPED configuration: violations are already
            # priced into the cost, and transition costs must reflect the
            # actually commanded joints, not the unreachable ideal.
            q14 = np.array([sgn * np.clip(phi1, *phi1_lim),
                            np.clip(q2c, *q2_lim),
                            np.clip(q3, *q3_lim),
                            np.clip(q4, 0.0, 2.44)])
            cands.append((q14, cost))
    return cands


def solve_arm_frame(model, data, q, side, t_elbow, t_wrist, q4_seed, iters=20):
    """Damped-least-squares IK restricted to one arm's joints 1-4.

    6 constraints (elbow + wrist positions), 4 DoF -> least-squares fit that
    matches the human arm plane and elbow bend as closely as possible.
    """
    jids = [model.getJointId(f"openarm_{side}_joint{k}") for k in range(1, 5)]
    cols = [j - 1 for j in jids]           # nq == nv, 1-DoF joints
    elbow_jid = jids[3]                    # joint4 frame sits at the elbow
    wrist_jid = model.getJointId(f"openarm_{side}_joint6")

    # Analytic elbow seed keeps the solver on the human-like branch
    q[cols[3]] = q4_seed

    damp = 1e-4
    W = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])   # wrist matters more visually
    for _ in range(iters):
        pin.forwardKinematics(model, data, q)
        pin.computeJointJacobians(model, data, q)
        p_e = data.oMi[elbow_jid].translation
        p_w = data.oMi[wrist_jid].translation
        err = np.hstack([t_elbow - p_e, t_wrist - p_w])
        if np.linalg.norm(err) < 1e-4:
            break
        J_e = pin.getJointJacobian(model, data, elbow_jid,
                                   pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:3, cols]
        J_w = pin.getJointJacobian(model, data, wrist_jid,
                                   pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:3, cols]
        J = (W[:, None] ** 0.5) * np.vstack([J_e, J_w])   # 6 x 4, weighted
        dq = np.linalg.solve(J.T @ J + damp * np.eye(4), J.T @ (np.sqrt(W) * err))
        for c, k in zip(cols, range(4)):
            q[c] = np.clip(q[c] + 0.5 * dq[k],
                           model.lowerPositionLimit[c], model.upperPositionLimit[c])
    return q


def retarget(smooth_coords, n_frames, model, data):
    """Stage 3-4: analytic arm angles + LS polish + analytic wrist angles."""
    q = pin.neutral(model)
    traj = np.zeros((n_frames, model.nq))
    q_prev4 = {"left": np.zeros(4), "right": np.zeros(4)}
    q_prev3 = {"left": np.zeros(3), "right": np.zeros(3)}
    cols = {s: [model.getJointId(f"openarm_{s}_joint{k}") - 1 for k in range(1, 5)]
            for s in ("left", "right")}
    wcols = {s: [model.getJointId(f"openarm_{s}_joint{k}") - 1 for k in (5, 6, 7)]
             for s in ("left", "right")}
    j4id = {s: model.getJointId(f"openarm_{s}_joint4") for s in ("left", "right")}
    if "LEFT_HAND_WRIST" in smooth_coords:
        hand_source = "hands"          # dedicated MediaPipe Hands model
    elif "LEFT_INDEX" in smooth_coords:
        hand_source = "pose"           # coarse Pose hand points (fallback)
    else:
        hand_source = None
    has_hands = hand_source is not None
    if has_hands:
        print(f"  Wrist retargeting source: {hand_source}")

    print(f"  Retargeting {n_frames} frames (arm + wrist analytic)...")
    for i in range(n_frames):
        if i % 200 == 0:
            print(f"    frame {i}/{n_frames}")
        for side_l, side_u in (("left", "LEFT"), ("right", "RIGHT")):
            u, f = limb_directions(smooth_coords, i, side_u)
            q14 = analytic_arm_angles(u, f, side_l, q_prev4[side_l])
            for k, (c, val) in enumerate(zip(cols[side_l], q14)):
                q14[k] = np.clip(val, model.lowerPositionLimit[c],
                                 model.upperPositionLimit[c])
                q[c] = q14[k]
            q_prev4[side_l] = q14.copy()       # continuity on commanded angles
            # Short least-squares polish only when limits forced a deviation
            t_elbow = SHOULDER[side_l] + L1 * u
            t_wrist = t_elbow + L2 * f
            q = solve_arm_frame(model, data, q, side_l, t_elbow, t_wrist,
                                q[cols[side_l][3]], iters=8)
            # Wrist (q5, q6, q7) from hand landmarks, if available
            if has_hands:
                R_d, hand_len = hand_frame_from_landmarks(smooth_coords, i,
                                                          side_u, hand_source)
                if R_d is not None and hand_len > 0.04:
                    pin.forwardKinematics(model, data, q)
                    R4 = data.oMi[j4id[side_l]].rotation
                    q567 = wrist_angles(R4, R_d, side_l, q_prev3[side_l])
                else:
                    q567 = q_prev3[side_l].copy()   # hand too small/degenerate
                q_prev3[side_l] = q567.copy()
                for c, val in zip(wcols[side_l], q567):
                    q[c] = val
        traj[i] = q

    return traj


def postprocess(traj, model, fc=1.0, wrist_cols=(), fc_wrist=1.0):
    """Stage 5: velocity clamp -> zero-phase low-pass -> joint-limit margin."""
    n, nq = traj.shape

    # Velocity clamp (per frame, per joint)
    clamped = traj.copy()
    for i in range(1, n):
        step = np.clip(clamped[i] - clamped[i - 1], -MAX_DQ_PER_FRAME, MAX_DQ_PER_FRAME)
        clamped[i] = clamped[i - 1] + step

    # Zero-phase Butterworth (wrist joints keep more high-frequency detail)
    b, a = butter(2, fc / (0.5 * FPS), btype="low")
    bw, aw = butter(2, fc_wrist / (0.5 * FPS), btype="low")
    smooth = np.zeros_like(clamped)
    for j in range(nq):
        if j in wrist_cols:
            smooth[:, j] = filtfilt(bw, aw, clamped[:, j])
        else:
            smooth[:, j] = filtfilt(b, a, clamped[:, j])

    # Joint limits with margin (elbow lower limit 0.0 kept as-is: a slightly
    # bent elbow is natural; margin only where the range allows it)
    lo = model.lowerPositionLimit.copy()
    hi = model.upperPositionLimit.copy()
    wide = (hi - lo) > 4 * LIMIT_MARGIN
    lo[wide] += LIMIT_MARGIN
    hi[wide] -= LIMIT_MARGIN
    return np.clip(smooth, lo, hi)


def append_loop_blend(traj):
    """Stage 6: smoothstep blend from last frame back to the first."""
    n_blend = int(LOOP_BLEND_SEC * FPS)
    t = np.linspace(0, 1, n_blend + 1)[1:]
    s = t * t * (3 - 2 * t)                       # smoothstep
    blend = traj[-1][None, :] * (1 - s[:, None]) + traj[0][None, :] * s[:, None]
    return np.vstack([traj, blend])


def main():
    parser = argparse.ArgumentParser(description="Geometric dance retargeting v2")
    parser.add_argument("--coords", default="/home/shw/pinocchio/video/Screencast_skeleton_coordinates_slowed_2x.txt")
    parser.add_argument("--output", default="/home/shw/pinocchio/output/dance_trajectory_geometric.json")
    parser.add_argument("--cutoff", type=float, default=1.0, help="Joint low-pass cutoff (Hz)")
    parser.add_argument("--no-collision-qp", action="store_true",
                        help="Skip the QP self-collision filter stage")
    args = parser.parse_args()

    print("STAGE 1-2: Load + despike + filter skeleton coordinates")
    coords_by_frame = read_skeleton_coordinates(args.coords)
    frames = sorted(coords_by_frame.keys())
    n_frames = len(frames)
    body_names = ["LEFT_SHOULDER", "RIGHT_SHOULDER",
                  "LEFT_ELBOW", "RIGHT_ELBOW",
                  "LEFT_WRIST", "RIGHT_WRIST"]
    pose_hand_names = ["LEFT_INDEX", "RIGHT_INDEX", "LEFT_PINKY", "RIGHT_PINKY"]
    hm_names = [f"{s}_HAND_{p}" for s in ("LEFT", "RIGHT")
                for p in ("WRIST", "INDEX_MCP", "PINKY_MCP")]
    # Despike threshold: fast dances genuinely move 10-20 cm/frame (parapara
    # p90 = 18 cm), while MediaPipe glitches are 60cm+ teleports. The old
    # 1 cm clamp lagged so far behind fast moves that arm-up poses never
    # arrived in the data. The Butterworth stage handles the small noise.
    despike = 0.25
    smooth_coords = preprocess_coordinates(coords_by_frame, frames, body_names,
                                           max_step=despike)

    # Prefer the dedicated MediaPipe Hands landmarks when present.
    # A hand can be undetected in some frames: forward/back-fill those.
    n_have = sum(1 for f in frames if all(n in coords_by_frame[f] for n in hm_names))
    if n_have > 0.5 * n_frames:
        for name in hm_names:
            last = None
            for f in frames:
                if name in coords_by_frame[f]:
                    last = coords_by_frame[f][name]
                elif last is not None:
                    coords_by_frame[f][name] = last
            for f in reversed(frames):            # back-fill the head
                if name in coords_by_frame[f]:
                    last = coords_by_frame[f][name]
                elif last is not None:
                    coords_by_frame[f][name] = last
        smooth_coords.update(preprocess_coordinates(
            coords_by_frame, frames, hm_names, max_step=despike))
        print(f"  MediaPipe Hands landmarks found ({n_have}/{n_frames} frames)"
              " -> wrist retargeting from dedicated hand model.")
    elif all(n in coords_by_frame[frames[0]] for n in pose_hand_names):
        # Pose-model hand points are very jittery (15-22 deg/frame at p90 on
        # a 6-8 cm hand vector): keep the strong body filtering on them.
        smooth_coords.update(preprocess_coordinates(
            coords_by_frame, frames, pose_hand_names))
        print("  Pose hand landmarks found -> wrist retargeting (fallback).")
    print(f"  {n_frames} frames.")

    model = pin.buildModelFromUrdf(URDF_PATH)
    data = model.createData()

    print("STAGE 3-4: Geometric retargeting")
    raw = retarget(smooth_coords, n_frames, model, data)
    d_raw = np.abs(np.diff(raw, axis=0))
    print(f"  raw max joint step: {np.degrees(d_raw.max()):.2f} deg/frame")

    print("STAGE 5: Velocity clamp + low-pass + limit margins")
    wrist_cols = tuple(model.getJointId(f"openarm_{s}_joint{k}") - 1
                       for s in ("left", "right") for k in (5, 6, 7))
    smooth = postprocess(raw, model, fc=args.cutoff, wrist_cols=wrist_cols)
    d_s = np.abs(np.diff(smooth, axis=0))
    print(f"  smoothed max joint step: {np.degrees(d_s.max()):.2f} deg/frame "
          f"(max vel {np.degrees(d_s.max()) * FPS:.0f} deg/s)")

    print("STAGE 6: Loop-closure blend")
    final = append_loop_blend(smooth)
    print(f"  wrap gap after blend: {np.degrees(np.abs(final[0] - final[-1]).max()):.2f} deg")

    if not args.no_collision_qp:
        print("STAGE 6.5: QP self-collision filter (WBC inequality constraints)")
        from collision_qp import enforce_self_collision, check_min_distance
        final, report = enforce_self_collision(final, model)
        dmin, bad = check_min_distance(final, model)
        print(f"  active on {report['frames_with_active_constraints']} frames, "
              f"max deviation {np.degrees(report['max_deviation_rad']):.1f} deg, "
              f"min cross-arm distance {dmin*100:.1f} cm ({bad} penetrating)")

    print(f"STAGE 7: Save -> {args.output}")
    with open(args.output, "w") as f:
        json.dump({
            "dance_name": "geometric_retarget_v2",
            "keyframes": final.tolist(),
            "transition_time": 1.0 / FPS,
            "loop": True,
        }, f, indent=2)
    print(f"  {len(final)} keyframes saved.")


if __name__ == "__main__":
    main()
