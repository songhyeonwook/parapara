#!/usr/bin/env python3
"""
Para Para choreography generator for OpenArm v2.0
==================================================
Synthesizes a classic eurobeat para para routine (Night-of-Fire style:
sweeps, diagonal points, chest rolls, overhead V) directly as data —
no video input. Poses are authored as human-style limb DIRECTION vectors
(upper arm u, forearm f, in the robot base frame: x fwd, y left, z up)
and converted to joint angles with the same analytic mapping used by the
video retargeter, then interpolated on a beat grid, low-pass smoothed,
and passed through the QP self-collision filter.

Para para style notes (sources: Wikipedia/Eurobeat wiki): upper-body
only, fast angular arm moves synchronized to a four-on-the-floor beat
(~150-158 BPM), one move per 1-2 beats, lower body static.
"""
import json
import numpy as np
import pinocchio as pin
from scipy.signal import butter, filtfilt

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from retarget_dance_v2 import analytic_arm_angles, URDF_PATH
from collision_qp import enforce_self_collision, check_min_distance

FPS = 60.0
BPM = 150.0
SPB = 60.0 / BPM                  # seconds per beat
OUTPUT = "/home/shw/pinocchio/output/parapara_choreo_trajectory.json"


def _n(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------
# Pose vocabulary: (u, f, wrist[q5,q6,q7]) per arm. Mirrors are built
# automatically for the left arm (y flipped) when a pose is symmetric.
# ---------------------------------------------------------------------
def P(u, f, wrist=(0.0, 0.0, 0.0)):
    return (_n(u), _n(f), np.array(wrist))


def mirror(pose):
    u, f, w = pose
    return (_n(u * np.array([1, -1, 1])), _n(f * np.array([1, -1, 1])),
            w * np.array([-1, 1, -1]))


# Right-arm poses (left = mirror unless stated)
DOWN       = P((0.05, -0.25, -0.97), (0.10, -0.20, -0.97))
OUT        = P((0.05, -1.00, -0.05), (0.05, -1.00, -0.05))
UP_V       = P((0.05, -0.50, 0.86), (0.05, -0.45, 0.89))
UP_POINT   = P((0.10, -0.15, 0.98), (0.10, -0.10, 0.99))
CHEST      = P((0.05, -0.90, -0.40), (0.75, 0.60, 0.20))     # elbow out, hand to chest
CROSS      = P((0.25, -0.60, -0.75), (0.55, 0.80, 0.20))     # forearm across body
PUSH_FRONT = P((0.55, -0.45, -0.70), (0.95, -0.10, 0.25))    # palm pushes forward
DIAG_UP    = P((0.15, -0.75, 0.64), (0.15, -0.70, 0.70))     # point to upper corner
DIAG_DOWN  = P((0.15, -0.80, -0.58), (0.15, -0.85, -0.50))
ROLL_A     = P((0.30, -0.55, -0.78), (0.80, 0.35, 0.48))     # chest roll phase 1
ROLL_B     = P((0.35, -0.60, -0.72), (0.70, 0.10, -0.70))    # chest roll phase 2
WAVE_OUT   = P((0.05, -1.00, 0.00), (0.10, -0.95, 0.30), (0.0, 0.5, 0.0))
WAVE_OUT2  = P((0.05, -1.00, 0.00), (0.10, -0.99, -0.10), (0.0, -0.5, 0.0))

# ---------------------------------------------------------------------
# Routine: (beats, right_pose, left_pose). 2 beats/move = classic tempo.
# ---------------------------------------------------------------------
ROUTINE = [
    (2, DOWN,       mirror(DOWN)),        # rest
    (2, OUT,        mirror(OUT)),         # sweep open
    (2, UP_V,       mirror(UP_V)),        # overhead V
    (2, OUT,        mirror(OUT)),         # back to horizontal
    (2, CROSS,      mirror(CROSS)),       # cross in front of chest
    (2, OUT,        mirror(OUT)),         # fling open
    (2, DIAG_UP,    mirror(CHEST)),       # R points up-diag, L at chest
    (2, CHEST,      mirror(DIAG_UP)),     # switch sides
    (2, DIAG_UP,    mirror(DIAG_UP)),     # both to corners
    (2, PUSH_FRONT, mirror(PUSH_FRONT)),  # double push forward
    (1, ROLL_A,     mirror(ROLL_B)),      # chest roll (alternating phases)
    (1, ROLL_B,     mirror(ROLL_A)),
    (1, ROLL_A,     mirror(ROLL_B)),
    (1, ROLL_B,     mirror(ROLL_A)),
    (2, WAVE_OUT,   mirror(WAVE_OUT)),    # arms out, wrist wave up
    (2, WAVE_OUT2,  mirror(WAVE_OUT2)),   # wrist wave down
    (2, UP_POINT,   mirror(UP_POINT)),    # both point straight up
    (2, DIAG_DOWN,  mirror(DIAG_DOWN)),   # sweep to low corners
    (2, DOWN,       mirror(DOWN)),        # home (loops seamlessly)
]


def pose_to_q(model, pose_r, pose_l, q_prev, prev4):
    """Convert one (right, left) direction pose to a full q vector."""
    q = q_prev.copy()
    cols = {s: [model.getJointId(f"openarm_{s}_joint{k}") - 1 for k in range(1, 8)]
            for s in ("left", "right")}
    for side, (u, f, wrist) in (("right", pose_r), ("left", pose_l)):
        q14 = analytic_arm_angles(u, f, side, prev4[side])
        c = cols[side]
        for k in range(4):
            q[c[k]] = np.clip(q14[k], model.lowerPositionLimit[c[k]],
                              model.upperPositionLimit[c[k]])
        prev4[side] = np.array([q[c[0]], q[c[1]], q[c[2]], q[c[3]]])
        for k, wv in enumerate(wrist):
            q[c[4 + k]] = np.clip(wv, model.lowerPositionLimit[c[4 + k]],
                                  model.upperPositionLimit[c[4 + k]])
    return q


def main():
    model = pin.buildModelFromUrdf(URDF_PATH)

    # 1) keyframes on the beat grid
    prev4 = {"left": np.zeros(4), "right": np.zeros(4)}
    q = pin.neutral(model)
    key_q, key_t = [], []
    t = 0.0
    for beats, pr, pl in ROUTINE:
        q = pose_to_q(model, pr, pl, q, prev4)
        key_q.append(q.copy())
        key_t.append(t)
        t += beats * SPB
    key_q.append(key_q[0].copy())          # close the loop
    key_t.append(t)
    print(f"Routine: {len(ROUTINE)} moves, {t:.1f}s per loop @ {BPM:.0f} BPM")

    # 2) dense 60 fps trajectory, smoothstep between keyframes (snappy
    #    but C1-continuous — para para moves are angular, not floaty)
    n = int(t * FPS)
    traj = np.zeros((n, model.nq))
    seg = 0
    for i in range(n):
        ti = i / FPS
        while ti >= key_t[seg + 1]:
            seg += 1
        s = (ti - key_t[seg]) / (key_t[seg + 1] - key_t[seg])
        s = s * s * (3 - 2 * s)
        traj[i] = (1 - s) * key_q[seg] + s * key_q[seg + 1]

    # 3) light low-pass (keep the snap) + velocity clamp
    b, a = butter(2, 2.5 / (0.5 * FPS), btype="low")
    for j in range(model.nq):
        traj[:, j] = filtfilt(b, a, traj[:, j])
    MAX_DQ = 0.045                          # ~155 deg/s
    for i in range(1, n):
        traj[i] = traj[i - 1] + np.clip(traj[i] - traj[i - 1], -MAX_DQ, MAX_DQ)
    d = np.abs(np.diff(traj, axis=0))
    print(f"max joint step {np.degrees(d.max()):.2f} deg/frame "
          f"({np.degrees(d.max()) * FPS:.0f} deg/s)")

    # 4) QP self-collision filter (cross/roll moves bring the arms close)
    traj, report = enforce_self_collision(traj, model, verbose=False)
    dmin, bad = check_min_distance(traj, model, step=2)
    print(f"collision filter: active {report['frames_with_active_constraints']} frames, "
          f"min cross-arm distance {dmin*100:.1f} cm ({bad} penetrating)")

    with open(OUTPUT, "w") as f:
        json.dump({
            "dance_name": "parapara_choreo_150bpm",
            "keyframes": traj.tolist(),
            "transition_time": 1.0 / FPS,
            "loop": True,
        }, f, indent=2)
    print(f"Saved {len(traj)} keyframes -> {OUTPUT}")


if __name__ == "__main__":
    main()
