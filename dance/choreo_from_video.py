#!/usr/bin/env python3
"""
Video-mined choreography: extract the actual routine from a dance video.
========================================================================
Instead of frame-by-frame retargeting, this mines the KEY POSES of the
routine from the skeleton data (moments where the arms briefly settle =
local minima of limb angular speed — para para "hits" a pose on every
beat) and rebuilds the dance from those poses with the choreography
machinery: analytic angles -> smoothstep on the original rhythm
(time-scaled for the robot) -> velocity clamp -> QP collision filter.

Result: the same routine as the video, but beat-snapped and clean.

Usage:
    python3 choreo_from_video.py --coords video/parapara3_coordinates.txt
"""
import argparse
import json
import os
import sys
import numpy as np
import pinocchio as pin
from scipy.signal import butter, filtfilt, find_peaks

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from retarget_dance import read_skeleton_coordinates, preprocess_coordinates
from retarget_dance_v2 import (analytic_arm_candidates, limb_directions,
                               hand_frame_from_landmarks, wrist_angles,
                               URDF_PATH)
from collision_qp import enforce_self_collision, check_min_distance

FPS = 60.0


def detect_pose_keyframes(sc, n, fps):
    """Frames where the limb directions momentarily settle (pose hits)."""
    speed = np.zeros(n)
    prev = None
    for i in range(n):
        vecs = []
        for S in ("LEFT", "RIGHT"):
            u, f = limb_directions(sc, i, S)
            vecs.append(u); vecs.append(f)
        vecs = np.array(vecs)
        if prev is not None:
            dots = np.clip(np.sum(vecs * prev, axis=1), -1, 1)
            speed[i] = np.sum(np.arccos(dots))
        prev = vecs
    # smooth the speed signal a little
    b, a = butter(2, 3.0 / (0.5 * fps), btype="low")
    speed_s = filtfilt(b, a, speed)
    # pose hits = local minima, at least ~0.35 s apart
    peaks, _ = find_peaks(-speed_s, distance=int(0.35 * fps))
    keys = [0] + [int(p) for p in peaks if p > int(0.2 * fps)]
    if n - 1 - keys[-1] > int(0.3 * fps):
        keys.append(n - 1)
    return keys, speed_s


def main():
    parser = argparse.ArgumentParser(description="Mine choreography keyframes from video skeleton data")
    parser.add_argument("--coords", default="/home/shw/pinocchio/video/parapara3_coordinates.txt",
                        help="ORIGINAL-speed coordinate log")
    parser.add_argument("--output", default="/home/shw/pinocchio/output/parapara_video_choreo_trajectory.json")
    parser.add_argument("--tempo-scale", type=float, default=3.0,
                        help="Slow the routine down by this factor for the robot")
    parser.add_argument("--use-world", action="store_true",
                        help="Use MediaPipe world landmarks instead of the "
                             "more accurate 2.5D image-space landmarks")
    args = parser.parse_args()

    use_2d = not args.use_world
    aspect = 1.0
    if use_2d:
        # x in the log is normalized by video WIDTH, y by HEIGHT: rescale x
        # (and z, which shares x's scale) by w/h so the axes are isotropic.
        stem = os.path.basename(args.coords).replace("_coordinates.txt", "")
        video = os.path.join(os.path.dirname(args.coords), f"{stem}.webm")
        if os.path.exists(video):
            import cv2
            cap = cv2.VideoCapture(video)
            aspect = cap.get(cv2.CAP_PROP_FRAME_WIDTH) / cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            cap.release()
        print(f"Direction source: 2.5D image landmarks (aspect w/h = {aspect:.3f})")
    coords = read_skeleton_coordinates(args.coords, use_2d=use_2d, aspect=aspect)
    frames = sorted(coords.keys())
    n = len(frames)

    body = ["LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_ELBOW", "RIGHT_ELBOW",
            "LEFT_WRIST", "RIGHT_WRIST"]
    hm = [f"{s}_HAND_{p}" for s in ("LEFT", "RIGHT")
          for p in ("WRIST", "INDEX_MCP", "PINKY_MCP")]
    # original-speed data: cutoff scaled up vs the 3x-slowed default
    sc = preprocess_coordinates(coords, frames, body, fc=1.8, max_step=0.25)
    have_hands = sum(1 for f in frames if all(x in coords[f] for x in hm)) > 0.5 * n
    if have_hands:
        for name in hm:                      # forward/back-fill gaps
            last = None
            for f in frames:
                if name in coords[f]: last = coords[f][name]
                elif last is not None: coords[f][name] = last
            for f in reversed(frames):
                if name in coords[f]: last = coords[f][name]
                elif last is not None: coords[f][name] = last
        sc.update(preprocess_coordinates(coords, frames, hm, fc=1.8, max_step=0.25))

    keys, speed = detect_pose_keyframes(sc, n, FPS)
    print(f"{n} frames -> {len(keys)} pose keyframes "
          f"(video times: {[round(k/FPS,2) for k in keys[:12]]}...)")

    # --- convert keyframe poses to joint vectors ---
    # Shoulder branch per keyframe is chosen GLOBALLY with a Viterbi pass:
    # node cost = limit violations + over-the-top style penalty, edge cost
    # = joint-space distance between consecutive keyframes. This avoids the
    # greedy hysteresis trap (arm wrapping backwards over the top) and
    # giant transitions between incompatible branch representations.
    model = pin.buildModelFromUrdf(URDF_PATH)
    data = model.createData()
    cols = {s: [model.getJointId(f"openarm_{s}_joint{k}") - 1 for k in range(1, 8)]
            for s in ("left", "right")}
    j4id = {s: model.getJointId(f"openarm_{s}_joint4") for s in ("left", "right")}

    W_TRANS = 1.0
    arm_q = {}
    for side, S in (("left", "LEFT"), ("right", "RIGHT")):
        cands = []
        for k in keys:
            u, f = limb_directions(sc, k, S)
            cands.append(analytic_arm_candidates(u, f, side))
        # Viterbi over keyframes
        cost = [c for _, c in cands[0]]
        back = [[-1] * len(cands[0])]
        for t in range(1, len(keys)):
            new_cost, bk = [], []
            for qc, ic in cands[t]:
                best, arg = np.inf, -1
                for p, (qp, _) in enumerate(cands[t - 1]):
                    e = cost[p] + W_TRANS * np.sum(np.abs(qc[:3] - qp[:3]))
                    if e < best:
                        best, arg = e, p
                new_cost.append(best + ic)
                bk.append(arg)
            cost = new_cost
            back.append(bk)
        idx = int(np.argmin(cost))
        path = [idx]
        for t in range(len(keys) - 1, 0, -1):
            idx = back[t][idx]
            path.insert(0, idx)
        arm_q[side] = [cands[t][path[t]][0] for t in range(len(keys))]

    q = pin.neutral(model)
    prev3 = {"left": np.zeros(3), "right": np.zeros(3)}
    key_q = []
    for t, k in enumerate(keys):
        for side, S in (("left", "LEFT"), ("right", "RIGHT")):
            c = cols[side]
            for j in range(4):
                q[c[j]] = np.clip(arm_q[side][t][j], model.lowerPositionLimit[c[j]],
                                  model.upperPositionLimit[c[j]])
            if have_hands:
                R_d, hl = hand_frame_from_landmarks(sc, k, S, "hands")
                if R_d is not None and hl > 0.04:
                    pin.forwardKinematics(model, data, q)
                    q567 = wrist_angles(data.oMi[j4id[side]].rotation, R_d,
                                        side, prev3[side])
                    prev3[side] = q567.copy()
                    for j, v in enumerate(q567):
                        q[c[4 + j]] = v
        key_q.append(q.copy())

    # --- rebuild on the video's own rhythm, time-scaled for the robot ---
    key_t = [k / FPS * args.tempo_scale for k in keys]
    total = key_t[-1]
    m_frames = int(total * FPS)
    traj = np.zeros((m_frames, model.nq))
    seg = 0
    for i in range(m_frames):
        ti = i / FPS
        while seg < len(key_t) - 2 and ti >= key_t[seg + 1]:
            seg += 1
        s = (ti - key_t[seg]) / max(key_t[seg + 1] - key_t[seg], 1e-6)
        s = np.clip(s, 0, 1)
        s = s * s * (3 - 2 * s)
        traj[i] = (1 - s) * key_q[seg] + s * key_q[seg + 1]

    # light smoothing + velocity clamp (keep the para para snap)
    b, a = butter(2, 2.5 / (0.5 * FPS), btype="low")
    for j in range(model.nq):
        traj[:, j] = filtfilt(b, a, traj[:, j])
    MAX_DQ = 0.045
    for i in range(1, m_frames):
        traj[i] = traj[i - 1] + np.clip(traj[i] - traj[i - 1], -MAX_DQ, MAX_DQ)
    d = np.abs(np.diff(traj, axis=0))
    print(f"max joint step {np.degrees(d.max()):.2f} deg/frame")

    # loop blend back to the first pose
    n_blend = int(1.2 * FPS)
    t = np.linspace(0, 1, n_blend + 1)[1:]
    s = t * t * (3 - 2 * t)
    blend = traj[-1][None] * (1 - s[:, None]) + traj[0][None] * s[:, None]
    traj = np.vstack([traj, blend])

    traj, report = enforce_self_collision(traj, model, verbose=False)
    dmin, bad = check_min_distance(traj, model, step=2)
    print(f"collision filter: active {report['frames_with_active_constraints']} frames, "
          f"min cross-arm distance {dmin*100:.1f} cm ({bad} penetrating)")

    with open(args.output, "w") as f:
        json.dump({
            "dance_name": f"video_mined_choreo_x{args.tempo_scale:.0f}",
            "keyframes": traj.tolist(),
            "transition_time": 1.0 / FPS,
            "loop": True,
        }, f, indent=2)
    print(f"Saved {len(traj)} keyframes ({len(traj)/FPS:.1f}s loop) -> {args.output}")
    print("KEYS_VIDEO_FRAMES=" + ",".join(str(k) for k in keys))


if __name__ == "__main__":
    main()
