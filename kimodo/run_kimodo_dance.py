#!/usr/bin/env python3
"""
Text -> Kimodo motion -> OpenArm trajectory (no video needed). Run in the
`wbc` env AFTER generating an npz with kimodo_gen and converting it via
kimodo_to_coords.py.

Two paths:
  --dense (default): retarget EVERY frame (Viterbi branch continuity) and
    parameterize it as continuous motion at the source frame rate, only
    globally time-scaling if a joint would exceed its velocity limit. This
    faithfully reproduces clean generated choreography. The beat-based
    pose-hit path turns smooth Kimodo motion into a few held poses.
  --no-dense: original sparse pose-hit mining + rhythm retiming (for
    beat-structured video sources).

  python run_kimodo_dance.py --coords ../video/kimodo_parapara_..._coordinates.txt \
      --name kimodo_parapara [--vel-scale 1.0] [--stride 2]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/home/shw/pinocchio/dance")


def build_dense(coords_path, robot, vel_scale, stride, smooth_hz=6.0):
    """Continuous position-tracking IK -> velocity-feasible trajectory.

    Warm-started damped-LS IK (ik_dense) is continuous by construction, so
    no median/branch-flip cleanup is needed; a light low-pass plus a
    velocity clamp keep it feasible at the source timing.
    """
    from scipy.signal import butter, filtfilt
    from collision_qp import enforce_self_collision
    from ik_dense import retarget_ik_dense, FPS

    keys, key_q, model, urdf = retarget_ik_dense(coords_path, robot=robot,
                                                 stride=stride)
    Q = np.array([np.asarray(q) for q in key_q])          # [K, nq]
    t_src = np.array(keys) / FPS

    # resample strided keys onto a uniform source-FPS grid
    t_uni = np.arange(t_src[0], t_src[-1], 1.0 / FPS)
    Qu = np.empty((len(t_uni), Q.shape[1]))
    for j in range(Q.shape[1]):
        Qu[:, j] = np.interp(t_uni, t_src, Q[:, j])

    # light zero-phase low-pass (IK is already smooth; removes tiny ripple)
    if len(Qu) > 15:
        b, a = butter(2, smooth_hz / (0.5 * FPS), btype="low")
        for j in range(Qu.shape[1]):
            Qu[:, j] = filtfilt(b, a, Qu[:, j])

    # velocity feasibility at the original timing (forward+backward clamp)
    vlim = np.maximum(np.asarray(model.velocityLimit) * vel_scale, 0.1)
    max_step = vlim / FPS
    for _ in range(2):
        for i in range(1, len(Qu)):
            Qu[i] = Qu[i - 1] + np.clip(Qu[i] - Qu[i - 1], -max_step, max_step)
        for i in range(len(Qu) - 2, -1, -1):
            Qu[i] = Qu[i + 1] + np.clip(Qu[i] - Qu[i + 1], -max_step, max_step)
    peak = float(np.max(np.abs(np.diff(Qu, axis=0)) * FPS)) if len(Qu) > 1 else 0
    safe, rep = enforce_self_collision(Qu, model, verbose=False,
                                       dq_max=vlim / FPS, urdf=urdf)
    rep = dict(rep) if isinstance(rep, dict) else {}
    rep.update({"n_keys": len(keys), "frames": len(safe),
                "duration_s": round(len(safe) / FPS, 1),
                "speed_ratio": 1.0,
                "peak_joint_vel_rad_s": round(peak, 2)})
    return safe, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coords", required=True)
    ap.add_argument("--name", default="kimodo_dance")
    ap.add_argument("--robot", choices=["v1", "v2"], default="v1")
    ap.add_argument("--vel-scale", type=float, default=1.0)
    ap.add_argument("--stride", type=int, default=2,
                    help="dense: retarget every k-th source frame")
    ap.add_argument("--dense", dest="dense", action="store_true", default=True)
    ap.add_argument("--no-dense", dest="dense", action="store_false")
    # sparse-path (beat) options, used only with --no-dense
    ap.add_argument("--tempo", choices=["match", "rhythm"], default="match")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--effort", action="store_true")
    ap.add_argument("--effort-gain", type=float, default=0.6)
    ap.add_argument("--space", action="store_true")
    args = ap.parse_args()

    from pipeline2 import OUT_DIR, QA_DIR, quality_gate, retarget_retime

    in_rep, problems = quality_gate(args.coords)
    if problems:
        print("[GATE-D FAILED]", "; ".join(problems))
        sys.exit(2)

    traj_out = f"{OUT_DIR}/{args.name}_trajectory.json"
    if args.dense:
        print(f"[E] dense retarget (stride {args.stride}) + vel-scale + "
              f"collision QP")
        traj, out_rep = build_dense(args.coords, args.robot, args.vel_scale,
                                    args.stride)
        with open(traj_out, "w") as f:
            json.dump({"dance_name": args.name, "keyframes": traj.tolist(),
                       "transition_time": 1.0 / 60.0, "loop": True}, f)
        print(f"[E] {json.dumps(out_rep)}")
        prob_e = []
    else:
        traj, keys, key_t_robot, out_rep, prob_e = retarget_retime(
            args.coords, traj_out, args.lam, tempo=args.tempo,
            vel_scale=args.vel_scale, effort=args.effort,
            effort_gain=args.effort_gain, space=args.space, robot=args.robot)

    os.makedirs(QA_DIR, exist_ok=True)
    with open(f"{QA_DIR}/{args.name}_qa.json", "w") as f:
        json.dump(dict(input=in_rep, trajectory=out_rep), f, indent=2)

    print("\n" + "=" * 60)
    print(f"trajectory : {traj_out}")
    print(f"play (RViz): ros2 launch openarm_description play_dance.launch.py "
          f"arm_type:=v10 trajectory_path:={traj_out}")
    if prob_e:
        print("[WARNINGS]", "; ".join(prob_e))


if __name__ == "__main__":
    main()
