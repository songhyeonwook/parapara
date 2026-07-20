#!/usr/bin/env python3
"""
Video -> OpenArm dance, one command (GVHMR-based, production pipeline).
=======================================================================
Run inside the `wbc` conda env:

    python3 dance/pipeline2.py --video video/mydance.webm

Stages (all cached by video stem — rerun skips finished stages):
  A. Normalize video      any container/VFR/odd-size -> 60fps CFR even mp4
  B. GVHMR inference      (subprocess into the `gvhmr` conda env)
  C. SMPL-X -> CSV        gvhmr_to_coords.py adapter
  D. Input quality gate   limb-length sanity + direction jitter check
  E. Retarget + retime    pose-hit mining -> Viterbi -> rhythm QP
                          -> collision QP  ->  output/<stem>_trajectory.json
  F. QA report            metrics JSON + video-vs-robot strip (report/qa/)

Exit code != 0 if a gate fails, with the reason printed.
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

ROOT = "/home/shw/pinocchio"
GVHMR = f"{ROOT}/third_party/GVHMR"
VIDEO_DIR = f"{ROOT}/video"
OUT_DIR = f"{ROOT}/output"
QA_DIR = f"{ROOT}/report/qa"
sys.path.insert(0, f"{ROOT}/dance")

FPS = 60.0


def sh(cmd, **kw):
    print("  $", " ".join(str(c) for c in cmd))
    return subprocess.run(cmd, check=True, **kw)


def ffmpeg_exe():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


# ---------------- Stage A: normalize ----------------
def normalize_video(src, dst):
    """60fps CFR, even dims, height<=480, H.264 — safe for every later stage.

    480p is enough: GVHMR crops person boxes to 256px for inference, and
    long videos at higher resolutions OOM the 30GB-RAM preprocessing.
    """
    if os.path.exists(dst):
        print(f"[A] cached: {dst}")
        return
    print("[A] normalizing video (CFR 60fps, even dims, <=480p)")
    vf = "scale=-2:min(480\\,ih):force_divisible_by=2"
    sh([ffmpeg_exe(), "-y", "-i", src, "-vf", vf, "-r", "60",
        "-fps_mode", "cfr", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "18", "-an", dst],
       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# ---------------- Stage B/C: GVHMR + adapter ----------------
def run_gvhmr(norm_mp4, stem, coords_out):
    results = f"{GVHMR}/outputs/demo/{stem}/hmr4d_results.pt"
    env = dict(os.environ, TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")
    if not os.path.exists(results):
        print("[B] GVHMR inference (gvhmr env, GPU)")
        sh(["conda", "run", "--no-capture-output", "-n", "gvhmr", "python",
            "tools/demo/demo_norender.py", "--video", norm_mp4, "-s"],
           cwd=GVHMR, env=env)
    else:
        print(f"[B] cached: {results}")
    if not os.path.exists(coords_out):
        print("[C] SMPL-X -> coordinate CSV")
        sh(["conda", "run", "--no-capture-output", "-n", "gvhmr", "python",
            f"{ROOT}/dance/gvhmr_to_coords.py", "--results", results,
            "--video", norm_mp4, "--output", coords_out], cwd=GVHMR, env=env)
    else:
        print(f"[C] cached: {coords_out}")


# ---------------- Stage D: input quality gate ----------------
def quality_gate(coords_path):
    from retarget_dance import read_skeleton_coordinates
    coords = read_skeleton_coordinates(coords_path)
    frames = sorted(coords.keys())
    n = len(frames)
    report = {"n_frames": n}
    problems = []
    for a, b, name in (("LEFT_SHOULDER", "LEFT_ELBOW", "L_upper"),
                       ("RIGHT_SHOULDER", "RIGHT_ELBOW", "R_upper")):
        P = np.array([coords[f][b] - coords[f][a] for f in frames])
        L = np.linalg.norm(P, axis=1)
        D = P / (L[:, None] + 1e-9)
        jit = np.degrees(np.arccos(np.clip(np.sum(D[1:] * D[:-1], axis=1), -1, 1)))
        report[name] = {"len_cm": round(float(L.mean()) * 100, 1),
                        "len_cv_pct": round(float(L.std() / L.mean()) * 100, 2),
                        "jitter_p95_deg": round(float(np.percentile(jit, 95)), 2)}
        if not (0.15 < L.mean() < 0.40):
            problems.append(f"{name}: implausible length {L.mean()*100:.0f}cm")
        if np.percentile(jit, 95) > 15.0:
            problems.append(f"{name}: excessive jitter p95 "
                            f"{np.percentile(jit,95):.1f} deg/frame")
    print(f"[D] input gate: {json.dumps(report, ensure_ascii=False)}")
    return report, problems


# ---------------- Stage E: retarget + retime ----------------
def retarget_retime(coords_path, traj_out, lam, tempo="match", vel_scale=0.7,
                    effort=False, effort_gain=0.6, space=False, robot="v1",
                    key_stride=None):
    from retiming import (mine_keyposes, seg_min_scales, solve_retiming,
                          solve_match_tempo, build_trajectory, metrics,
                          measure_time_effort, effort_min_scales,
                          build_trajectory_effort)
    from collision_qp import enforce_self_collision, check_min_distance

    print(f"[E] pose-hit mining + Viterbi + retiming (tempo={tempo}) + collision QP")
    from generic_ik import ROBOTS
    urdf = ROBOTS[robot]
    keys, key_q, model = mine_keyposes(coords_path, 1.0, use_2d=False,
                                       space_vias=space, robot=robot,
                                       key_stride=key_stride)
    key_q = [np.asarray(q) for q in key_q]
    # per-joint URDF velocity limits (x0.7 safety) enable near-original tempo
    easings = None
    if effort:
        # LMA Time-effort: measure per-beat velocity profile shape from the
        # source wrists and reproduce it with per-segment Beta easings
        from retarget_dance import read_skeleton_coordinates
        c = read_skeleton_coordinates(coords_path)
        fr = sorted(c.keys())
        w = np.array([np.concatenate([c[f]["LEFT_WRIST"], c[f]["RIGHT_WRIST"]])
                      for f in fr])
        speed = np.linalg.norm(np.diff(w, axis=0), axis=1)
        efforts = measure_time_effort(speed, keys)
        tau, s_min, easings = effort_min_scales(keys, key_q, efforts, model,
                                                vel_scale=vel_scale, a_max=50.0,
                                                gain=effort_gain)
        tps = [e[0] for e in efforts]; pks = [e[1] for e in efforts]
        print(f"[E] time-effort: time-to-peak std {np.std(tps):.2f}, "
              f"peakedness mean {np.mean(pks):.2f} (source-matched easings)")
    else:
        tau, s_min = seg_min_scales(keys, key_q, model=model,
                                    vel_scale=vel_scale, a_max=50.0)
    if tempo == "match":
        x = solve_match_tempo(tau, s_min)
    else:
        x, _ = solve_retiming(tau, s_min, lam)
    D, T_tot = metrics(tau, x)
    src_dur = float(tau.sum())
    print(f"[E] source {src_dur:.1f}s -> playback {T_tot:.1f}s "
          f"(x{T_tot/src_dur:.2f}), segments at original speed: "
          f"{int((x < 1e-6).sum())}/{len(x)}")
    key_t_robot = np.concatenate([[0.0], np.cumsum(np.exp(x) * tau)])
    if effort:
        traj = build_trajectory_effort(keys, key_q, np.exp(x), easings, model)
    else:
        traj = build_trajectory(keys, key_q, np.exp(x), model)
    # per-joint step bound = per-joint URDF velocity limit: the collision
    # QP can then never push any joint past its own limit
    dq_max = np.maximum(np.asarray(model.velocityLimit) * vel_scale, 0.1) / FPS
    traj, rep = enforce_self_collision(traj, model, verbose=False,
                                       dq_max=dq_max, urdf=urdf)
    dmin, bad = check_min_distance(traj, model, step=3, urdf=urdf)

    d = np.abs(np.diff(traj, axis=0))
    # per-joint velocity check against URDF limits
    v_peak = d.max(axis=0) * FPS
    v_lim = np.asarray(model.velocityLimit)
    vel_viol = int((v_peak > v_lim).sum())
    c1l = model.getJointId("openarm_left_joint1") - 1
    c1r = model.getJointId("openarm_right_joint1") - 1
    overtop = int((np.abs(traj[:, c1l]) > 2.2).sum() + (np.abs(traj[:, c1r]) > 2.2).sum())

    with open(traj_out, "w") as f:
        json.dump({"dance_name": os.path.basename(traj_out).replace(".json", ""),
                   "keyframes": traj.tolist(), "transition_time": 1.0 / FPS,
                   "loop": True}, f)
    out_rep = {"robot": robot, "beats": len(tau), "tempo_mode": tempo,
               "source_s": round(src_dur, 1), "duration_s": round(T_tot, 1),
               "speed_ratio": round(T_tot / src_dur, 2),
               "rhythm_distortion": round(D, 3),
               "peak_joint_vel_rad_s": round(float(v_peak.max()), 2),
               "vel_limit_violations": vel_viol,
               "min_pair_dist_cm": round(dmin * 100, 1),
               "penetrating_frames": int(bad), "overtop_frames": overtop}
    print(f"[E] {json.dumps(out_rep)}")
    problems = []
    if bad > 0:
        problems.append(f"{bad} penetrating frames")
    if overtop > 0:
        problems.append(f"{overtop} over-the-top frames")
    if vel_viol > 0:
        problems.append(f"{vel_viol} joints exceed URDF velocity limit")
    return traj, keys, key_t_robot, out_rep, problems


# ---------------- Stage F: QA strip ----------------
def qa_strip(norm_mp4, traj, keys, key_t_robot, coords_path, stem, fidelity_out,
             robot="v1"):
    import cv2
    import pybullet as p
    import pybullet_data
    import pinocchio as pin
    from retarget_dance import read_skeleton_coordinates, preprocess_coordinates
    from retarget_dance_v2 import limb_directions
    from generic_ik import ROBOTS
    URDF_PATH = ROBOTS[robot]
    from retiming import seg_min_scales, solve_retiming, mine_keyposes  # noqa

    model = pin.buildModelFromUrdf(URDF_PATH)
    data = model.createData()
    cli = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    rid = p.loadURDF(URDF_PATH, useFixedBase=True)
    pb_idx, tr_idx = [], []
    for k in range(1, model.njoints):
        for j in range(p.getNumJoints(rid)):
            if p.getJointInfo(rid, j)[1].decode() == model.names[k]:
                pb_idx.append(j)
                tr_idx.append(k - 1)
                break
    vm = p.computeViewMatrix([1.7, 0, 0.65], [0, 0, 0.55], [0, 0, 1])
    pm = p.computeProjectionMatrixFOV(48, 1.0, 0.1, 5)

    # fidelity vs source directions (sampled at pose hits, robot at key times)
    coords = read_skeleton_coordinates(coords_path)
    frames = sorted(coords.keys())
    body = ["LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_ELBOW", "RIGHT_ELBOW",
            "LEFT_WRIST", "RIGHT_WRIST"]
    sc = preprocess_coordinates(coords, frames, body, fc=1.8, max_step=0.25)
    jid = {s: {k: model.getJointId(f'openarm_{s}_joint{k}') for k in (2, 4, 6)}
           for s in ('left', 'right')}

    errs = []
    import cv2 as _cv2
    cap = _cv2.VideoCapture(norm_mp4)
    picks = np.linspace(1, len(keys) - 2, 6).astype(int)
    cells = [(int(ki), keys[int(ki)]) for ki in picks]

    strip = []
    for ki, vi in cells:
        cap.set(_cv2.CAP_PROP_POS_FRAMES, vi)
        ok, vf = cap.read()
        if not ok:
            continue
        h, w = vf.shape[:2]
        vf = _cv2.resize(vf, (int(w * 300 / h), 300))
        ri = min(int(key_t_robot[ki] * FPS), len(traj) - 1)
        q = traj[ri]
        for pj, tj in zip(pb_idx, tr_idx):
            p.resetJointState(rid, pj, q[tj])
        _, _, rgb, _, _ = p.getCameraImage(300, 300, vm, pm, renderer=p.ER_TINY_RENDERER)
        rob = _cv2.cvtColor(np.array(rgb, dtype=np.uint8).reshape(300, 300, 4)[:, :, :3],
                            _cv2.COLOR_RGB2BGR)
        cell = np.hstack([vf, rob])
        _cv2.putText(cell, f"beat {ki} (t={vi/FPS:.1f}s)", (8, 24),
                     _cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        strip.append(cell)
        # fidelity at this key
        pin.forwardKinematics(model, data, q)
        for s, S in (('left', 'LEFT'), ('right', 'RIGHT')):
            u_h, f_h = limb_directions(sc, vi, S)
            p2 = data.oMi[jid[s][2]].translation
            p4 = data.oMi[jid[s][4]].translation
            p6 = data.oMi[jid[s][6]].translation
            u_r = (p4 - p2) / np.linalg.norm(p4 - p2)
            f_r = (p6 - p4) / (np.linalg.norm(p6 - p4) + 1e-9)
            errs.append(np.degrees(np.arccos(np.clip(u_h @ u_r, -1, 1))))
            errs.append(np.degrees(np.arccos(np.clip(f_h @ f_r, -1, 1))))
    cap.release()
    p.disconnect()
    maxw = max(c.shape[1] for c in strip)
    strip = [np.pad(c, ((0, 0), (0, maxw - c.shape[1]), (0, 0))) for c in strip]
    os.makedirs(QA_DIR, exist_ok=True)
    png = f"{QA_DIR}/{stem}_qa.png"
    _cv2.imwrite(png, np.vstack(strip))
    fid = {"dir_err_mean_deg": round(float(np.mean(errs)), 1),
           "dir_err_p95_deg": round(float(np.percentile(errs, 95)), 1),
           "qa_strip": png}
    print(f"[F] fidelity at pose hits: {json.dumps(fid)}")
    problems = []
    if np.mean(errs) > 30.0:
        problems.append(f"direction fidelity mean {np.mean(errs):.0f} deg > 30")
    fidelity_out.update(fid)
    return problems


def main():
    ap = argparse.ArgumentParser(description="Video -> OpenArm dance (GVHMR pipeline)")
    ap.add_argument("--video", required=True)
    ap.add_argument("--lam", type=float, default=1.0, help="rhythm-vs-duration tradeoff")
    ap.add_argument("--robot", choices=["v1", "v2"], default="v1",
                    help="target robot model (URDF kinematics/limits)")
    ap.add_argument("--tempo", choices=["match", "rhythm"], default="match",
                    help="match: play at original video speed where feasible; "
                         "rhythm: uniform-tempo tradeoff via --lam")
    ap.add_argument("--space", action="store_true",
                    help="preserve LMA Space effort (indirect/curved paths "
                         "via inserted via-point keys)")
    ap.add_argument("--effort-gain", type=float, default=0.6,
                    help="0=uniform easing (fast), 1=full source effort (slow)")
    ap.add_argument("--effort", action="store_true",
                    help="preserve LMA Time-effort (per-beat velocity "
                         "profile shape) instead of uniform smoothstep")
    ap.add_argument("--vel-scale", type=float, default=0.7,
                    help="fraction of URDF joint velocity limits to use "
                         "(1.0 for sim playback, <=0.7 for real hardware)")
    ap.add_argument("--skip-qa", action="store_true")
    args = ap.parse_args()

    stem = os.path.splitext(os.path.basename(args.video))[0].replace(" ", "_") + "_norm"
    norm_mp4 = f"{VIDEO_DIR}/{stem}.mp4"
    coords = f"{VIDEO_DIR}/{stem}_gvhmr_coordinates.txt"
    traj_out = f"{OUT_DIR}/{stem}_trajectory.json"

    normalize_video(args.video, norm_mp4)
    run_gvhmr(norm_mp4, stem, coords)
    in_rep, problems = quality_gate(coords)
    if problems:
        print("[GATE-D FAILED]", "; ".join(problems))
        sys.exit(2)
    traj, keys, key_t_robot, out_rep, prob_e = retarget_retime(
        coords, traj_out, args.lam, tempo=args.tempo,
        vel_scale=args.vel_scale, effort=args.effort,
        effort_gain=args.effort_gain, space=args.space, robot=args.robot)
    qa = dict(input=in_rep, trajectory=out_rep)
    prob_f = []
    if not args.skip_qa:
        prob_f = qa_strip(norm_mp4, traj, keys, key_t_robot, coords, stem, qa,
                          robot=args.robot)
    os.makedirs(QA_DIR, exist_ok=True)
    with open(f"{QA_DIR}/{stem}_qa.json", "w") as f:
        json.dump(qa, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print(f"trajectory : {traj_out}")
    print(f"qa report  : {QA_DIR}/{stem}_qa.json / _qa.png")
    print(f"play (RViz): ros2 launch openarm_description play_dance.launch.py "
          f"trajectory_path:={traj_out}")
    warns = prob_e + prob_f
    if warns:
        print("[WARNINGS]", "; ".join(warns))
        sys.exit(3)
    print("[OK] all gates passed")


if __name__ == "__main__":
    main()
