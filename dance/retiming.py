#!/usr/bin/env python3
"""
Rhythm-preserving time reparameterization (prototype).
======================================================
Implements research/rhythm_retiming_formulation.md:

  min_x,mu  sum_i w_i (x_i - mu)^2 + alpha sum_i (x_{i+1}-x_i)^2 + lam*mu
  s.t.      x_i >= log s_i_min          (x_i = log tempo scale of beat i)

where s_i_min is the per-segment feasibility lower bound derived from
joint velocity/acceleration limits under smoothstep interpolation.

Compares against:
  (a) uniform fixed slowdown (current practice, e.g. 3x)
  (b) uniform minimal feasible slowdown  s_unif = max_i s_i_min  (D = 0)
  (c) per-segment time-optimal (TOPP-like) s_i = s_i_min (max distortion)

Outputs a Pareto table over lambda and a retimed trajectory JSON.
"""
import argparse
import json
import os
import sys
import numpy as np
import pinocchio as pin
import proxsuite
from scipy.signal import butter, filtfilt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from retarget_dance import read_skeleton_coordinates, preprocess_coordinates
from retarget_dance_v2 import (analytic_arm_candidates, limb_directions,
                               hand_frame_from_landmarks, wrist_angles,
                               URDF_PATH)
from choreo_from_video import detect_pose_keyframes
from generic_ik import (RobotConfig, arm_candidates,
                        wrist_angles_generic, hand_rotation_target,
                        human_hand_vectors)
from collision_qp import enforce_self_collision, check_min_distance

FPS = 60.0
V_MAX = 2.7        # rad/s  (matches the pipeline's 0.045 rad/frame clamp)
A_MAX = 15.0       # rad/s^2 (assumed actuator headroom; refine from specs)
ALPHA = 0.5        # tempo smoothness weight


def add_space_viapoints(keys, WL, WR, thresh=1.3, max_depth=2, min_len=8,
                        min_dev=0.04):
    """LMA Space effort (Direct <-> Indirect): insert via-point keys.

    Keypose interpolation straightens every between-beat path (robot
    indirectness ~1.3 vs source ~2.1). For segments whose source wrist
    path is indirect (arc/chord > thresh), recursively insert the frame
    of maximum chord deviation as an extra key, so sweeps and arcs are
    reproduced instead of short-cut.
    """
    def indirect(P, a, b):
        seg = P[a:b + 1]
        arc = np.sum(np.linalg.norm(np.diff(seg, axis=0), axis=1))
        return arc / max(np.linalg.norm(seg[-1] - seg[0]), 0.02)

    def deviation_frame(P, a, b):
        seg = P[a:b + 1]
        chord = seg[-1] - seg[0]
        L = np.linalg.norm(chord)
        rel = seg - seg[0]
        if L < 1e-6:
            d = np.linalg.norm(rel, axis=1)
        else:
            u = chord / L
            proj = rel @ u
            d = np.linalg.norm(rel - np.outer(proj, u), axis=1)
        return a + int(np.argmax(d)), float(np.max(d))

    def vias_for(a, b, depth):
        if depth == 0 or b - a < 2 * min_len:
            return []
        rL, rR = indirect(WL, a, b), indirect(WR, a, b)
        if max(rL, rR) <= thresh:
            return []
        P = WL if rL >= rR else WR
        m, dev = deviation_frame(P, a, b)
        if m - a < min_len or b - m < min_len or dev < min_dev:
            return []
        return vias_for(a, m, depth - 1) + [m] + vias_for(m, b, depth - 1)

    out = []
    for i in range(len(keys) - 1):
        out.append(int(keys[i]))
        out.extend(vias_for(int(keys[i]), int(keys[i + 1]), max_depth))
    out.append(int(keys[-1]))
    return out


def mine_keyposes(coords_path, aspect, use_2d=True, space_vias=False,
                  via_thresh=1.3, robot="v2", key_stride=None):
    """Same mining as choreo_from_video: pose hits + Viterbi arm branches.

    use_2d=False for sources with trustworthy metric 3D (e.g. GVHMR).
    space_vias=True additionally inserts via-point keys inside indirect
    path segments (LMA Space effort preservation).
    key_stride=k bypasses sparse pose-hit mining and uses EVERY k-th frame
    as a key. For clean generated motion (Kimodo, jitter <2 deg) the
    beat-based pose-hit detector under-samples the continuous choreography
    (turns flowing motion into a few held poses); dense keys reproduce the
    full trajectory faithfully. Viterbi still enforces branch continuity
    and downstream retiming still enforces per-joint velocity limits.
    """
    coords = read_skeleton_coordinates(coords_path, use_2d=use_2d, aspect=aspect)
    frames = sorted(coords.keys())
    n = len(frames)
    body = ["LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_ELBOW", "RIGHT_ELBOW",
            "LEFT_WRIST", "RIGHT_WRIST"]
    hm = [f"{s}_HAND_{p}" for s in ("LEFT", "RIGHT")
          for p in ("WRIST", "INDEX_MCP", "PINKY_MCP")]
    sc = preprocess_coordinates(coords, frames, body, fc=1.8, max_step=0.25)
    have_hands = sum(1 for f in frames if all(x in coords[f] for x in hm)) > 0.5 * n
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
        sc.update(preprocess_coordinates(coords, frames, hm, fc=1.8, max_step=0.25))

    if key_stride:
        keys = list(range(0, n, int(key_stride)))
        if keys[-1] != n - 1:
            keys.append(n - 1)
    else:
        keys, _ = detect_pose_keyframes(sc, n, FPS)
    if space_vias:
        n_beats = len(keys)
        keys = add_space_viapoints(keys, sc["LEFT_WRIST"], sc["RIGHT_WRIST"],
                                   thresh=via_thresh)
        print(f"    space vias: {n_beats} beats -> {len(keys)} keys")

    cfg = RobotConfig.get(robot)
    model = cfg.model
    data = model.createData()
    cols = {s: cfg.side[s]["cols"] for s in ("left", "right")}
    j4id = {s: model.getJointId(f"openarm_{s}_joint4") for s in ("left", "right")}
    arm_q = {}
    for side, S in (("left", "LEFT"), ("right", "RIGHT")):
        cands = [arm_candidates(*limb_directions(sc, k, S), side, cfg) for k in keys]
        cost = [c for _, c in cands[0]]
        back = [[-1] * len(cands[0])]
        for t in range(1, len(keys)):
            nc, bk = [], []
            for qc, ic in cands[t]:
                es = [cost[p] + np.sum(np.abs(qc[:3] - qp[:3]))
                      for p, (qp, _) in enumerate(cands[t - 1])]
                nc.append(min(es) + ic)
                bk.append(int(np.argmin(es)))
            cost = nc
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
                h, p_n, hl = human_hand_vectors(sc, k, S, "hands")
                if h is not None and hl > 0.04:
                    R_d = hand_rotation_target(h, p_n, side, cfg)
                    if R_d is not None:
                        pin.forwardKinematics(model, data, q)
                        # exact forearm rotation incl. offsets: R12*R34
                        R_f = (np.array(data.oMi[j4id[side]].rotation)
                               @ cfg.side[side]["R4n"].T)
                        q567 = wrist_angles_generic(R_f, R_d, side, cfg,
                                                    prev3[side])
                        prev3[side] = q567.copy()
                        for j, v in enumerate(q567):
                            q[c[4 + j]] = v
        key_q.append(q.copy())
    return keys, key_q, model


def seg_min_scales(keys, key_q, model=None, vel_scale=0.7, a_max=A_MAX):
    """Feasibility lower bound s_i_min per beat segment (smoothstep interp).

    With model given, uses the URDF per-joint velocity limits (times a
    safety factor) instead of the legacy scalar V_MAX — the URDF limits
    (shoulder 16.75, elbow 5.45, wrist 20.94 rad/s) are 2-7x higher than
    the conservative default, which enables near-original-tempo playback.
    """
    tau = np.diff(np.array(keys) / FPS)          # source segment durations
    if model is not None:
        v_lim = np.maximum(np.asarray(model.velocityLimit) * vel_scale, 0.1)
    else:
        v_lim = None
    s_min = np.zeros(len(tau))
    for i in range(len(tau)):
        dq = np.abs(key_q[i + 1] - key_q[i])
        if v_lim is not None:
            T_v = float(np.max(1.5 * dq / v_lim))     # per-joint peak vel
        else:
            T_v = 1.5 * float(np.max(dq)) / V_MAX
        T_a = np.sqrt(6.0 * float(np.max(dq)) / a_max)
        s_min[i] = max(T_v, T_a, 1e-3) / tau[i]
    return tau, s_min


def solve_retiming(tau, s_min, lam, alpha=ALPHA):
    """Convex QP over z = [x_1..x_K, mu]."""
    K = len(tau)
    w = tau / tau.sum()
    H = np.zeros((K + 1, K + 1))
    g = np.zeros(K + 1)
    # sum w_i (x_i - mu)^2
    for i in range(K):
        H[i, i] += 2 * w[i]
        H[K, K] += 2 * w[i]
        H[i, K] -= 2 * w[i]
        H[K, i] -= 2 * w[i]
    # alpha sum (x_{i+1} - x_i)^2
    for i in range(K - 1):
        H[i, i] += 2 * alpha
        H[i + 1, i + 1] += 2 * alpha
        H[i, i + 1] -= 2 * alpha
        H[i + 1, i] -= 2 * alpha
    H += 1e-8 * np.eye(K + 1)
    g[K] = lam
    lb = np.concatenate([np.log(np.maximum(s_min, 1e-6)), [-20.0]])
    ub = np.full(K + 1, 20.0)
    qp = proxsuite.proxqp.dense.QP(K + 1, 0, 0, True)
    qp.init(H, g, None, None, None, None, None, lb, ub)
    qp.solve()
    z = np.array(qp.results.x)
    x = np.maximum(z[:K], lb[:K])      # project onto feasibility bound
    return x, z[K]


# ---------------------------------------------------------------------
# LMA Time-effort preservation (Laban: Sudden <-> Sustained)
# The fixed smoothstep homogenizes every segment's velocity profile
# (peak/mean = 1.5 exactly, peak at u=0.5). We measure the SOURCE's
# per-beat profile shape and reproduce it with a Beta-CDF easing family:
#   sigma(u) = I_u(a, b)  (regularized incomplete beta)
#   velocity = Beta pdf: time-to-peak = mode = (a-1)/(a+b-2),
#   peakedness p = pdf(mode)  (mean of pdf over [0,1] is 1)
# a,b > 1 gives sigma'(0)=sigma'(1)=0 (C1 pose hits), and (t*, p) are
# controlled independently via mode and concentration.
# ---------------------------------------------------------------------
def measure_time_effort(speed, keys, tp_clip=(0.08, 0.92), p_clip=(1.2, 4.0)):
    """Per-beat (time_to_peak, peakedness) of a source speed signal."""
    efforts = []
    for i in range(len(keys) - 1):
        seg = speed[keys[i]:keys[i + 1]]
        if len(seg) < 6 or seg.max() < 1e-6:
            efforts.append((0.5, 1.5))
            continue
        tp = float(np.argmax(seg) / (len(seg) - 1))
        p = float(seg.max() / (seg.mean() + 1e-9))
        efforts.append((float(np.clip(tp, *tp_clip)),
                        float(np.clip(p, *p_clip))))
    return efforts


def beta_easing(t_star, p, n=240):
    """Easing samples + derivative peaks for target (time-to-peak, peak/mean).

    Returns (u_grid, sigma, max_dsigma, max_ddsigma). Solves the Beta
    concentration k by bisection so that pdf(mode) == p.
    """
    from scipy.stats import beta as beta_dist
    m = np.clip(t_star, 0.05, 0.95)

    def pdf_peak(k):
        a, b = 1 + m * k, 1 + (1 - m) * k
        return beta_dist.pdf(m, a, b)

    lo, hi = 1e-3, 200.0
    if p <= pdf_peak(lo):
        k = lo
    elif p >= pdf_peak(hi):
        k = hi
    else:
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if pdf_peak(mid) < p:
                lo = mid
            else:
                hi = mid
        k = 0.5 * (lo + hi)
    a, b = 1 + m * k, 1 + (1 - m) * k
    u = np.linspace(0.0, 1.0, n)
    sigma = beta_dist.cdf(u, a, b)
    dsig = beta_dist.pdf(u, a, b)
    ddsig = np.gradient(dsig, u)
    return u, sigma, float(dsig.max()), float(np.abs(ddsig).max())


def effort_min_scales(keys, key_q, efforts, model, vel_scale=1.0, a_max=50.0,
                      gain=1.0):
    """Feasibility lower bounds when each segment uses its own easing.

    peak vel = max_dsigma * dq / T ; peak acc = max_ddsigma * dq / T^2.
    Returns (tau, s_min, easings) with easings[i] = (u, sigma) samples.
    """
    tau = np.diff(np.array(keys) / FPS)
    v_lim = np.maximum(np.asarray(model.velocityLimit) * vel_scale, 0.1)
    s_min = np.zeros(len(tau))
    easings = []
    for i in range(len(tau)):
        tp, p = efforts[i]
        # effort gain: 0 = smoothstep-like (tempo-friendly), 1 = full source
        tp = 0.5 + gain * (tp - 0.5)
        p = 1.5 + gain * (p - 1.5)
        u, sig, dmax, ddmax = beta_easing(tp, p)
        easings.append((u, sig))
        dq = np.abs(key_q[i + 1] - key_q[i])
        # 1.08 headroom: discretization + the collision-QP's 5% step
        # allowance can otherwise push peaks slightly past the limit
        T_v = 1.08 * float(np.max(dmax * dq / v_lim))
        T_a = float(np.sqrt(1.08 * ddmax * np.max(dq) / a_max))
        s_min[i] = max(T_v, T_a, 1e-3) / tau[i]
    return tau, s_min, easings


def build_trajectory_effort(keys, key_q, s, easings, model, fc=5.0):
    """Dense trajectory using per-segment Beta easings (Time effort kept).

    A light high-cutoff filter (default 5 Hz) preserves sharp attacks the
    Beta profiles encode — the 2.5 Hz filter of the plain builder would
    erase them again.
    """
    tau = np.diff(np.array(keys) / FPS)
    T = s * tau
    key_t = np.concatenate([[0.0], np.cumsum(T)])
    n = int(key_t[-1] * FPS)
    traj = np.zeros((n, model.nq))
    seg = 0
    for i in range(n):
        ti = i / FPS
        while seg < len(T) - 1 and ti >= key_t[seg + 1]:
            seg += 1
        u = np.clip((ti - key_t[seg]) / max(T[seg], 1e-6), 0, 1)
        ug, sig = easings[seg]
        sv = float(np.interp(u, ug, sig))
        traj[i] = (1 - sv) * key_q[seg] + sv * key_q[seg + 1]
    b, a = butter(2, fc / (0.5 * FPS), btype="low")
    for j in range(model.nq):
        traj[:, j] = filtfilt(b, a, traj[:, j])
    nb = int(1.2 * FPS)
    t = np.linspace(0, 1, nb + 1)[1:]
    sm = t * t * (3 - 2 * t)
    blend = traj[-1][None] * (1 - sm[:, None]) + traj[0][None] * sm[:, None]
    return np.vstack([traj, blend])


def solve_match_tempo(tau, s_min, alpha=ALPHA):
    """Play as close to the ORIGINAL video tempo as possible.

    min  sum w_i x_i^2 + alpha sum (x_{i+1}-x_i)^2
    s.t. x_i >= max(log s_i_min, 0)

    Segments the robot can execute at original speed get x_i = 0 exactly;
    only infeasible segments slow down (smoothly, thanks to alpha).
    Never plays faster than the source (lower bound 0).
    """
    K = len(tau)
    w = tau / tau.sum()
    H = np.zeros((K, K))
    for i in range(K):
        H[i, i] += 2 * w[i]
    for i in range(K - 1):
        H[i, i] += 2 * alpha
        H[i + 1, i + 1] += 2 * alpha
        H[i, i + 1] -= 2 * alpha
        H[i + 1, i] -= 2 * alpha
    H += 1e-8 * np.eye(K)
    g = np.zeros(K)
    lb = np.maximum(np.log(np.maximum(s_min, 1e-6)), 0.0)
    ub = np.full(K, 20.0)
    qp = proxsuite.proxqp.dense.QP(K, 0, 0, True)
    qp.init(H, g, None, None, None, None, None, lb, ub)
    qp.solve()
    return np.maximum(np.array(qp.results.x), lb)


def metrics(tau, x):
    w = tau / tau.sum()
    mu = float(np.sum(w * x))
    D = float(np.sqrt(np.sum(w * (x - mu) ** 2)))     # rhythm distortion
    T_tot = float(np.sum(np.exp(x) * tau))            # total playback time
    return D, T_tot


def build_trajectory(keys, key_q, s, model):
    """Dense 60 fps trajectory with per-segment tempo scales s_i."""
    tau = np.diff(np.array(keys) / FPS)
    T = s * tau
    key_t = np.concatenate([[0.0], np.cumsum(T)])
    n = int(key_t[-1] * FPS)
    traj = np.zeros((n, model.nq))
    seg = 0
    for i in range(n):
        ti = i / FPS
        while seg < len(T) - 1 and ti >= key_t[seg + 1]:
            seg += 1
        u = np.clip((ti - key_t[seg]) / max(T[seg], 1e-6), 0, 1)
        u = u * u * (3 - 2 * u)
        traj[i] = (1 - u) * key_q[seg] + u * key_q[seg + 1]
    b, a = butter(2, 2.5 / (0.5 * FPS), btype="low")
    for j in range(model.nq):
        traj[:, j] = filtfilt(b, a, traj[:, j])
    # loop-closure blend
    nb = int(1.2 * FPS)
    t = np.linspace(0, 1, nb + 1)[1:]
    sm = t * t * (3 - 2 * t)
    blend = traj[-1][None] * (1 - sm[:, None]) + traj[0][None] * sm[:, None]
    return np.vstack([traj, blend])


def main():
    parser = argparse.ArgumentParser(description="Rhythm-preserving retiming experiment")
    parser.add_argument("--coords", default="/home/shw/pinocchio/video/parapara3_coordinates.txt")
    parser.add_argument("--aspect", type=float, default=0.958)
    parser.add_argument("--lam", type=float, default=1.0,
                        help="lambda for the trajectory that gets saved")
    parser.add_argument("--use-world", action="store_true",
                        help="Trust the CSV's 3D world coords (e.g. GVHMR)")
    parser.add_argument("--output", default="/home/shw/pinocchio/output/parapara_video_choreo_retimed.json")
    args = parser.parse_args()

    keys, key_q, model = mine_keyposes(args.coords, args.aspect,
                                       use_2d=not args.use_world)
    key_q = [np.asarray(q) for q in key_q]
    tau, s_min = seg_min_scales(keys, key_q)
    K = len(tau)
    print(f"{K} beat segments | source total {tau.sum():.1f}s | "
          f"s_min range [{s_min.min():.2f}, {s_min.max():.2f}]")

    # --- baselines ---
    x_unif3 = np.full(K, np.log(3.0))
    feas3 = np.all(3.0 >= s_min)
    s_unif = s_min.max()
    x_unif = np.full(K, np.log(s_unif))
    x_topp = np.log(s_min)
    rows = [("uniform 3x (current)", *metrics(tau, x_unif3), feas3),
            ("uniform minimal", *metrics(tau, x_unif), True),
            ("per-segment TOPP-like", *metrics(tau, x_topp), True)]

    # --- ours: lambda sweep ---
    for lam in (0.1, 0.5, 1.0, 2.0, 5.0):
        x, _ = solve_retiming(tau, s_min, lam)
        D, T = metrics(tau, x)
        rows.append((f"ours lambda={lam}", D, T, True))

    print(f"\n{'method':26s} {'rhythm D':>9s} {'T_tot(s)':>9s} feasible")
    for name, D, T, ok in rows:
        print(f"{name:26s} {D:9.3f} {T:9.1f} {'yes' if ok else 'NO'}")

    # --- save one solution for playback ---
    x, _ = solve_retiming(tau, s_min, args.lam)
    s = np.exp(x)
    traj = build_trajectory(keys, key_q, s, model)
    d = np.abs(np.diff(traj, axis=0))
    print(f"\nchosen lambda={args.lam}: per-segment scales "
          f"{np.round(s, 2)}")
    print(f"trajectory: {len(traj)} frames ({len(traj)/FPS:.1f}s), "
          f"max step {np.degrees(d.max()):.2f} deg/frame")
    traj, rep = enforce_self_collision(traj, model, verbose=False)
    dmin, bad = check_min_distance(traj, model, step=3)
    print(f"collision: active {rep['frames_with_active_constraints']}, "
          f"min dist {dmin*100:.1f} cm ({bad} penetrating)")
    with open(args.output, "w") as f:
        json.dump({"dance_name": f"retimed_lam{args.lam}",
                   "keyframes": traj.tolist(),
                   "transition_time": 1.0 / FPS, "loop": True}, f, indent=2)
    print(f"saved -> {args.output}")


if __name__ == "__main__":
    main()
