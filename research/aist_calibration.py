#!/usr/bin/env python3
"""
Track-1 main study: front-view depth-error quantification + calibration
transfer, using AIST++ upright genres (gPO pop, gLO lock, gWA waack,
gHO house), 3 genlocked views each (c01 front, c03/c07 sides).

Representation: per-frame UNIT DIRECTION of upper arm / forearm in the
dancer's TORSO frame (xt = shoulder line L->R, zt = image-up orthogonal,
yt = zt x xt = dancer forward). This is view-independent if the pose is
right, so cross-view disagreement measures monocular error; for a FRONT
camera the yt (forward) component is depth-driven.

Pseudo-GT: mean of the two side views (side cameras see the forward
component largely in-plane). Calibration model: robust cubic map of the
forward component  vy_gt ~ f(vy_front), fitted on 3 sequences, evaluated
on the held-out one, then applied to the user's parapara3 video.
"""
import json
import os

import numpy as np

ROOT = "/home/shw/pinocchio"
SEQS = {"gPO": "gPO_sBM_%s_d10_mPO0_ch01_norm",
        "gLO": "gLO_sBM_%s_d13_mLO0_ch01_norm",
        "gWA": "gWA_sBM_%s_d25_mWA0_ch01_norm",
        "gHO": "gHO_sBM_%s_d19_mHO0_ch01_norm"}
CAMS = ["c01", "c03", "c07"]
HELDOUT = "gHO"
JOINTS = ["LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_ELBOW", "RIGHT_ELBOW",
          "LEFT_WRIST", "RIGHT_WRIST"]
SEGS = [("LEFT", "upper"), ("LEFT", "fore"), ("RIGHT", "upper"), ("RIGHT", "fore")]


def load(path):
    d = {j: [] for j in JOINTS}
    uv = {j: [] for j in JOINTS}
    with open(path) as f:
        for line in f.readlines()[2:]:
            p = line.strip().split(",")
            if p[1] in d:
                d[p[1]].append((float(p[6]), float(p[7]), float(p[8])))
                uv[p[1]].append((float(p[2]), float(p[3])))
    return ({j: np.array(v) for j, v in d.items()},
            {j: np.array(v) for j, v in uv.items()})


def torso_dirs(P):
    """Unit arm-segment directions in the torso frame + elbow angle."""
    LS, RS = P["LEFT_SHOULDER"], P["RIGHT_SHOULDER"]
    n = len(LS)
    xt = RS - LS
    xt /= np.linalg.norm(xt, axis=1, keepdims=True) + 1e-9
    up = np.tile([0.0, -1.0, 0.0], (n, 1))
    zt = up - xt * np.sum(up * xt, axis=1, keepdims=True)
    zt /= np.linalg.norm(zt, axis=1, keepdims=True) + 1e-9
    yt = np.cross(zt, xt)                      # dancer forward
    out = {"facing": float(np.mean(yt[:, 2]))}  # <0: faces camera
    for side, tag in SEGS:
        v = (P[f"{side}_ELBOW"] - P[f"{side}_SHOULDER"] if tag == "upper"
             else P[f"{side}_WRIST"] - P[f"{side}_ELBOW"])
        v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
        out[f"{side}_{tag}"] = np.stack(
            [np.sum(v * xt, axis=1), np.sum(v * yt, axis=1),
             np.sum(v * zt, axis=1)], axis=1)
    u = P["LEFT_ELBOW"] - P["LEFT_SHOULDER"]
    f_ = P["LEFT_WRIST"] - P["LEFT_ELBOW"]
    for s in ("LEFT", "RIGHT"):
        u = P[f"{s}_ELBOW"] - P[f"{s}_SHOULDER"]
        f_ = P[f"{s}_WRIST"] - P[f"{s}_ELBOW"]
        cu = np.sum(u * f_, axis=1) / (
            np.linalg.norm(u, axis=1) * np.linalg.norm(f_, axis=1) + 1e-9)
        out[f"{s}_elbow_deg"] = np.degrees(np.arccos(np.clip(cu, -1, 1)))
    return out


def ang(a, b):
    return np.degrees(np.arccos(np.clip(np.sum(a * b, axis=1), -1, 1)))


def fit_cubic_huber(x, y, iters=8):
    """Robust y ~ c0 + c1 x + c3 x^3 (odd-dominant; keeps sign symmetry)."""
    A = np.stack([np.ones_like(x), x, x ** 3], axis=1)
    w = np.ones_like(x)
    c = None
    for _ in range(iters):
        Aw = A * w[:, None]
        c = np.linalg.lstsq(Aw, y * w, rcond=None)[0]
        r = A @ c - y
        s = 1.4826 * np.median(np.abs(r)) + 1e-9
        w = np.minimum(1.0, 1.345 * s / (np.abs(r) + 1e-9))
    return c


def apply_correction(dirs, c):
    """Replace forward comp vy -> f(vy), rescale (vx,vz) to unit norm."""
    vx, vy, vz = dirs[:, 0], dirs[:, 1], dirs[:, 2]
    vy2 = np.clip(c[0] + c[1] * vy + c[2] * vy ** 3, -0.995, 0.995)
    pl = np.sqrt(np.maximum(vx ** 2 + vz ** 2, 1e-9))
    k = np.sqrt(1 - vy2 ** 2) / pl
    out = np.stack([vx * k, vy2, vz * k], axis=1)
    return out


def main():
    data = {}   # data[seq][cam] = torso_dirs dict
    for seq, pat in SEQS.items():
        data[seq] = {}
        n_min = 10 ** 9
        raw = {}
        for cam in CAMS:
            path = f"{ROOT}/video/{pat % cam}_gvhmr_coordinates.txt"
            P, uv = load(path)
            w2d = float(np.mean(np.abs(uv["LEFT_SHOULDER"][:, 0]
                                       - uv["RIGHT_SHOULDER"][:, 0])))
            raw[cam] = (P, w2d)
            n_min = min(n_min, len(P["LEFT_SHOULDER"]))
        for cam in CAMS:
            P, w2d = raw[cam]
            m = torso_dirs({j: v[:n_min] for j, v in P.items()})
            m["w2d"] = w2d
            data[seq][cam] = m
        widths = {c: round(data[seq][c]["w2d"], 3) for c in CAMS}
        faces = {c: round(data[seq][c]["facing"], 2) for c in CAMS}
        print(f"{seq}: frames {n_min} | 2D shoulder width {widths} | "
              f"facing(z of fwd) {faces}")

    # ---- per-sequence error stats: front (c01) vs side consensus ----
    print("\n=== front-view direction error vs side consensus (deg) ===")
    print(f"{'seq':5s} {'segment':12s} {'side-vs-side':>13s} "
          f"{'front-vs-GT':>12s} {'p90':>6s}")
    stats = {}
    pooled = {"train_vy_f": [], "train_vy_gt": []}
    per_seq = {}
    for seq in SEQS:
        M = data[seq]
        per_seq[seq] = {}
        for side, tag in SEGS:
            k = f"{side}_{tag}"
            d1, d2, df = M["c03"][k], M["c07"][k], M["c01"][k]
            gt = d1 + d2
            gt /= np.linalg.norm(gt, axis=1, keepdims=True) + 1e-9
            floor = ang(d1, d2)
            # keep frames where the two sides agree (trustworthy GT)
            ok = floor < 15.0
            err = ang(df, gt)
            per_seq[seq][k] = {"gt": gt, "front": df, "ok": ok, "err": err}
            stats[f"{seq}.{k}"] = {
                "floor_mean": round(float(np.mean(floor)), 1),
                "gt_kept_frac": round(float(np.mean(ok)), 2),
                "front_err_mean": round(float(np.mean(err[ok])), 1),
                "front_err_p90": round(float(np.percentile(err[ok], 90)), 1)}
            s = stats[f"{seq}.{k}"]
            print(f"{seq:5s} {k:12s} {s['floor_mean']:>10.1f} "
                  f"(keep {s['gt_kept_frac']:.0%}) {s['front_err_mean']:>8.1f} "
                  f"{s['front_err_p90']:>6.1f}")
            if seq != HELDOUT:
                pooled["train_vy_f"].append(df[ok, 1])
                pooled["train_vy_gt"].append(gt[ok, 1])
        # elbow flexion cross-view (bonus, fully view-independent)
        for s in ("LEFT", "RIGHT"):
            e = [M[c][f"{s}_elbow_deg"] for c in CAMS]
            dis = np.mean([np.mean(np.abs(e[i] - e[j]))
                           for i in range(3) for j in range(i + 1, 3)])
            stats[f"{seq}.{s}_elbow_disagree"] = round(float(dis), 1)

    # ---- fit correction on train genres, evaluate on held-out ----
    xf = np.concatenate(pooled["train_vy_f"])
    xg = np.concatenate(pooled["train_vy_gt"])
    c = fit_cubic_huber(xf, xg)
    print(f"\ncalibration map  vy_gt = {c[0]:+.3f} {c[1]:+.3f}*vy "
          f"{c[2]:+.3f}*vy^3   (n={len(xf)})")

    print(f"\n=== held-out ({HELDOUT}) angle error before/after (deg) ===")
    ev = {}
    for seq in SEQS:
        rows = []
        for side, tag in SEGS:
            r = per_seq[seq][f"{side}_{tag}"]
            corr = apply_correction(r["front"], c)
            e0 = float(np.mean(r["err"][r["ok"]]))
            e1 = float(np.mean(ang(corr, r["gt"])[r["ok"]]))
            rows.append((f"{side}_{tag}", e0, e1))
        ev[seq] = rows
        mark = "  <-- HELD OUT" if seq == HELDOUT else ""
        m0 = np.mean([r[1] for r in rows])
        m1 = np.mean([r[2] for r in rows])
        print(f"{seq}: {m0:5.1f} -> {m1:5.1f}  "
              f"({(m0 - m1) / m0 * 100:+.0f}%){mark}")
        for name, e0, e1 in rows:
            print(f"    {name:12s} {e0:5.1f} -> {e1:5.1f}")

    # ---- apply to parapara3 (user's video) ----
    pp = f"{ROOT}/video/parapara3_norm_gvhmr_coordinates.txt"
    pp_delta = {}
    if os.path.exists(pp):
        P, _ = load(pp)
        M = torso_dirs(P)
        print(f"\n=== parapara3: correction-induced direction change ===")
        for side, tag in SEGS:
            d0 = M[f"{side}_{tag}"]
            d1 = apply_correction(d0, c)
            dd = ang(d0, d1)
            pp_delta[f"{side}_{tag}"] = {
                "mean": round(float(np.mean(dd)), 1),
                "p90": round(float(np.percentile(dd, 90)), 1)}
            print(f"  {side}_{tag:6s} mean {np.mean(dd):4.1f} deg  "
                  f"p90 {np.percentile(dd, 90):4.1f} deg")

    with open(f"{ROOT}/research/aist_calibration_results.json", "w") as f:
        json.dump({"coeffs": [float(v) for v in c], "heldout": HELDOUT,
                   "stats": stats,
                   "eval": {s: [(n, round(a, 1), round(b, 1))
                                for n, a, b in ev[s]] for s in ev},
                   "parapara3_delta": pp_delta}, f, indent=1)
    print("\nsaved -> research/aist_calibration_results.json")

    # ---- figure ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    idx = np.random.default_rng(0).choice(len(xf), min(4000, len(xf)), False)
    ax[0].scatter(xf[idx], xg[idx], s=2, alpha=0.15, color="tab:blue")
    xs = np.linspace(-1, 1, 100)
    ax[0].plot(xs, xs, "k--", lw=1, label="identity")
    ax[0].plot(xs, c[0] + c[1] * xs + c[2] * xs ** 3, "r-", lw=2,
               label="fitted map")
    ax[0].set_xlabel("front-view forward component  vy")
    ax[0].set_ylabel("side-consensus (pseudo-GT)  vy")
    ax[0].set_title("depth-axis calibration map (train: gPO/gLO/gWA)")
    ax[0].legend()
    ax[0].grid(alpha=0.3)

    seqs = list(SEQS)
    w = 0.35
    b0 = [np.mean([r[1] for r in ev[s]]) for s in seqs]
    b1 = [np.mean([r[2] for r in ev[s]]) for s in seqs]
    xpos = np.arange(len(seqs))
    ax[1].bar(xpos - w / 2, b0, w, label="before", color="tab:gray")
    ax[1].bar(xpos + w / 2, b1, w, label="after", color="tab:green")
    ax[1].set_xticks(xpos)
    ax[1].set_xticklabels([s + ("\n(held-out)" if s == HELDOUT else "")
                           for s in seqs])
    ax[1].set_ylabel("front-view arm direction error (deg)")
    ax[1].set_title("error vs side-consensus, before/after calibration")
    ax[1].legend()
    ax[1].grid(alpha=0.3, axis="y")

    if pp_delta:
        r = per_seq[HELDOUT]["RIGHT_fore"]
        t = np.arange(len(r["err"])) / 60.0
        corr = apply_correction(r["front"], c)
        ax[2].plot(t, np.degrees(np.arcsin(np.clip(r["gt"][:, 1], -1, 1))),
                   "k-", lw=1, label="side-consensus GT")
        ax[2].plot(t, np.degrees(np.arcsin(np.clip(r["front"][:, 1], -1, 1))),
                   "tab:blue", lw=0.8, alpha=0.7, label="front raw")
        ax[2].plot(t, np.degrees(np.arcsin(np.clip(corr[:, 1], -1, 1))),
                   "tab:red", lw=0.8, alpha=0.7, label="front calibrated")
        ax[2].set_xlabel("time (s)")
        ax[2].set_ylabel("forearm forward angle (deg)")
        ax[2].set_title(f"{HELDOUT} (held-out) RIGHT forearm, depth axis")
        ax[2].legend()
        ax[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{ROOT}/research/aist_calibration.png", dpi=130)
    print("saved -> research/aist_calibration.png")


if __name__ == "__main__":
    main()
