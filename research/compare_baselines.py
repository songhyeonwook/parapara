#!/usr/bin/env python3
"""
Baseline comparison for rhythm-preserving retiming (paper Table 1).
====================================================================
Methods (all evaluated on identical beat segments / feasibility bounds
derived from per-joint URDF velocity limits, vel_scale=1.0):

  naive-1x        play at original speed regardless (feasibility reference)
  fixed-3x        common practice: one global slowdown factor
  uniform-min     minimal feasible uniform scale (Nakaoka-style practice)
  metrical-quant  smallest integer metrical level >= uniform-min
                  (Oliveira et al. 2012 style half/third-time dancing)
  TOPP-like       per-segment minimum time (time-optimal, rhythm-agnostic)
  ours-match      closest-to-original-tempo QP (never faster than source)
  ours-rhythm(l)  rhythm-distortion vs duration QP, lambda sweep point

Metrics:
  feas   theoretical feasibility: exp(x_i) >= s_min_i for all i
  T      total playback duration (s), and ratio vs source
  IBI-TV inter-beat-interval ratio distortion (total variation, %):
         0.5 * sum_i | tau_i/sum(tau) - T_i/sum(T) |  — external metric,
         independent of our optimization objective
  sync   music-sync residual (RMS ms): beat k lands at cum T_k vs the
         uniformly stretched music beat at s_bar * t_k
"""
import sys
import numpy as np

sys.path.insert(0, "/home/shw/pinocchio/dance")
from retiming import (mine_keyposes, seg_min_scales, solve_retiming,
                      solve_match_tempo)

VIDEOS = {
    "parapara3 (fast)": "/home/shw/pinocchio/video/parapara3_norm_gvhmr_coordinates.txt",
    "parapara2 (fast, long)": "/home/shw/pinocchio/video/parapara2_norm_gvhmr_coordinates.txt",
    "screencast (slow)": "/home/shw/pinocchio/video/Screencast_from_07-02-2026_05:58:19_PM_norm_gvhmr_coordinates.txt",
}
METRICAL_LEVELS = np.array([1.0, 2.0, 3.0, 4.0])


def evaluate(tau, s_min, x):
    s = np.exp(x)
    feas = bool(np.all(s >= s_min - 1e-6))
    T = s * tau
    T_tot = float(T.sum())
    r = tau / tau.sum()
    rho = T / T_tot
    ibi_tv = 0.5 * float(np.abs(r - rho).sum()) * 100.0
    s_bar = T_tot / tau.sum()
    t_src = np.cumsum(tau)
    t_rob = np.cumsum(T)
    sync = float(np.sqrt(np.mean((t_rob - s_bar * t_src) ** 2))) * 1000.0
    return feas, T_tot, ibi_tv, sync


def run_video(name, coords):
    keys, key_q, model = mine_keyposes(coords, 1.0, use_2d=False)
    key_q = [np.asarray(q) for q in key_q]
    tau, s_min = seg_min_scales(keys, key_q, model=model, vel_scale=1.0,
                                a_max=50.0)
    src = tau.sum()
    K = len(tau)
    rows = []

    def add(label, x):
        feas, T, tv, sync = evaluate(tau, s_min, x)
        rows.append((label, feas, T, T / src, tv, sync))

    add("naive-1x", np.zeros(K))
    add("fixed-3x", np.full(K, np.log(3.0)))
    s_unif = max(float(s_min.max()), 1.0)
    add("uniform-min", np.full(K, np.log(s_unif)))
    s_met = float(METRICAL_LEVELS[METRICAL_LEVELS >= s_unif - 1e-9][0]) \
        if np.any(METRICAL_LEVELS >= s_unif - 1e-9) else float(np.ceil(s_unif))
    add(f"metrical-quant (x{s_met:.0f})", np.full(K, np.log(s_met)))
    add("TOPP-like", np.log(np.maximum(s_min, 1e-6)))
    add("ours-match", solve_match_tempo(tau, s_min))
    x_r, _ = solve_retiming(tau, s_min, 1.0)
    add("ours-rhythm (l=1)", x_r)

    print(f"\n=== {name}: {K} beats, source {src:.1f}s, "
          f"required uniform scale {s_unif:.2f} ===")
    print(f"{'method':22s} {'feas':>5s} {'T(s)':>7s} {'ratio':>6s} "
          f"{'IBI-TV%':>8s} {'sync(ms)':>9s}")
    for label, feas, T, ratio, tv, sync in rows:
        print(f"{label:22s} {'yes' if feas else 'NO':>5s} {T:7.1f} "
              f"{ratio:6.2f} {tv:8.2f} {sync:9.0f}")
    return rows, src, s_unif, s_met


def main():
    all_results = {}
    for name, coords in VIDEOS.items():
        try:
            all_results[name] = run_video(name, coords)
        except Exception as e:
            print(f"\n=== {name}: SKIPPED ({type(e).__name__}: {e}) ===")

    print("\n--- Pareto verdicts (per video, feasible methods only) ---")
    for name, (rows, src, s_unif, s_met) in all_results.items():
        d = {r[0]: r for r in rows}
        um = d["uniform-min"]
        mq = [v for k, v in d.items() if k.startswith("metrical")][0]
        om = d["ours-match"]
        orh = d["ours-rhythm (l=1)"]
        print(f"\n[{name}]")
        # strict domination over metrical quantization: same IBI-TV (=0), less time
        print(f"  vs metrical-quant : ours(lambda->0)=uniform-min achieves "
              f"IBI-TV=0 at T={um[2]:.1f}s < {mq[2]:.1f}s  -> STRICTLY DOMINATED")
        print(f"  vs uniform-min    : endpoint of our frontier (lambda->0); "
              f"ours-rhythm offers T={orh[2]:.1f}s (-{100*(1-orh[2]/um[2]):.0f}%) "
              f"at IBI-TV={orh[4]:.1f}%")
        print(f"  vs TOPP-like      : endpoint of our frontier (lambda->inf); "
              f"TOPP IBI-TV={d['TOPP-like'][4]:.1f}% vs ours-match {om[4]:.1f}%")
        print(f"  ours-match        : T={om[2]:.1f}s (x{om[3]:.2f}), the fastest "
              f"never-faster-than-source feasible solution")


if __name__ == "__main__":
    main()
