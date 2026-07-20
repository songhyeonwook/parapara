#!/usr/bin/env python3
"""
Text -> Kimodo motion -> OpenArm trajectory (stages D-F of pipeline2,
no video needed). Run in the `wbc` env AFTER generating an npz with
kimodo_gen and converting it via kimodo_to_coords.py.

  python run_kimodo_dance.py --coords ../video/kimodo_parapara_gvhmr_coordinates.txt \
      --name kimodo_parapara [--effort --space] [--vel-scale 1.0]
"""
import argparse
import json
import sys

sys.path.insert(0, "/home/shw/pinocchio/dance")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coords", required=True)
    ap.add_argument("--name", default="kimodo_dance")
    ap.add_argument("--robot", choices=["v1", "v2"], default="v1")
    ap.add_argument("--tempo", choices=["match", "rhythm"], default="match")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--vel-scale", type=float, default=1.0)
    ap.add_argument("--effort", action="store_true")
    ap.add_argument("--effort-gain", type=float, default=0.6)
    ap.add_argument("--space", action="store_true")
    args = ap.parse_args()

    from pipeline2 import OUT_DIR, QA_DIR, quality_gate, retarget_retime
    import os

    in_rep, problems = quality_gate(args.coords)
    if problems:
        print("[GATE-D FAILED]", "; ".join(problems))
        sys.exit(2)

    traj_out = f"{OUT_DIR}/{args.name}_trajectory.json"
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
