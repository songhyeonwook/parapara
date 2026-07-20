#!/usr/bin/env python3
"""
Speak -> the OpenArm does it.

  python run_command.py "wave hello with your right hand"
  python run_command.py "저기 있는 물건 왼손으로 집어"

text -> Gemini decides skill+params -> comfort-IK trajectory -> JSON
(-> RViz with --play). Run in the `wbc` env.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, "/home/shw/pinocchio/dance")

OUT_DIR = "/home/shw/pinocchio/output"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", nargs="+")
    ap.add_argument("--name", default="cmd")
    ap.add_argument("--model", default="gemini-2.5-flash")
    ap.add_argument("--play", action="store_true")
    args = ap.parse_args()
    text = " ".join(args.command)

    from command_to_action import interpret
    from skills import SKILLS, build_trajectory, custom

    act = interpret(text, model_name=args.model)
    params = act.get("params", {})
    print(f'command : "{text}"')
    print(f"robot   : {act.get('say', '')}")

    if act.get("skill") == "custom" or "waypoints" in params:
        wp = params.get("waypoints", act.get("waypoints"))
        n = {s: len(wp.get(s, [])) for s in ("left", "right")}
        print(f"action  : custom motion (waypoints L{n['left']}/R{n['right']})")
        skill = custom(wp)
    else:
        print(f"action  : {act['skill']}({params})")
        skill = SKILLS[act["skill"]](**params)
    traj = build_trajectory(skill, robot="v1")

    # Loop so the robot keeps performing (a single 2 s gesture would finish
    # during RViz's ~6 s startup, leaving only a frozen pose). Oscillatory
    # gestures (wave/beckon/clap) already start and end in their active pose,
    # so they loop seamlessly with the hand held up -- "keep waving". Only
    # one-shot actions get a glide back to rest before repeating.
    import numpy as np
    if not skill.get("oscillatory"):
        ret = np.linspace(traj[-1], traj[0], 30)      # 0.5 s glide to rest
        traj = np.vstack([traj, ret[1:]])
    out = f"{OUT_DIR}/{args.name}_trajectory.json"
    with open(out, "w") as f:
        json.dump({"dance_name": args.name, "keyframes": traj.tolist(),
                   "transition_time": 1.0 / 60.0, "loop": True}, f)
    print(f"trajectory: {out}  ({len(traj)} frames, loops)")

    if args.play:
        import subprocess
        subprocess.run(["pkill", "-9", "-f", "play_trajectory_node"],
                       stderr=subprocess.DEVNULL)
        clean = ":".join(p for p in os.environ["PATH"].split(":")
                         if "miniconda" not in p)
        env = dict(os.environ, PATH=clean)
        env.pop("PYTHONPATH", None)
        env.pop("CONDA_PREFIX", None)
        cmd = ("source /opt/ros/humble/setup.bash && "
               "source /home/shw/pinocchio/ros2_ws/install/setup.bash && "
               "ros2 launch openarm_description play_dance.launch.py "
               f"arm_type:=v10 trajectory_path:={out}")
        subprocess.run(["bash", "-c", cmd], env=env)


if __name__ == "__main__":
    main()
