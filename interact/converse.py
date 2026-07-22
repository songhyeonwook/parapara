#!/usr/bin/env python3
"""
Converse with the OpenArm v1 -- talk, and the standing robot replies + moves.

  python converse.py              # opens a persistent RViz, then a chat prompt
  python converse.py --no-rviz    # chat only (RViz already running elsewhere)

Run in the `wbc` env (needs pinocchio + the retargeting stack).

Each turn:
  your line
    -> Gemini (with dialogue memory) decides a short spoken reply and ZERO or
       more motions -- it can just chat, ask a question, do one gesture, or
       chain a little routine.
    -> the chosen motions become ONE v1 comfort-IK trajectory (every frame
       solved by dance/ik_dense + velocity feasibility + self-collision QP)
    -> written atomically to output/live_trajectory.json, which the persistent
       play_trajectory_node HOT-RELOADS, so the standing robot performs it and
       then settles back to rest, waiting for the next thing you say.

Ctrl-D or 'quit' / '나가기' to exit.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/shw/pinocchio/dance")

import numpy as np

from command_to_action import SCHEMA, _keyword_fallback
from skills import (SKILLS, build_trajectory, custom, REST_HAND, GRIP_CLOSED)

FPS = 60.0
LIVE = "/home/shw/pinocchio/output/live_trajectory.json"
HISTORY_TURNS = 12   # dialogue turns kept in the prompt

CHAT_SCHEMA = SCHEMA + """
----
You are now having a live, spoken CONVERSATION with a person, speaking AS this
robot. Every turn, reply with STRICT JSON:

  {"say": "<one short, natural spoken line>",
   "actions": [ <action>, <action>, ... ]}

Each <action> is a motion, either
  {"skill": <name>, "params": {...}}                       (a skill above)
or
  {"skill": "custom", "params": {"waypoints": {...}}}      (anything else)

Rules for "actions":
- It MAY be empty []: just talk -- greet, answer a question, make small talk,
  or ask the person to clarify what they want you to do. Only move when the
  person actually wants a motion.
- One action: perform a single gesture / motion.
- Several actions: perform them in order as a little routine, e.g. wave then
  clap = [{"skill":"wave","params":{"arm":"right"}},
          {"skill":"clap","params":{"cycles":3}}].

Keep "say" to one short friendly line, in the SAME language the person used
(Korean in -> Korean out). Do not narrate the JSON; just return it.
"""


# ---------------------------------------------------------------- LLM
def _api_key():
    key = os.getenv("GEMINI_API_KEY")
    if key:
        return key
    env = "/home/shw/pinocchio/.env"
    if os.path.exists(env):
        for line in open(env):
            if line.startswith("GEMINI_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"')
    return None


def chat_interpret(history, text, model_name="gemini-2.5-flash"):
    """history: list of (user, robot_say). Returns {"say", "actions"}."""
    key = _api_key()
    if not key:
        fb = _keyword_fallback(text)
        return {"say": fb["say"], "actions": [fb]}
    try:
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=key)
        transcript = "\n".join(
            f"Person: {u}\nRobot: {r}" for u, r in history[-HISTORY_TURNS:])
        prompt = (f"{CHAT_SCHEMA}\n\nConversation so far:\n"
                  f"{transcript or '(none yet)'}\n\nPerson: {text}\nJSON:")
        resp = client.models.generate_content(
            model=model_name, contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json"))
        raw = re.sub(r"^```json|```$", "", resp.text.strip()).strip()
        out = json.loads(raw)
        acts = out.get("actions", []) or []
        if not isinstance(acts, list):
            acts = [acts]
        return {"say": out.get("say", ""), "actions": acts}
    except Exception as e:
        print(f"[chat] Gemini failed ({type(e).__name__}: {e}) -> keyword "
              f"fallback", file=sys.stderr)
        fb = _keyword_fallback(text)
        return {"say": fb["say"], "actions": [fb]}


# ---------------------------------------------------------------- motion
def _resolve_skill(act):
    """Turn one action dict into a skills.py skill dict, or None if invalid."""
    params = act.get("params", {}) or {}
    if act.get("skill") == "custom" or "waypoints" in params:
        wp = params.get("waypoints", act.get("waypoints"))
        if not wp:
            return None
        try:
            return custom(wp)
        except Exception:
            return None
    name = act.get("skill")
    if name not in SKILLS:
        return None
    try:
        return SKILLS[name](**params)
    except TypeError:
        return None


GAP = 0.4        # a "breath" between chained actions
REST_TAIL = 0.6  # settle back to rest at the end of a routine


def _is_custom(act):
    return act.get("skill") == "custom" or "waypoints" in (act.get("params") or {})


def build_routine(actions):
    """Merge the actions' HAND-space waypoints into ONE skill (each offset in
    time, settling to rest at the end) and solve it with a SINGLE continuous
    build_trajectory. Because every frame is warm-started from the previous
    one, the arms flow through the whole routine instead of snapping between
    independently-solved segments -- much more natural, and one warm-up instead
    of N. Self-collision QP (slow) is only paid for unvetted `custom` motions;
    the hand-authored library skills already keep the arms apart.
    Returns (frames, labels) or (None, [])."""
    merged = {"left": [], "right": []}
    labels, has_custom, t0 = [], False, 0.0
    for act in actions:
        skill = _resolve_skill(act)
        if skill is None:
            continue
        for side in ("left", "right"):
            for w in skill.get(side, []):
                merged[side].append((t0 + w[0], w[1], w[2]))
        t0 += skill["duration"] + GAP
        labels.append(act.get("skill", "custom"))
        has_custom = has_custom or _is_custom(act)
    if not labels:
        return None, []
    for side in ("left", "right"):        # glide to rest, then the node holds it
        merged[side].append((t0 + REST_TAIL, REST_HAND[side], GRIP_CLOSED))
    merged["duration"] = t0 + REST_TAIL
    frames = np.asarray(
        build_trajectory(merged, robot="v1", check_collision=has_custom), float)
    return frames, labels


def write_live(frames):
    """Atomically overwrite the watched trajectory file (node hot-reloads)."""
    tmp = LIVE + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"dance_name": "live", "keyframes": frames.tolist(),
                   "transition_time": 1.0 / FPS, "loop": False}, f)
    os.replace(tmp, LIVE)


# ---------------------------------------------------------------- rviz
def launch_rviz():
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
           f"arm_type:=v10 trajectory_path:={LIVE}")
    return subprocess.Popen(["bash", "-c", cmd], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemini-2.5-flash")
    ap.add_argument("--no-rviz", action="store_true",
                    help="don't launch RViz (it's already running)")
    args = ap.parse_args()

    print("building the robot's rest pose...", flush=True)
    rest_q = np.asarray(build_trajectory(SKILLS["home"](), robot="v1"),
                        float)[-1]
    write_live(rest_q[None, :])   # start held at rest

    proc = None
    if not args.no_rviz:
        print("opening RViz (persistent)...", flush=True)
        proc = launch_rviz()

    print("\n" + "=" * 60)
    print("  Talk to the OpenArm.  (Ctrl-D or 'quit' to exit)")
    print("  e.g.  안녕 /  오른손으로 인사해 /  왼손으로 저기 집어 /")
    print("        인사하고 나서 박수 쳐 /  뭐 할 수 있어?")
    print("=" * 60 + "\n")

    history = []
    try:
        while True:
            try:
                text = input("🧑  you> ").strip()
            except EOFError:
                break
            if not text:
                continue
            if text.lower() in ("quit", "exit", "q", "나가기", "종료"):
                break

            sys.stdout.write("🤖  …")   # thinking indicator during the API call
            sys.stdout.flush()
            reply = chat_interpret(history, text, model_name=args.model)
            say = reply.get("say", "")
            sys.stdout.write("\r\033[K")   # clear the indicator line
            print(f"🤖  {say}")
            history.append((text, say))

            actions = reply.get("actions", [])
            if actions:
                t = time.perf_counter()
                frames, labels = build_routine(actions)
                if frames is not None:
                    write_live(frames)
                    print(f"     · performing: {' -> '.join(labels)}  "
                          f"({len(frames)} frames, {time.perf_counter()-t:.1f}s)")
                else:
                    print("     · (no valid motion in that request)")
    except KeyboardInterrupt:
        pass
    finally:
        print("\nbye.")
        if proc is not None:
            proc.terminate()
        subprocess.run(["pkill", "-9", "-f", "play_trajectory_node"],
                       stderr=subprocess.DEVNULL)


if __name__ == "__main__":
    main()
