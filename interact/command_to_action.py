#!/usr/bin/env python3
"""
Natural-language command -> structured robot action, via Gemini.

The model is the robot's "judgement" layer: it hears a free-text command
(Korean or English) and decides which of the OpenArm's skills to run and
with what parameters. Returns {"skill", "params", "say"}. Falls back to a
keyword router if the API is unavailable so the demo still works offline.
"""
import json
import os
import re

from skills import SKILLS

SCHEMA = """
You control a fixed bimanual robot (OpenArm v1): two 7-DoF arms with
grippers on a torso, no legs, no mobile base. Base frame: x=forward,
y=left, z=up (metres); each shoulder is ~0.45 m of reach, at
left=[-0.03,0.15,0.70], right=[-0.03,-0.15,0.70].

Given a person's command, choose ONE skill and its parameters. Reply with
STRICT JSON: {"skill": <name>, "params": {...}, "say": "<one short line>"}.

Skills:
- home {}                              return arms to a relaxed pose
- raise_arm {arm: "left"|"right"}      lift one arm up
- raise_both {}                        lift both arms up
- wave {arm, cycles:int}               wave a hand hello
- point {arm, direction: "front"|"up"|"left"|"right"|"down"}
- beckon {arm, cycles:int}             "come here" gesture
- clap {cycles:int}                    clap both hands
- reach {arm, target:[x,y,z]}          move a hand to a base-frame point
- pick {arm, target:[x,y,z]}           grasp an object at a point and lift
- give {arm}                           extend a hand forward and release

If NONE of the fixed skills captures the motion the person wants, author it
yourself as "custom": design the hand path directly.
- custom {waypoints: {"left":[[t,x,y,z,grip], ...],
                      "right":[[t,x,y,z,grip], ...], "duration": T}}
  Each waypoint is a time t (seconds, increasing from 0), a hand target
  [x,y,z] in the base frame, and grip (0 closed .. 0.6 open, or null=hold).
  Keep each hand within 0.45 m of its shoulder. The arm not moving should
  have a single waypoint at its rest hand pose:
  left rest ~ [0.13,0.17,0.36], right rest ~ [0.13,-0.17,0.36].
  Use enough waypoints (4-12 per moving arm) to trace the intended shape
  (circle, figure-8, zigzag, slow reach, etc.). Set duration to the last t.

Pick the arm that best fits the command (default "right"). For pick/reach,
put target within reach of the chosen shoulder; a thing "in front on the
table" is about [0.38, +-0.05, 0.42]. Prefer a fixed skill when one fits;
use "custom" for anything else the person specifically describes. Keep
"say" short and friendly.
"""


def _keyword_fallback(text):
    t = text.lower()
    arm = "left" if ("왼" in text or "left" in t) else "right"
    if any(w in t for w in ["집", "잡", "pick", "grab", "grasp"]):
        return {"skill": "pick", "params": {"arm": arm},
                "say": "Picking it up."}
    if any(w in t for w in ["give", "hand", "건네", "줘", "present"]):
        return {"skill": "give", "params": {"arm": arm}, "say": "Here."}
    if any(w in t for w in ["wave", "손 흔", "인사", "hello", "hi", "안녕"]):
        return {"skill": "wave", "params": {"arm": arm}, "say": "Hi!"}
    if any(w in t for w in ["come", "이리", "와", "beckon"]):
        return {"skill": "beckon", "params": {"arm": arm}, "say": "Come here."}
    if any(w in t for w in ["clap", "박수"]):
        return {"skill": "clap", "params": {}, "say": "Clap clap!"}
    if any(w in t for w in ["point", "가리", "저기"]):
        d = ("up" if "up" in t or "위" in text else
             "left" if "left" in t or "왼" in text else
             "right" if "right" in t or "오른" in text else "front")
        return {"skill": "point", "params": {"arm": arm, "direction": d},
                "say": f"Over there ({d})."}
    if any(w in t for w in ["both", "양", "만세", "up"]):
        return {"skill": "raise_both", "params": {}, "say": "Both up!"}
    if any(w in t for w in ["raise", "들", "올려"]):
        return {"skill": "raise_arm", "params": {"arm": arm},
                "say": "Raising my arm."}
    return {"skill": "home", "params": {}, "say": "Back to rest."}


def interpret(text, model_name="gemini-2.5-flash"):
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        env = "/home/shw/pinocchio/.env"
        if os.path.exists(env):
            for line in open(env):
                if line.startswith("GEMINI_API_KEY="):
                    key = line.split("=", 1)[1].strip().strip('"')
    if not key:
        print("[interpret] no API key -> keyword fallback")
        return _keyword_fallback(text)
    try:
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=key)
        resp = client.models.generate_content(
            model=model_name,
            contents=f"{SCHEMA}\n\nCommand: {text}\nJSON:",
            config=types.GenerateContentConfig(
                response_mime_type="application/json"))
        raw = resp.text.strip()
        raw = re.sub(r"^```json|```$", "", raw).strip()
        act = json.loads(raw)
        if act.get("skill") == "custom" or "waypoints" in act.get("params", {}):
            return act
        if act.get("skill") not in SKILLS:
            print(f"[interpret] unknown skill {act.get('skill')} -> fallback")
            return _keyword_fallback(text)
        return act
    except Exception as e:
        print(f"[interpret] Gemini failed ({type(e).__name__}: {e}) "
              f"-> keyword fallback")
        return _keyword_fallback(text)


if __name__ == "__main__":
    import sys
    print(json.dumps(interpret(" ".join(sys.argv[1:]) or "wave hello"),
                     ensure_ascii=False, indent=2))
