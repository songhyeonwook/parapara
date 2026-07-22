#!/usr/bin/env python3
"""
Robot-native parameterized skills for OpenArm v1, authored in HAND space
and solved with the comfort IK (dance/ik_dense._solve_arm_comfort) so every
skill stays inside the robot's natural, unstrained workspace.

A skill returns per-arm hand waypoints:
    {"left":  [(t, [x,y,z], grip), ...],
     "right": [(t, [x,y,z], grip), ...],
     "duration": T}
Positions are in the robot base frame (x forward, y left, z up), metres.
grip: 0 closed .. ~0.6 open (None = hold). build_trajectory() interpolates
the waypoints, solves each frame, and enforces velocity + self-collision.
"""
import sys

import numpy as np

sys.path.insert(0, "/home/shw/pinocchio/dance")
import pinocchio as pin
from generic_ik import RobotConfig, ROBOTS
from ik_dense import _arm_geom, _solve_arm_comfort

FPS = 60.0
SHOULDER = {"left": np.array([-0.03, 0.15, 0.70]),
            "right": np.array([-0.03, -0.15, 0.70])}
REACH = 0.45
# finger joints are PRISMATIC with only 0..0.044 m of travel; larger values
# translate the finger link metres away ("gripper explodes" in RViz).
GRIP_MAX = 0.044
GRIP_OPEN, GRIP_CLOSED = 0.04, 0.0
REST_HAND = {"left": SHOULDER["left"] + np.array([0.16, 0.02, -0.34]),
             "right": SHOULDER["right"] + np.array([0.16, -0.02, -0.34])}


def _clamp_reach(side, p):
    """Keep a hand target inside 95% of the arm's reach from the shoulder."""
    v = np.asarray(p, float) - SHOULDER[side]
    d = np.linalg.norm(v)
    if d > 0.95 * REACH:
        v = v * (0.95 * REACH / d)
    return SHOULDER[side] + v


# ---------------- skill library ----------------
def home():
    return {"left": [(0.0, REST_HAND["left"], GRIP_CLOSED)],
            "right": [(0.0, REST_HAND["right"], GRIP_CLOSED)],
            "duration": 1.5}


def raise_arm(arm="right"):
    s = SHOULDER[arm]
    wp = [(0.0, REST_HAND[arm], None),
          (1.2, s + np.array([0.10, 0.0, 0.36]), None)]
    return _one_arm(arm, wp, 1.6)


def wave(arm="right", cycles=4):
    """Raise the hand and keep waving (seamless loop: hand stays up)."""
    s = SHOULDER[arm]
    up = s + np.array([0.12, 0.0, 0.34])
    side = np.array([0, 0.13, 0])
    wp = [(0.0, up + side, None)]                 # start already up, at a side
    t = 0.0
    for _ in range(cycles):
        wp.append((t + 0.3, up - side, None))
        wp.append((t + 0.6, up + side, None))     # ends where it started
        t += 0.6
    return _one_arm(arm, wp, t, oscillatory=True)


def point(arm="right", direction="front"):
    s = SHOULDER[arm]
    d = {"front": [0.42, 0.0, 0.0], "up": [0.12, 0.0, 0.34],
         "left": [0.15, 0.34, 0.0], "right": [0.15, -0.34, 0.0],
         "down": [0.25, 0.0, -0.30]}.get(direction, [0.42, 0.0, 0.0])
    wp = [(0.0, REST_HAND[arm], None), (1.1, s + np.array(d), None)]
    return _one_arm(arm, wp, 1.5)


def reach(arm="right", target=(0.4, 0.0, 0.7)):
    wp = [(0.0, REST_HAND[arm], None), (1.3, np.asarray(target, float), None)]
    return _one_arm(arm, wp, 1.6)


def pick(arm="right", target=(0.38, 0.0, 0.42)):
    """Open, reach down to the object, close, lift."""
    t = np.asarray(target, float)
    above = t + np.array([0.0, 0.0, 0.12])
    lift = t + np.array([0.0, 0.0, 0.20])
    wp = [(0.0, REST_HAND[arm], GRIP_OPEN),
          (1.1, above, GRIP_OPEN),
          (1.8, t, GRIP_OPEN),
          (2.4, t, GRIP_CLOSED),
          (3.2, lift, GRIP_CLOSED)]
    return _one_arm(arm, wp, 3.5)


def give(arm="right"):
    """Present / hand something forward, then open the gripper."""
    s = SHOULDER[arm]
    fwd = s + np.array([0.40, 0.0, 0.02])
    wp = [(0.0, REST_HAND[arm], GRIP_CLOSED),
          (1.3, fwd, GRIP_CLOSED), (2.1, fwd, GRIP_OPEN)]
    return _one_arm(arm, wp, 2.5)


def beckon(arm="right", cycles=4):
    """Hold the hand up and keep making the come-here curl (seamless loop)."""
    s = SHOULDER[arm]
    far = s + np.array([0.34, 0.0, 0.10])
    near = s + np.array([0.20, 0.0, 0.14])
    wp = [(0.0, far, None)]
    t = 0.0
    for _ in range(cycles):
        wp.append((t + 0.35, near, None))
        wp.append((t + 0.7, far, None))
        t += 0.7
    return _one_arm(arm, wp, t, oscillatory=True)


def clap(cycles=4):
    """Keep clapping at chest height (seamless loop, hands stay up)."""
    cl = np.array([0.32, 0.0, 0.66])
    left = [(0.0, cl + np.array([0, 0.16, 0]), GRIP_CLOSED)]
    right = [(0.0, cl + np.array([0, -0.16, 0]), GRIP_CLOSED)]
    t = 0.0
    for _ in range(cycles):
        left.append((t + 0.3, cl + np.array([0, 0.05, 0]), None))
        right.append((t + 0.3, cl + np.array([0, -0.05, 0]), None))
        left.append((t + 0.6, cl + np.array([0, 0.16, 0]), None))
        right.append((t + 0.6, cl + np.array([0, -0.16, 0]), None))
        t += 0.6
    return {"left": left, "right": right, "duration": t,
            "oscillatory": True}


def raise_both():
    l = [(0.0, REST_HAND["left"], None),
         (1.2, SHOULDER["left"] + np.array([0.10, 0.05, 0.36]), None)]
    r = [(0.0, REST_HAND["right"], None),
         (1.2, SHOULDER["right"] + np.array([0.10, -0.05, 0.36]), None)]
    return {"left": l, "right": r, "duration": 1.6}


def _one_arm(arm, wp, duration, oscillatory=False):
    other = "left" if arm == "right" else "right"
    return {arm: wp, other: [(0.0, REST_HAND[other], GRIP_CLOSED)],
            "duration": duration, "oscillatory": oscillatory}


SKILLS = {"home": home, "raise_arm": raise_arm, "wave": wave, "point": point,
          "reach": reach, "pick": pick, "give": give, "beckon": beckon,
          "clap": clap, "raise_both": raise_both}


def custom(waypoints):
    """LLM-authored open-ended motion: waypoints[side] = [[t,x,y,z,grip],...].
    Lets the user request ANY hand motion, not just the fixed skills."""
    out = {"duration": float(waypoints.get(
        "duration",
        max(w[0] for s in ("left", "right") for w in waypoints.get(s, [[0]]))))}
    for side in ("left", "right"):
        wl = waypoints.get(side) or [[0.0, *REST_HAND[side], GRIP_CLOSED]]
        out[side] = [(float(w[0]), np.array(w[1:4], float),
                      (None if len(w) < 5 or w[4] is None else float(w[4])))
                     for w in wl]
    return out


# ---------------- task-space -> joint trajectory ----------------
def _sample(wps, t, dim):
    """Piecewise-linear interpolation of a waypoint channel at time t."""
    ts = [w[0] for w in wps]
    if t <= ts[0]:
        return wps[0][dim]
    if t >= ts[-1]:
        return wps[-1][dim]
    i = np.searchsorted(ts, t) - 1
    a = (t - ts[i]) / max(ts[i + 1] - ts[i], 1e-6)
    p0, p1 = wps[i][dim], wps[i + 1][dim]
    if dim == 1:
        return (1 - a) * np.asarray(p0) + a * np.asarray(p1)
    return p0 if p1 is None else ((1 - a) * p0 + a * p1)


def _grip_series(wps, T):
    """Forward-filled gripper value per frame (None = hold last)."""
    g = np.zeros(T)
    cur = GRIP_CLOSED
    ts = [w[0] for w in wps]
    for k in range(T):
        t = k / FPS
        val = None
        for i in range(len(wps) - 1, -1, -1):
            if ts[i] <= t and wps[i][2] is not None:
                val = wps[i][2]
                break
        if val is not None:
            cur = val
        g[k] = cur
    return g


def build_trajectory(skill, robot="v1", vel_scale=1.0, check_collision=True):
    from collision_qp import enforce_self_collision
    cfg = RobotConfig.get(robot)
    model = cfg.model
    data = model.createData()
    lo, hi = model.lowerPositionLimit, model.upperPositionLimit
    geom = {}
    for side in ("left", "right"):
        J, p2, Lu, Lf = _arm_geom(cfg, model, data, side)
        geom[side] = dict(J=J, p2=p2, Lu=Lu, Lf=Lf,
                          cols=cfg.side[side]["cols"],
                          q_rest=np.array([0.0, 0.0, 0.0, 0.4]))
    fcol = {"left": [model.joints[model.getJointId(
                f"openarm_left_finger_joint{k}")].idx_q for k in (1, 2)],
            "right": [model.joints[model.getJointId(
                f"openarm_right_finger_joint{k}")].idx_q for k in (1, 2)]}

    def elbow_hint(side, hand):
        u = hand - geom[side]["p2"]
        u = u / (np.linalg.norm(u) + 1e-9) + np.array([0, 0, -0.25])
        return geom[side]["p2"] + geom[side]["Lu"] * (u / np.linalg.norm(u))

    T = int(skill["duration"] * FPS) + 1
    q = pin.neutral(model)
    # Warm up each arm to its FIRST target by a short homotopy from the
    # neutral hand pose. Oscillatory gestures start already at a high/active
    # pose; solving that cold from neutral traps the IK in a folded local
    # minimum (elbow fully bent, arm can't rise), so ramp the target in.
    pin.forwardKinematics(model, data, q)
    hand_now = {s: np.array(data.oMi[geom[s]["J"][5]].translation)
                for s in ("left", "right")}
    for side in ("left", "right"):
        g = geom[side]
        h0 = _clamp_reach(side, _sample(skill[side], 0.0, 1))
        for a in np.linspace(0.15, 1.0, 7):
            h = (1 - a) * hand_now[side] + a * h0
            q, _ = _solve_arm_comfort(model, data, g["J"], g["cols"], q,
                                      h, elbow_hint(side, h), lo, hi,
                                      g["q_rest"], iters=40)
    Q = np.zeros((T, model.nq))
    grips = {s: _grip_series(skill[s], T) for s in ("left", "right")}
    for k in range(T):
        t = k / FPS
        for side in ("left", "right"):
            g = geom[side]
            hand = _clamp_reach(side, _sample(skill[side], t, 1))
            q, _ = _solve_arm_comfort(model, data, g["J"], g["cols"], q, hand,
                                      elbow_hint(side, hand), lo, hi,
                                      g["q_rest"], iters=40)
            for c in fcol[side]:
                q[c] = float(np.clip(grips[side][k], 0.0, GRIP_MAX))
        Q[k] = q
    # Velocity feasibility by GLOBAL TIME-STRETCH, not a per-frame clamp:
    # clamping flattens the peak of a fast reach into a mid-motion plateau
    # (the arm looks like it stalls / cuts off). Stretching keeps the whole
    # motion shape and just plays it a little slower when a joint would
    # otherwise exceed its limit.
    vlim = np.maximum(np.asarray(model.velocityLimit) * vel_scale, 0.1)
    dqmax = np.abs(np.diff(Q, axis=0)) * FPS if T > 1 else np.zeros((1, model.nq))
    ratio = float(np.max(dqmax / vlim)) if T > 1 else 1.0
    ratio = min(ratio, 2.0)          # cap so one fast joint can't balloon it
    if ratio > 1.0:
        newT = int(np.ceil((T - 1) * ratio)) + 1
        told = np.linspace(0, 1, T)
        tnew = np.linspace(0, 1, newT)
        Qs = np.empty((newT, model.nq))
        for j in range(model.nq):
            Qs[:, j] = np.interp(tnew, told, Q[:, j])
        Q = Qs
        T = newT
        ms = vlim / FPS
    else:
        ms = vlim / FPS
    # Trim trailing frames where the arms have stopped moving, so a gesture
    # ends crisply on its last motion instead of freezing on the final pose
    # for the leftover of its nominal duration (reads as "cut off midway").
    if T > 4:
        step = np.abs(np.diff(Q, axis=0)).max(1)
        last = T - 1
        while last > 1 and step[last - 1] < np.radians(0.3):
            last -= 1
        Q = Q[:last + 2]
        T = len(Q)

    # Self-collision QP is expensive (per-frame distance queries, ~46ms/frame
    # -> seconds for a two-arm gesture like clap). The authored library skills
    # are hand-tuned to keep the arms apart, so callers can skip the QP for
    # them (check_collision=False) and only pay for it on unvetted, LLM-authored
    # `custom` motions. Most gestures keep the arms well apart anyway, so even
    # when enabled we cheaply screen the arms' key points and only run the QP
    # if they ever get close.
    if not check_collision:
        return Q
    Je = {s: geom[s]["J"] for s in ("left", "right")}
    close = False
    for k in range(0, T, 2):
        pin.forwardKinematics(model, data, Q[k])
        pts = {s: [np.array(data.oMi[Je[s][j]].translation) for j in (3, 5)]
               for s in ("left", "right")}
        dmin = min(np.linalg.norm(a - b)
                   for a in pts["left"] for b in pts["right"])
        if dmin < 0.12:
            close = True
            break
    if close:
        # The collision QP treats every joint as a decision variable and will
        # happily move the finger joints to resolve a near-contact, which
        # blows the gripper apart in RViz. Grippers are commanded (grasp),
        # not collision-avoidance DoF, so restore their commanded values.
        grip_cols = fcol["left"] + fcol["right"]
        grip_cmd = Q[:, grip_cols].copy()
        safe, _ = enforce_self_collision(Q, model, verbose=False, dq_max=ms,
                                         urdf=ROBOTS[robot])
        safe = np.asarray(safe)
        safe[:, grip_cols] = grip_cmd[:len(safe)]
        return safe
    return Q
