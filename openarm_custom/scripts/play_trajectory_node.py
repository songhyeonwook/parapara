#!/usr/bin/env python3
"""
Smooth Trajectory Playback Node for ROS 2
==========================================
Publishes joint states from a pre-computed trajectory JSON file.

Key design for smooth playback:
  - Cubic Hermite spline interpolation between keyframes (C1 continuous)
  - 200 Hz publishing rate for silky smooth motion
  - Velocity estimation from adjacent keyframes for tangent computation

Hot-swap (live conversation mode):
  - The node watches ``trajectory_path`` and reloads it whenever the file
    changes on disk, so a conversation loop can keep the robot standing and
    just overwrite the trajectory when it should do something new.
  - On reload it eases from the pose currently held into the new trajectory's
    first keyframe (no snapping), then plays the new motion.
  - When a non-looping trajectory finishes it HOLDS the last pose (the timer
    keeps running) so the next hot-swap is picked up immediately.
"""
import os
import sys
import json
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

NJ = 18  # 2x(7 arm + 2 finger)


def _compute_tangents(keyframes):
    """Catmull-Rom tangents for cubic Hermite interpolation."""
    n = len(keyframes)
    tangents = []
    for i in range(n):
        tangent = [0.0] * NJ
        if n < 2:
            pass
        elif i == 0:
            for j in range(NJ):
                tangent[j] = keyframes[1][j] - keyframes[0][j]
        elif i == n - 1:
            for j in range(NJ):
                tangent[j] = keyframes[n - 1][j] - keyframes[n - 2][j]
        else:
            for j in range(NJ):
                tangent[j] = 0.5 * (keyframes[i + 1][j] - keyframes[i - 1][j])
        tangents.append(tangent)
    return tangents


class PlayTrajectoryNode(Node):
    def __init__(self):
        super().__init__('play_trajectory_node')

        self.publisher_ = self.create_publisher(JointState, '/joint_states', 10)

        self.traj_path = self.declare_parameter(
            'trajectory_path',
            '/home/shw/pinocchio/output/gemini_retargeted_trajectory.json'
        ).get_parameter_value().string_value

        self.speed_scale = self.declare_parameter(
            'speed_scale', 1.0).get_parameter_value().double_value

        self.joint_names = [
            'openarm_left_joint1', 'openarm_left_joint2', 'openarm_left_joint3',
            'openarm_left_joint4', 'openarm_left_joint5', 'openarm_left_joint6',
            'openarm_left_joint7', 'openarm_left_finger_joint1', 'openarm_left_finger_joint2',
            'openarm_right_joint1', 'openarm_right_joint2', 'openarm_right_joint3',
            'openarm_right_joint4', 'openarm_right_joint5', 'openarm_right_joint6',
            'openarm_right_joint7', 'openarm_right_finger_joint1', 'openarm_right_finger_joint2'
        ]

        # Playback state
        self.keyframes = []
        self.tangents = []
        self.transition_time = 1.0 / 60.0
        self.loop = True
        self.loop_start = 0           # first frame to loop back to (skips a blend)
        self.keyframe_idx = 0
        self.t_interp = 0.0
        self.finished = False         # non-loop reached the end -> hold last pose
        self.current_pos = None       # last published joint vector (for blending)
        self.last_mtime = None

        if not os.path.exists(self.traj_path):
            self.get_logger().error(f"Trajectory file not found at: {self.traj_path}")
            sys.exit(1)
        if not self._load_trajectory(initial=True):
            sys.exit(1)

        # 200 Hz publishing for smooth motion
        self.dt = 0.005
        # Poll the file for hot-swaps a few times a second (not every tick).
        self.check_period = 0.2
        self._ticks_per_check = max(1, int(self.check_period / self.dt))
        self._tick = 0

        self.timer = self.create_timer(self.dt, self.timer_callback)
        self.get_logger().info(
            f"Started player at {1.0/self.dt:.0f}Hz, watching {self.traj_path} "
            f"for hot-swaps. (Ctrl+C to exit)"
        )

    # ------------------------------------------------------------------
    def _load_trajectory(self, initial=False):
        """(Re)load the trajectory file. On a hot-swap (initial=False) ease
        from the currently held pose into the new trajectory. Returns False if
        the file could not be read (keeps the previous trajectory)."""
        try:
            mtime = os.path.getmtime(self.traj_path)
            with open(self.traj_path, 'r') as f:
                data = json.load(f)
        except (OSError, ValueError) as e:
            # File mid-write or unreadable: keep playing the old one, retry later.
            if initial:
                self.get_logger().error(f"Failed to load trajectory: {e}")
            return False

        keyframes = data.get("keyframes", [])
        if len(keyframes) == 0:
            if initial:
                self.get_logger().error("Trajectory keyframes are empty!")
            return False

        self.transition_time = data.get("transition_time", 1.0 / 60.0) / self.speed_scale
        self.loop = data.get("loop", True)
        self.last_mtime = mtime

        loop_start = 0
        if not initial and self.current_pos is not None:
            # Ease from where the robot is right now into the new motion so a
            # hot-swap never snaps. These intro frames play once; looping skips
            # them (loop_start points past them).
            intro = self._blend(self.current_pos, keyframes[0], 0.25)
            keyframes = intro + keyframes
            loop_start = len(intro)

        self.keyframes = keyframes
        self.tangents = _compute_tangents(keyframes)
        self.loop_start = loop_start
        self.keyframe_idx = 0
        self.t_interp = 0.0
        self.finished = False
        if initial:
            self.current_pos = list(keyframes[0])
            self.get_logger().info(
                f"Loaded trajectory '{data.get('dance_name')}': "
                f"{len(keyframes)} keyframes, loop={self.loop}, "
                f"{self.transition_time:.4f}s/frame")
        else:
            self.get_logger().info(
                f"Hot-swapped -> '{data.get('dance_name')}' "
                f"({len(keyframes)} keyframes, loop={self.loop})")
        return True

    def _blend(self, a, b, secs):
        """Smoothstep-eased frames from pose a to pose b (excludes a)."""
        k = max(2, int(secs / max(self.transition_time, 1e-3)))
        frames = []
        for i in range(1, k + 1):
            s = i / k
            e = 3 * s * s - 2 * s * s * s
            frames.append([(1 - e) * a[j] + e * b[j] for j in range(NJ)])
        return frames

    def _maybe_reload(self):
        try:
            mtime = os.path.getmtime(self.traj_path)
        except OSError:
            return
        if self.last_mtime is None or mtime != self.last_mtime:
            self._load_trajectory(initial=False)

    # ------------------------------------------------------------------
    def timer_callback(self):
        self._tick += 1
        if self._tick >= self._ticks_per_check:
            self._tick = 0
            self._maybe_reload()

        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.joint_names

        # Held at the end of a one-shot trajectory: keep publishing the last
        # pose so RViz stays put and hot-swap detection keeps running.
        if self.finished:
            msg.position = list(self.current_pos)
            self.publisher_.publish(msg)
            return

        # Advance interpolation parameter
        self.t_interp += self.dt / self.transition_time
        while self.t_interp >= 1.0:
            self.t_interp -= 1.0
            self.keyframe_idx += 1
            if self.keyframe_idx >= len(self.keyframes):
                if self.loop:
                    self.keyframe_idx = self.loop_start
                else:
                    self.keyframe_idx = len(self.keyframes) - 1
                    self.t_interp = 0.0
                    self.finished = True
                    self.current_pos = list(self.keyframes[-1])
                    msg.position = list(self.current_pos)
                    self.publisher_.publish(msg)
                    return

        curr_idx = self.keyframe_idx
        if curr_idx + 1 >= len(self.keyframes):
            next_idx = self.loop_start if self.loop else len(self.keyframes) - 1
        else:
            next_idx = curr_idx + 1

        p0 = self.keyframes[curr_idx]
        p1 = self.keyframes[next_idx]
        m0 = self.tangents[curr_idx]
        m1 = self.tangents[next_idx]
        t = self.t_interp

        # Cubic Hermite spline interpolation (C1 continuous)
        t2 = t * t
        t3 = t2 * t
        h00 = 2*t3 - 3*t2 + 1
        h10 = t3 - 2*t2 + t
        h01 = -2*t3 + 3*t2
        h11 = t3 - t2

        interpolated = [
            h00 * p0[j] + h10 * m0[j] + h01 * p1[j] + h11 * m1[j]
            for j in range(NJ)
        ]
        self.current_pos = interpolated
        msg.position = interpolated
        self.publisher_.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = PlayTrajectoryNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
