#!/usr/bin/env python3
"""
Smooth Trajectory Playback Node for ROS 2
==========================================
Publishes joint states from a pre-computed trajectory JSON file.

Key design for smooth playback:
  - Cubic Hermite spline interpolation between keyframes (C1 continuous)
  - 200 Hz publishing rate for silky smooth motion
  - Velocity estimation from adjacent keyframes for tangent computation
"""
import os
import sys
import json
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState


class PlayTrajectoryNode(Node):
    def __init__(self):
        super().__init__('play_trajectory_node')
        
        self.publisher_ = self.create_publisher(JointState, '/joint_states', 10)
        
        # Load trajectory
        self.traj_path = self.declare_parameter(
            'trajectory_path', 
            '/home/shw/pinocchio/output/gemini_retargeted_trajectory.json'
        ).get_parameter_value().string_value
        
        if not os.path.exists(self.traj_path):
            self.get_logger().error(f"Trajectory file not found at: {self.traj_path}")
            sys.exit(1)
            
        try:
            with open(self.traj_path, 'r') as f:
                self.dance_data = json.load(f)
            self.get_logger().info(f"Loaded trajectory: {self.dance_data.get('dance_name')}")
        except Exception as e:
            self.get_logger().error(f"Failed to load JSON trajectory: {e}")
            sys.exit(1)
            
        self.keyframes = self.dance_data.get("keyframes", [])
        self.transition_time = self.dance_data.get("transition_time", 1.0 / 60.0)
        self.loop = self.dance_data.get("loop", True)
        
        if len(self.keyframes) == 0:
            self.get_logger().error("Trajectory keyframes are empty!")
            sys.exit(1)

        # Declare speed scale parameter
        self.speed_scale = self.declare_parameter('speed_scale', 1.0).get_parameter_value().double_value
        self.effective_transition_time = self.transition_time / self.speed_scale
        self.get_logger().info(
            f"Loaded {len(self.keyframes)} keyframes. "
            f"Speed: {self.speed_scale}x. "
            f"Transition: {self.effective_transition_time:.4f}s/frame"
        )

        self.joint_names = [
            'openarm_left_joint1', 'openarm_left_joint2', 'openarm_left_joint3', 
            'openarm_left_joint4', 'openarm_left_joint5', 'openarm_left_joint6', 
            'openarm_left_joint7', 'openarm_left_finger_joint1', 'openarm_left_finger_joint2',
            'openarm_right_joint1', 'openarm_right_joint2', 'openarm_right_joint3', 
            'openarm_right_joint4', 'openarm_right_joint5', 'openarm_right_joint6', 
            'openarm_right_joint7', 'openarm_right_finger_joint1', 'openarm_right_finger_joint2'
        ]

        # Pre-compute velocity estimates for Hermite spline tangents
        n = len(self.keyframes)
        self.tangents = []
        for i in range(n):
            tangent = [0.0] * 18
            if n < 2:
                pass
            elif i == 0:
                # Forward difference
                for j in range(18):
                    tangent[j] = self.keyframes[1][j] - self.keyframes[0][j]
            elif i == n - 1:
                # Backward difference
                for j in range(18):
                    tangent[j] = self.keyframes[n-1][j] - self.keyframes[n-2][j]
            else:
                # Central difference (Catmull-Rom style)
                for j in range(18):
                    tangent[j] = 0.5 * (self.keyframes[i+1][j] - self.keyframes[i-1][j])
            self.tangents.append(tangent)
        
        self.get_logger().info("Pre-computed Catmull-Rom tangents for cubic Hermite interpolation.")

        # Simulation loop state
        self.keyframe_idx = 0
        self.t_interp = 0.0
        
        # 200 Hz publishing for smooth motion
        self.dt = 0.005
        
        self.timer = self.create_timer(self.dt, self.timer_callback)
        self.get_logger().info(
            f"Started player at {1.0/self.dt:.0f}Hz. Playing... (Ctrl+C to exit)"
        )

    def timer_callback(self):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.joint_names

        # Advance interpolation parameter
        self.t_interp += self.dt / self.effective_transition_time
        if self.t_interp >= 1.0:
            self.t_interp -= 1.0
            self.keyframe_idx += 1
            if self.keyframe_idx >= len(self.keyframes):
                if self.loop:
                    self.keyframe_idx = 0
                else:
                    self.keyframe_idx = len(self.keyframes) - 1
                    self.get_logger().info("Finished playing trajectory.")
                    self.timer.cancel()
                    return

        curr_idx = self.keyframe_idx
        if self.loop:
            next_idx = (curr_idx + 1) % len(self.keyframes)
        else:
            next_idx = min(curr_idx + 1, len(self.keyframes) - 1)
        
        p0 = self.keyframes[curr_idx]
        p1 = self.keyframes[next_idx]
        m0 = self.tangents[curr_idx]
        m1 = self.tangents[next_idx]
        t = self.t_interp
        
        # Cubic Hermite spline interpolation (C1 continuous)
        # h00(t) = 2t³ - 3t² + 1
        # h10(t) = t³ - 2t² + t
        # h01(t) = -2t³ + 3t²
        # h11(t) = t³ - t²
        t2 = t * t
        t3 = t2 * t
        h00 = 2*t3 - 3*t2 + 1
        h10 = t3 - 2*t2 + t
        h01 = -2*t3 + 3*t2
        h11 = t3 - t2
        
        interpolated = []
        for j in range(18):
            val = h00 * p0[j] + h10 * m0[j] + h01 * p1[j] + h11 * m1[j]
            interpolated.append(val)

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
