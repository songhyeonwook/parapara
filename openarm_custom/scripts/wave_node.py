#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
import numpy as np

class WaveNode(Node):
    def __init__(self):
        super().__init__('wave_node')
        self.publisher_ = self.create_publisher(JointState, '/joint_states', 10)
        self.timer = self.create_timer(0.02, self.timer_callback)  # 50 Hz

        # List of joint names matching OpenArm v2.0 URDF
        self.joint_names = [
            'openarm_left_joint1', 'openarm_left_joint2', 'openarm_left_joint3', 
            'openarm_left_joint4', 'openarm_left_joint5', 'openarm_left_joint6', 
            'openarm_left_joint7', 'openarm_left_finger_joint1', 'openarm_left_finger_joint2',
            'openarm_right_joint1', 'openarm_right_joint2', 'openarm_right_joint3', 
            'openarm_right_joint4', 'openarm_right_joint5', 'openarm_right_joint6', 
            'openarm_right_joint7', 'openarm_right_finger_joint1', 'openarm_right_finger_joint2'
        ]
        self.get_logger().info("Wave Node started. Publishing joint states for hand-waving demo...")

    def timer_callback(self):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.joint_names

        # Get current time in seconds
        t = self.get_clock().now().nanoseconds / 1e9

        # Define sinusoidal joint trajectories for waving (Symmetric / Mirrored)
        # Left arm joints
        q_left = [
            -1.2,                                    # joint 1 (shoulder pitch - lift forward/up)
            -0.4,                                    # joint 2 (shoulder roll - roll slightly inward)
            0.0,                                     # joint 3 (shoulder yaw)
            1.0,                                     # joint 4 (elbow pitch - bend elbow forward)
            0.0,                                     # joint 5 (forearm roll)
            0.4 * np.sin(6.0 * t),                   # joint 6 (wrist yaw - waving hand)
            0.0,                                     # joint 7 (wrist roll)
            0.03,                                    # gripper finger 1
            -0.03                                    # gripper finger 2
        ]

        # Right arm joints - Matched symmetrically/mirrored to Left arm
        q_right = [
            1.2,                                     # joint 1 (shoulder pitch - lift forward/up)
            0.4,                                     # joint 2 (shoulder roll - roll slightly inward)
            0.0,                                     # joint 3 (shoulder yaw)
            1.0,                                     # joint 4 (elbow pitch - bend elbow forward)
            0.0,                                     # joint 5 (forearm roll)
            0.4 * np.sin(6.0 * t),                   # joint 6 (wrist yaw - waving hand)
            0.0,                                     # joint 7 (wrist roll)
            0.03,                                    # gripper finger 1
            -0.03                                    # gripper finger 2
        ]

        msg.position = q_left + q_right
        self.publisher_.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    node = WaveNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
