#!/usr/bin/env python3
import os
import sys
import time
import threading
import json
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from dotenv import load_dotenv

# Load API key
dotenv_path = "/home/shw/pinocchio/.env"
load_dotenv(dotenv_path)
api_key = os.getenv("GEMINI_API_KEY")

try:
    from google import genai
    from google.genai import types
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "google-genai"])
    from google import genai
    from google.genai import types

class GeminiMotionNode(Node):
    def __init__(self):
        super().__init__('gemini_motion_node')
        
        if not api_key:
            self.get_logger().error(f"GEMINI_API_KEY not found in {dotenv_path}!")
            sys.exit(1)
            
        self.client = genai.Client(api_key=api_key)
        self.publisher_ = self.create_publisher(JointState, '/joint_states', 10)
        self.timer = self.create_timer(0.02, self.timer_callback) # 50Hz

        self.joint_names = [
            'openarm_left_joint1', 'openarm_left_joint2', 'openarm_left_joint3', 
            'openarm_left_joint4', 'openarm_left_joint5', 'openarm_left_joint6', 
            'openarm_left_joint7', 'openarm_left_finger_joint1', 'openarm_left_finger_joint2',
            'openarm_right_joint1', 'openarm_right_joint2', 'openarm_right_joint3', 
            'openarm_right_joint4', 'openarm_right_joint5', 'openarm_right_joint6', 
            'openarm_right_joint7', 'openarm_right_finger_joint1', 'openarm_right_finger_joint2'
        ]

        # State variables (Initialized to all zeros)
        self.current_q = [0.0] * 18
        
        self.target_keyframes = []
        self.keyframe_idx = 0
        self.interpolation_t = 0.0
        self.transition_time = 3.0  # Seconds to interpolate between keyframes
        self.loop_motion = True
        
        # Smooth transition variables
        self.transition_from_pose = [0.0] * 18
        self.transition_to_first_kf = False

        # Command subscriber (Method B: via ROS topic publication)
        self.cmd_sub = self.create_subscription(
            String,
            '/gemini/command',
            self.command_callback,
            10
        )

        # Start user input thread (Method A: via ros2 run terminal input)
        self.input_thread = threading.Thread(target=self.wait_for_user_input, daemon=True)
        self.input_thread.start()

        self.get_logger().info("Gemini Motion Node initialized. Waiting for commands...")

    def command_callback(self, msg):
        user_input = msg.data.strip()
        if user_input:
            self.get_logger().info(f"Generating keyframes for topic command: '{user_input}'...")
            self.generate_motion_from_gemini(user_input)

    def wait_for_user_input(self):
        time.sleep(2.0) # wait for RViz to launch
        while rclpy.ok():
            print("\n" + "="*60)
            print("Enter a motion command for OpenArm v2.0 (e.g. 'raise hands in front and wave'):")
            user_input = input("Command: ").strip()
            if not user_input:
                continue
                
            self.get_logger().info(f"Generating keyframes for: '{user_input}'...")
            self.generate_motion_from_gemini(user_input)

    def generate_motion_from_gemini(self, user_command):
        # Construct prompt mapping joints and physical intuition
        prompt = f"""
You are a joint trajectory planner for a bimanual OpenArm v2.0 robot.
The robot has 18 joints. Here is the configuration (angles in radians):

LEFT ARM joints:
1. openarm_left_joint1 (shoulder pitch): [-3.49 to 1.39] (NEGATIVE swings/lifts arm forward/up in front of the body)
2. openarm_left_joint2 (shoulder roll): [-3.31 to 0.17] (NEGATIVE swings/rolls arm inward across the chest, 0.0 is neutral/outward)
3. openarm_left_joint3 (shoulder yaw / upper arm roll): [-1.57 to 1.57]
4. openarm_left_joint4 (elbow pitch): [0.0 to 2.44] (POSITIVE bends elbow forward/up)
5. openarm_left_joint5 (forearm roll): [-1.57 to 1.57]
6. openarm_left_joint6 (wrist pitch/yaw - waving): [-0.78 to 0.78]
7. openarm_left_joint7 (wrist roll): [-1.57 to 1.57]
8. openarm_left_finger_joint1: [0.0 to 0.05] (gripper open)
9. openarm_left_finger_joint2: [-0.05 to 0.0] (gripper open)

RIGHT ARM joints:
10. openarm_right_joint1 (shoulder pitch): [-1.39 to 3.49] (POSITIVE swings/lifts arm forward/up in front of the body)
11. openarm_right_joint2 (shoulder roll): [-0.17 to 3.31] (POSITIVE swings/rolls arm inward across the chest, 0.0 is neutral/outward)
12. openarm_right_joint3 (shoulder yaw / upper arm roll): [-1.57 to 1.57]
13. openarm_right_joint4 (elbow pitch): [0.0 to 2.44] (POSITIVE bends elbow forward/up)
14. openarm_right_joint5 (forearm roll): [-1.57 to 1.57]
15. openarm_right_joint6 (wrist pitch/yaw - waving): [-0.78 to 0.78]
16. openarm_right_joint7 (wrist roll): [-1.57 to 1.57]
17. openarm_right_finger_joint1: [0.0 to 0.05] (gripper open)
18. openarm_right_finger_joint2: [-0.05 to 0.0] (gripper open)

JOINT ROTATION SIGN DIRECTION TABLE:
=========================================================================================================
Joint | Left Arm Joint Name (1-7)        | Right Arm Joint Name (10-16)     | Symmetrical / Mirrored Action
=========================================================================================================
1     | openarm_left_joint1              | openarm_right_joint1             | Raise Forward/Up: Left NEGATIVE, Right POSITIVE
      | (shoulder pitch)                 | (shoulder pitch)                 | Lower/Backward: Left POSITIVE, Right NEGATIVE
---------------------------------------------------------------------------------------------------------
2     | openarm_left_joint2              | openarm_right_joint2             | Roll Inward: Left NEGATIVE, Right POSITIVE
      | (shoulder roll)                  | (shoulder roll)                  | Roll Outward: Both 0.0 (or Left POSITIVE, Right NEGATIVE)
---------------------------------------------------------------------------------------------------------
3     | openarm_left_joint3 (shoulder yaw)| openarm_right_joint3 (shoulder yaw)| Outward rotation: Both NEGATIVE
      |                                  |                                  | Inward rotation: Both POSITIVE
---------------------------------------------------------------------------------------------------------
4     | openarm_left_joint4              | openarm_right_joint4             | Bend Elbow Forward: Both POSITIVE
      | (elbow pitch)                    | (elbow pitch)                    | Straighten Elbow: Both 0.0 (or NEGATIVE)
---------------------------------------------------------------------------------------------------------
6     | openarm_left_joint6              | openarm_right_joint6             | Symmetrical Wave Outward: Both NEGATIVE
      | (wrist yaw)                      | (wrist yaw)                      | Symmetrical Wave Inward: Both POSITIVE
      |                                  |                                  | In-Unison Wave LEFT: Left NEGATIVE, Right POSITIVE
      |                                  |                                  | In-Unison Wave RIGHT: Left POSITIVE, Right NEGATIVE
=========================================================================================================

CRITICAL SPEED & FORMAT RULES:
1. Transition Time: The "transition_time" in your JSON response must be between 3.0 and 4.0 seconds. Never set it to 1.0 or 1.5, as that is too fast.
2. Sequence: You must output a sequence of 2 to 6 keyframes. For waving, oscillation between 2 keyframes (e.g. Left/Right or In/Out) is sufficient to loop.

Goal Command: "{user_command}"

You need to output a sequence of 2 to 6 keyframes to perform this action.
If the action is cyclic (like waving, clapping, dancing), design the keyframes so they can loop smoothly (i.e., the last keyframe connects back to the first).
Each keyframe is a list of exactly 18 joint angles.

Output your response EXACTLY in the following JSON format:
{{
  "loop": true,
  "transition_time": 3.0,
  "keyframes": [
    [q1, q2, ..., q18],
    [q1, q2, ..., q18]
  ],
  "reasoning": "Explain which joints were rotated to perform this movement."
}}
Do not write any markdown blocks or extra text outside the JSON.
"""
        max_retries = 3
        backoff_factor = 2.0
        wait_time = 1.5
        data = None

        for attempt in range(max_retries):
            try:
                response = self.client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                    ),
                )
                data = json.loads(response.text)
                break
            except Exception as e:
                self.get_logger().warn(f"Gemini API attempt {attempt+1} failed: {e}")
                if attempt == max_retries - 1:
                    self.get_logger().error(f"Failed to query Gemini API after {max_retries} attempts: {e}")
                    return
                self.get_logger().info(f"Retrying in {wait_time} seconds...")
                time.sleep(wait_time)
                wait_time *= backoff_factor

        try:
            if not data:
                return
            
            keyframes = data.get("keyframes", [])
            if not keyframes or len(keyframes) == 0:
                self.get_logger().error("Gemini returned empty keyframes.")
                return

            # Check that each keyframe has exactly 18 items
            valid_keyframes = []
            for kf in keyframes:
                if len(kf) == 18:
                    valid_keyframes.append(kf)
                else:
                    self.get_logger().error(f"Invalid keyframe length: {len(kf)}. Expected 18.")
            
            if valid_keyframes:
                self.transition_from_pose = list(self.current_q)
                self.transition_to_first_kf = True
                self.target_keyframes = valid_keyframes
                self.loop_motion = data.get("loop", True)
                t_time = data.get("transition_time", 3.0)
                self.transition_time = max(2.5, t_time)
                self.keyframe_idx = 0
                self.interpolation_t = 0.0
                print("\nGenerated Motion Reasoning:")
                print(data.get("reasoning", "No reasoning provided."))
                self.get_logger().info(f"Successfully loaded {len(self.target_keyframes)} keyframes. Initializing smooth transition from current pose...")
        except Exception as e:
            self.get_logger().error(f"Failed to query Gemini API: {e}")

    def timer_callback(self):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.joint_names

        dt = 0.02  # Timer period (50Hz)

        if self.target_keyframes:
            self.interpolation_t += dt / self.transition_time
            
            if self.transition_to_first_kf:
                # 1. Smoothly transition from current posture to the first keyframe
                if self.interpolation_t >= 1.0:
                    self.interpolation_t = 0.0
                    self.transition_to_first_kf = False
                    self.keyframe_idx = 0
                
                target_pose = self.target_keyframes[0]
                interpolated_q = []
                for i in range(18):
                    q_interp = self.transition_from_pose[i] + (target_pose[i] - self.transition_from_pose[i]) * min(self.interpolation_t, 1.0)
                    interpolated_q.append(q_interp)
                self.current_q = interpolated_q
            else:
                # 2. Main motion execution
                if self.interpolation_t >= 1.0:
                    self.interpolation_t = 0.0
                    self.keyframe_idx += 1
                    
                    if self.keyframe_idx >= len(self.target_keyframes):
                        if self.loop_motion:
                            self.keyframe_idx = 0
                        else:
                            self.keyframe_idx = len(self.target_keyframes) - 1
                            self.target_keyframes = [self.target_keyframes[-1]]  # lock
                
                current_kf = self.target_keyframes[self.keyframe_idx]
                next_kf_idx = (self.keyframe_idx + 1) % len(self.target_keyframes) if self.loop_motion else min(self.keyframe_idx + 1, len(self.target_keyframes) - 1)
                next_kf = self.target_keyframes[next_kf_idx]

                interpolated_q = []
                for i in range(18):
                    q_interp = current_kf[i] + (next_kf[i] - current_kf[i]) * min(self.interpolation_t, 1.0)
                    interpolated_q.append(q_interp)
                self.current_q = interpolated_q

        msg.position = self.current_q
        self.publisher_.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    node = GeminiMotionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
