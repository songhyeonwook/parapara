#!/usr/bin/env python3
import os
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from geometry_msgs.msg import PoseStamped
from cv_bridge import CvBridge
from PIL import Image as PILImage
from dotenv import load_dotenv
import json

class GeminiVlaNode(Node):
    def __init__(self):
        super().__init__('gemini_vla_node')
        
        # Load API key
        dotenv_path = os.path.join(os.path.dirname(__file__), '../.env')
        load_dotenv(dotenv_path)
        api_key = os.getenv("GEMINI_API_KEY")
        
        if not api_key:
            self.get_logger().error("GEMINI_API_KEY not found in .env!")
            
        # Initialize Gemini SDK
        try:
            from google import genai
            self.client = genai.Client(api_key=api_key)
        except ImportError:
            self.get_logger().error("google-genai library not found. Run pip install google-genai.")
            self.client = None

        self.bridge = CvBridge()
        self.latest_cv_image = None

        # Subscribers
        # In Gazebo, the camera plugin publishes to this topic
        self.img_sub = self.create_subscription(
            Image,
            '/camera/image_raw',
            self.image_callback,
            10
        )

        # Command subscriber (triggers Gemini evaluation)
        self.cmd_sub = self.create_subscription(
            String,
            '/gemini/command',
            self.command_callback,
            10
        )

        # Publishers to send target coordinates to the Pinocchio controller node or inverse kinematics solver
        self.left_target_pub = self.create_publisher(PoseStamped, '/robot/left_arm/target_pose', 10)
        self.right_target_pub = self.create_publisher(PoseStamped, '/robot/right_arm/target_pose', 10)

        self.get_logger().info("Gemini VLA ROS 2 Node initialized. Listening on /camera/image_raw and /gemini/command...")

    def image_callback(self, msg):
        # Keep track of latest image from Gazebo
        self.latest_cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='rgb8')

    def command_callback(self, msg):
        user_command = msg.data
        if self.latest_cv_image is None:
            self.get_logger().warn("No image received from Gazebo camera yet!")
            return

        if self.client is None:
            self.get_logger().error("Gemini client is not initialized!")
            return

        self.get_logger().info(f"Received VLA Command: '{user_command}'. Querying Gemini...")

        # Convert OpenCV image to PIL Image
        pil_img = PILImage.fromarray(self.latest_cv_image)

        prompt = f"""
You are a high-level VLA (Vision-Language-Action) planner for a bimanual OpenArm v2.0 robot spawned in Gazebo.
The user command is: "{user_command}"

Estimate the target 3D coordinate [x, y, z] for the left and right end-effectors to fulfill the user's command.
Output your response EXACTLY in the following JSON format:
{{
  "left_target": [x, y, z],
  "right_target": [x, y, z]
}}
Do not write any other text or markdown block wrappers.
"""

        try:
            from google.genai import types
            response = self.client.models.generate_content(
                model='gemini-2.5-flash',
                contents=[pil_img, prompt],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                ),
            )
            result = json.loads(response.text)
            self.get_logger().info(f"Gemini VLA coordinates: {result}")

            # Publish Target Poses to the robot controller
            self.publish_target(self.left_target_pub, result["left_target"])
            self.publish_target(self.right_target_pub, result["right_target"])

        except Exception as e:
            self.get_logger().error(f"Failed to query Gemini: {e}")

    def publish_target(self, publisher, coords):
        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.header.frame_id = 'world'
        pose.pose.position.x = float(coords[0])
        pose.pose.position.y = float(coords[1])
        pose.pose.position.z = float(coords[2])
        pose.pose.orientation.w = 1.0  # Identity orientation
        publisher.publish(pose)

def main(args=None):
    rclpy.init(args=args)
    node = GeminiVlaNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
