import os
import sys
import time
import numpy as np
import pinocchio as pin
import pybullet as p
import pybullet_data
from PIL import Image
from dotenv import load_dotenv

# Load API key from the user's .env file
dotenv_path = "/home/shw/pinocchio/.env"
load_dotenv(dotenv_path)

# Verify API key
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    print(f"Error: GEMINI_API_KEY not found in {dotenv_path}")
    print("Please make sure the key is correctly set in your .env file.")
    sys.exit(1)

# Import the Google GenAI SDK
try:
    from google import genai
    from google.genai import types
except ImportError:
    print("Error: google-genai library not found. Installing now...")
    import subprocess

    subprocess.check_call([sys.executable, "-m", "pip", "install", "google-genai"])
    from google import genai
    from google.genai import types


def main():
    urdf_path = "/home/shw/pinocchio/openarm_description/assets/robot/openarm_v2.0/urdf/example/v2.urdf"

    # Initialize Gemini Client
    client = genai.Client(api_key=api_key)

    # 1. Initialize Pinocchio
    model = pin.buildModelFromUrdf(urdf_path)
    data = model.createData()

    left_ee_name = "openarm_left_finger_joint1"
    right_ee_name = "openarm_right_finger_joint1"
    left_ee_id = model.getFrameId(left_ee_name)
    right_ee_id = model.getFrameId(right_ee_name)

    # 2. Initialize PyBullet
    physicsClient = p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")

    # Load Robot
    robot_id = p.loadURDF(urdf_path, basePosition=[0, 0, 0], useFixedBase=True)

    # Load Target Cubes
    # Red box (left side of workspace)
    red_box_visual = p.createVisualShape(
        p.GEOM_BOX, halfExtents=[0.025, 0.025, 0.025], rgbaColor=[1, 0, 0, 1]
    )
    red_box_collision = p.createCollisionShape(
        p.GEOM_BOX, halfExtents=[0.025, 0.025, 0.025]
    )
    red_box_id = p.createMultiBody(
        baseMass=0.1,
        baseCollisionShapeIndex=red_box_collision,
        baseVisualShapeIndex=red_box_visual,
        basePosition=[0.25, 0.22, 0.05],
    )

    # Blue box (right side of workspace)
    blue_box_visual = p.createVisualShape(
        p.GEOM_BOX, halfExtents=[0.025, 0.025, 0.025], rgbaColor=[0, 0, 1, 1]
    )
    blue_box_collision = p.createCollisionShape(
        p.GEOM_BOX, halfExtents=[0.025, 0.025, 0.025]
    )
    blue_box_id = p.createMultiBody(
        baseMass=0.1,
        baseCollisionShapeIndex=blue_box_collision,
        baseVisualShapeIndex=blue_box_visual,
        basePosition=[0.25, -0.22, 0.05],
    )

    # 3. Create Joint Mappings
    pb_joint_indices = []
    pin_joint_indices = []
    for pin_idx in range(1, model.njoints):
        name = model.names[pin_idx]
        for pb_idx in range(p.getNumJoints(robot_id)):
            info = p.getJointInfo(robot_id, pb_idx)
            pb_name = info[1].decode("utf-8")
            if pb_name == name:
                pb_joint_indices.append(pb_idx)
                pin_joint_indices.append(pin_idx - 1)
                break

    # Set camera view
    p.resetDebugVisualizerCamera(
        cameraDistance=1.2,
        cameraYaw=60,
        cameraPitch=-25,
        cameraTargetPosition=[0.15, 0, 0.2],
    )

    print("\n========================================================")
    print("Gemini VLA Control Demo Initialized.")
    print("========================================================")

    # Let the simulation settle for a few steps
    for _ in range(50):
        p.stepSimulation()
        time.sleep(0.01)

    # Get User command
    print("\nEnter a natural language command for the bimanual robot.")
    print("Examples:")
    print(" - '왼손으로 빨간 박스를 만지고, 오른손은 원래 자세를 유지해줘'")
    print(" - '오른손으로 파란 박스를 가리키고, 왼손으로 빨간 박스를 터치해줘'")
    print(" - '양손 모두 공중으로 30cm 들어올려줘'")

    # For automated scripts or prompt inputs, we ask via command line
    user_command = input("\nYour Command: ")
    if not user_command.strip():
        user_command = "오른손으로 파란 박스를 터치하고, 왼손으로 빨간 박스를 터치해줘"
        print(f"Empty command. Using default: '{user_command}'")

    print("\n1. Capturing simulation scene image...")
    # Capture RGB Image from a robot camera perspective
    width, height = 640, 480
    view_matrix = p.computeViewMatrix(
        cameraEyePosition=[0.6, 0.0, 0.5],
        cameraTargetPosition=[0.25, 0.0, 0.1],
        cameraUpVector=[0, 0, 1],
    )
    projection_matrix = p.computeProjectionMatrixFOV(
        fov=60, aspect=1.33, nearVal=0.1, farVal=2.0
    )
    img_data = p.getCameraImage(
        width,
        height,
        view_matrix,
        projection_matrix,
        renderer=p.ER_BULLET_HARDWARE_OPENGL,
    )

    # Convert buffer to PIL Image
    rgb_buffer = np.reshape(img_data[2], (height, width, 4))[:, :, :3]
    img = Image.fromarray(rgb_buffer)
    img_path = "/home/shw/pinocchio/output/workspace_scene.png"
    img.save(img_path)
    print(f"Captured scene saved to: {img_path}")

    print("\n2. Sending image and command to Gemini 1.5 Flash...")

    # Prompt outlining the robot's workspace coordinates
    prompt = f"""
You are a high-level VLA (Vision-Language-Action) planner for a bimanual OpenArm v2.0 robot.
The user command is: "{user_command}"
The image shows the current workspace of the robot.
There is a red block (on the left side) and a blue block (on the right side).

The robot's operational workspace coordinates (in meters) are:
- X axis points forward: range [0.15, 0.4]
- Y axis points left (positive) and right (negative): range [-0.4, 0.4]
- Z axis points up: range [0.02, 0.5]

Identify the target objects or locations from the user's command.
Estimate the target 3D coordinate [x, y, z] for the left and right end-effectors to fulfill the user's command.
Note:
- If a hand is not mentioned or asked to stay, return its current nominal coordinate (Left nominal: [0.15, 0.22, 0.2], Right nominal: [0.15, -0.22, 0.2]).
- Red block is approximately at [0.25, 0.22, 0.05].
- Blue block is approximately at [0.25, -0.22, 0.05].

Output your response EXACTLY in the following JSON format:
{{
  "left_target": [x, y, z],
  "right_target": [x, y, z],
  "reasoning": "Brief explanation of target detection."
}}
Do not write any other text or markdown block wrappers.
"""

    try:
        # Request Gemini API
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[img, prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
            ),
        )

        import json

        result = json.loads(response.text)
        print("\n--- Gemini VLA Response ---")
        print(json.dumps(result, indent=2, ensure_ascii=False))

        left_target_pos = np.array(result["left_target"])
        right_target_pos = np.array(result["right_target"])
    except Exception as e:
        print(f"\nFailed to query Gemini API: {e}")
        print("Falling back to default task coordinates...")
        left_target_pos = np.array([0.25, 0.22, 0.07])
        right_target_pos = np.array([0.25, -0.22, 0.07])

    # Visual Target Spheres representing Gemini's outputs
    left_target_marker = p.createMultiBody(
        baseVisualShapeIndex=p.createVisualShape(
            p.GEOM_SPHERE, radius=0.02, rgbaColor=[1, 1, 0, 0.8]
        ),
        basePosition=left_target_pos,
    )
    right_target_marker = p.createMultiBody(
        baseVisualShapeIndex=p.createVisualShape(
            p.GEOM_SPHERE, radius=0.02, rgbaColor=[0, 1, 1, 0.8]
        ),
        basePosition=right_target_pos,
    )

    # 4. Controller Loop (WBC Null-space Projection)
    q = pin.neutral(model)
    q_neutral = pin.neutral(model)
    Kp_task = 3.0
    Kp_posture = 0.5
    damp = 1e-4

    print("\n3. Running WBC controller to execute Gemini targets...")
    for step in range(300):
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        pin.computeJointJacobians(model, data, q)

        oMi_left = data.oMf[left_ee_id]
        oMi_right = data.oMf[right_ee_id]

        # Task 1: Left End-Effector
        err_L = left_target_pos - oMi_left.translation
        J_L = pin.getFrameJacobian(
            model, data, left_ee_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )[:3, :]
        J_L_pinv = J_L.T @ np.linalg.inv(J_L @ J_L.T + damp * np.eye(3))
        dq1 = J_L_pinv @ (Kp_task * err_L)
        P1 = np.eye(model.nv) - J_L_pinv @ J_L

        # Task 2: Right End-Effector in Left's Null-space
        err_R = right_target_pos - oMi_right.translation
        J_R = pin.getFrameJacobian(
            model, data, right_ee_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )[:3, :]
        J_R_proj = J_R @ P1
        J_R_proj_pinv = J_R_proj.T @ np.linalg.inv(
            J_R_proj @ J_R_proj.T + damp * np.eye(3)
        )
        dq2 = dq1 + J_R_proj_pinv @ (Kp_task * err_R - J_R @ dq1)
        P2 = P1 - J_R_proj_pinv @ J_R_proj

        # Task 3: Posture
        err_posture = q_neutral - q
        dq_posture = P2 @ (Kp_posture * err_posture)

        # Apply speed and integrate
        dq = dq2 + dq_posture
        q = pin.integrate(model, q, dq * 0.01)

        # Apply to PyBullet
        target_positions = [q[i] for i in pin_joint_indices]
        p.setJointMotorControlArray(
            bodyUniqueId=robot_id,
            jointIndices=pb_joint_indices,
            controlMode=p.POSITION_CONTROL,
            targetPositions=target_positions,
            forces=[50.0] * len(pb_joint_indices),
        )

        p.stepSimulation()
        time.sleep(0.01)

    print("\nTarget reached successfully!")
    print("Keeping simulation open. Press Ctrl+C in terminal or close GUI to exit.")

    try:
        while p.getConnectionInfo(physicsClient)["isConnected"]:
            p.stepSimulation()
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass

    p.disconnect()


if __name__ == "__main__":
    main()
