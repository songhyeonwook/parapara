#!/usr/bin/env python3
import os
import sys
import time
import json
import numpy as np
import pinocchio as pin
import pybullet as p
import pybullet_data
from dotenv import load_dotenv

# Load API key
dotenv_path = "/home/shw/pinocchio/.env"
load_dotenv(dotenv_path)
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print(f"Error: GEMINI_API_KEY not found in {dotenv_path}")
    sys.exit(1)

# Import the Google GenAI SDK
try:
    from google import genai
    from google.genai import types
except ImportError:
    print("google-genai library not found. Installing now...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "google-genai"])
    from google import genai
    from google.genai import types

def main():
    video_path = "/home/shw/pinocchio/video/Screencast from 07-02-2026 04_22_26 PM.mp4"
    urdf_path = "/home/shw/pinocchio/openarm_description/assets/robot/openarm_v2.0/urdf/example/v2.urdf"

    if not os.path.exists(video_path):
        print(f"Error: Video file not found at {video_path}")
        sys.exit(1)

    client = genai.Client(api_key=api_key)

    # 1. Upload Video File to Gemini Multimodal Storage
    print(f"Uploading video file '{os.path.basename(video_path)}' to Gemini API...")
    uploaded_file = client.files.upload(file=video_path)
    print(f"Uploaded file name: {uploaded_file.name}")
    print("Waiting for Gemini to finish processing the video file...")
    
    # Wait for processing
    while uploaded_file.state.name == "PROCESSING":
        print(".", end="", flush=True)
        time.sleep(2)
        uploaded_file = client.files.get(name=uploaded_file.name)
        
    if uploaded_file.state.name == "FAILED":
        print(f"\nError: Video processing failed in Gemini storage.")
        sys.exit(1)
        
    print(f"\nVideo file is ready (State: {uploaded_file.state.name})")

    # 2. Multimodal VLA Prompt mapping video motions to OpenArm joint constraints
    prompt = """
You are a multimodal robotics VLA (Vision-Language-Action) retargeting model for the bimanual OpenArm v2.0 robot.
Analyze the human dancing/moving in the uploaded video file.
Map their arm motions (shoulders, elbows, wrists) to the 18 joints of OpenArm v2.0.

The robot joint specs (in radians) are:

LEFT ARM joints (0 to 8 in keyframe arrays):
0. openarm_left_joint1 (shoulder pitch): [-3.49 to 1.39] (NEGATIVE swings/lifts arm forward/up in front of the body)
1. openarm_left_joint2 (shoulder roll): [-3.31 to 0.17] (NEGATIVE swings/rolls arm inward across the chest, 0.0 is neutral/outward)
2. openarm_left_joint3 (shoulder yaw / upper arm roll): [-1.57 to 1.57]
3. openarm_left_joint4 (elbow pitch): [0.0 to 2.44] (POSITIVE bends elbow forward/up)
4. openarm_left_joint5 (forearm roll): [-1.57 to 1.57]
5. openarm_left_joint6 (wrist pitch/yaw - waving): [-0.78 to 0.78]
6. openarm_left_joint7 (wrist roll): [-1.57 to 1.57]
7. openarm_left_finger_joint1: [0.0 to 0.05] (gripper)
8. openarm_left_finger_joint2: [-0.05 to 0.0] (gripper)

RIGHT ARM joints (9 to 17 in keyframe arrays):
9. openarm_right_joint1 (shoulder pitch): [-1.39 to 3.49] (POSITIVE swings/lifts arm forward/up in front of the body)
10. openarm_right_joint2 (shoulder roll): [-0.17 to 3.31] (POSITIVE swings/rolls arm inward across the chest, 0.0 is neutral/outward)
11. openarm_right_joint3 (shoulder yaw / upper arm roll): [-1.57 to 1.57]
12. openarm_right_joint4 (elbow pitch): [0.0 to 2.44] (POSITIVE bends elbow forward/up)
13. openarm_right_joint5 (forearm roll): [-1.57 to 1.57]
14. openarm_right_joint6 (wrist pitch/yaw - waving): [-0.78 to 0.78]
15. openarm_right_joint7 (wrist roll): [-1.57 to 1.57]
16. openarm_right_finger_joint1: [0.0 to 0.05] (gripper)
17. openarm_right_finger_joint2: [-0.05 to 0.0] (gripper)

Map the dynamic changes in the person's pose over time to a series of 8 to 12 keyframes.
The sequence should loop smoothly (last keyframe flows back to the first).
Ensure all angles stay strictly within the joint limits defined above.

You MUST output your response EXACTLY in the following JSON format:
{
  "dance_name": "Video Mimicry",
  "loop": true,
  "transition_time": 0.5,
  "keyframes": [
    [q0, q1, ..., q17],
    [q0, q1, ..., q17],
    ...
  ],
  "reasoning": "Detailed analysis of how the shoulders, elbows, and wrists in the video were mapped to the 18 joints."
}
Do not write any markdown blocks or extra text outside the JSON.
"""

    print("Querying gemini-2.5-flash with the video file...")
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[uploaded_file, prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
            ),
        )

        resp_text = response.text.strip()
        if resp_text.startswith("```json"):
            resp_text = resp_text[7:]
        if resp_text.endswith("```"):
            resp_text = resp_text[:-3]
        resp_text = resp_text.strip()

        dance_data = json.loads(resp_text)
        print("\nSuccessfully parsed trajectory from video!")
        print(f"Reasoning:\n{dance_data.get('reasoning')}")
        
        traj_path = "/home/shw/pinocchio/output/video_dance_trajectory.json"
        with open(traj_path, "w") as f:
            json.dump(dance_data, f, indent=2)
        print(f"Trajectory saved to: {traj_path}")
        
    except Exception as e:
        print(f"Error querying multimodal API: {e}")
        sys.exit(1)
        
    finally:
        # Clean up the file in Google storage
        print("Cleaning up video file in Google storage...")
        client.files.delete(name=uploaded_file.name)

    # 3. PLAY IN PYBULLET
    print("\nLaunching PyBullet simulator to play the retargeted dance trajectory...")
    physicsClient = p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")
    
    # Load Robot
    model = pin.buildModelFromUrdf(urdf_path)
    robot_id = p.loadURDF(urdf_path, basePosition=[0, 0, 0], useFixedBase=True)
    
    # Map Active Joint Indices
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

    p.resetDebugVisualizerCamera(
        cameraDistance=1.2,
        cameraYaw=60,
        cameraPitch=-20,
        cameraTargetPosition=[0, 0, 0.35],
    )

    # Setup glowing floor lights
    floor_light_left_visual = p.createVisualShape(p.GEOM_CYLINDER, radius=0.15, length=0.01, rgbaColor=[1, 0, 1, 0.4])
    floor_light_left = p.createMultiBody(baseVisualShapeIndex=floor_light_left_visual, basePosition=[0.1, 0.25, 0.005])
    floor_light_right_visual = p.createVisualShape(p.GEOM_CYLINDER, radius=0.15, length=0.01, rgbaColor=[0, 1, 1, 0.4])
    floor_light_right = p.createMultiBody(baseVisualShapeIndex=floor_light_right_visual, basePosition=[0.1, -0.25, 0.005])

    keyframes = dance_data["keyframes"]
    loop = dance_data.get("loop", True)
    transition_time = dance_data.get("transition_time", 0.5)
    
    keyframe_idx = 0
    t_interp = 0.0
    dt = 0.01

    try:
        while p.getConnectionInfo(physicsClient)["isConnected"]:
            t_interp += dt / transition_time
            if t_interp >= 1.0:
                t_interp = 0.0
                keyframe_idx += 1
                if keyframe_idx >= len(keyframes):
                    if loop:
                        keyframe_idx = 0
                    else:
                        break

            curr_kf = keyframes[keyframe_idx]
            next_kf_idx = (keyframe_idx + 1) % len(keyframes) if loop else min(keyframe_idx + 1, len(keyframes) - 1)
            next_kf = keyframes[next_kf_idx]

            interpolated = [curr_kf[i] + (next_kf[i] - curr_kf[i]) * t_interp for i in range(18)]
            target_positions = [interpolated[i] for i in pin_joint_indices]
            
            p.setJointMotorControlArray(
                bodyUniqueId=robot_id,
                jointIndices=pb_joint_indices,
                controlMode=p.POSITION_CONTROL,
                targetPositions=target_positions,
                forces=[50.0] * len(pb_joint_indices),
            )

            # Change light glow
            glow_left = [0.5 + 0.5 * np.sin(time.time() * 5), 0.0, 0.5 + 0.5 * np.cos(time.time() * 5), 0.4]
            glow_right = [0.0, 0.5 + 0.5 * np.cos(time.time() * 5), 0.5 + 0.5 * np.sin(time.time() * 5), 0.4]
            p.changeVisualShape(floor_light_left, -1, rgbaColor=glow_left)
            p.changeVisualShape(floor_light_right, -1, rgbaColor=glow_right)

            p.stepSimulation()
            time.sleep(dt)

    except KeyboardInterrupt:
        pass
    finally:
        p.disconnect()

if __name__ == "__main__":
    main()
