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

# Load API key from the user's .env file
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

def get_dance_prompt(dance_name):
    return f"""
You are a joint trajectory planner for a bimanual OpenArm v2.0 robot.
We want to generate a creative dance motion sequence for the robot: "{dance_name}".

The robot has 18 joints (all angles in radians). Here is the configuration:

LEFT ARM joints (0 to 8 in keyframe arrays):
0. openarm_left_joint1 (shoulder pitch): [-3.49 to 1.39] (NEGATIVE swings/lifts arm forward/up in front of the body)
1. openarm_left_joint2 (shoulder roll): [-3.31 to 0.17] (NEGATIVE swings/rolls arm inward across the chest, 0.0 is neutral/outward)
2. openarm_left_joint3 (shoulder yaw / upper arm roll): [-1.57 to 1.57]
3. openarm_left_joint4 (elbow pitch): [0.0 to 2.44] (POSITIVE bends elbow forward/up)
4. openarm_left_joint5 (forearm roll): [-1.57 to 1.57]
5. openarm_left_joint6 (wrist pitch/yaw - waving): [-0.78 to 0.78]
6. openarm_left_joint7 (wrist roll): [-1.57 to 1.57]
7. openarm_left_finger_joint1: [0.0 to 0.05] (gripper open)
8. openarm_left_finger_joint2: [-0.05 to 0.0] (gripper open)

RIGHT ARM joints (9 to 17 in keyframe arrays):
9. openarm_right_joint1 (shoulder pitch): [-1.39 to 3.49] (POSITIVE swings/lifts arm forward/up in front of the body)
10. openarm_right_joint2 (shoulder roll): [-0.17 to 3.31] (POSITIVE swings/rolls arm inward across the chest, 0.0 is neutral/outward)
11. openarm_right_joint3 (shoulder yaw / upper arm roll): [-1.57 to 1.57]
12. openarm_right_joint4 (elbow pitch): [0.0 to 2.44] (POSITIVE bends elbow forward/up)
13. openarm_right_joint5 (forearm roll): [-1.57 to 1.57]
14. openarm_right_joint6 (wrist pitch/yaw - waving): [-0.78 to 0.78]
15. openarm_right_joint7 (wrist roll): [-1.57 to 1.57]
16. openarm_right_finger_joint1: [0.0 to 0.05] (gripper open)
17. openarm_right_finger_joint2: [-0.05 to 0.0] (gripper open)

JOINT DIRECTION & SYMMETRY GUIDE:
- Swings/lifts arms forward: Left pitch (joint 0) goes NEGATIVE, Right pitch (joint 9) goes POSITIVE.
- Swings/rolls arms inward: Left roll (joint 1) goes NEGATIVE, Right roll (joint 10) goes POSITIVE.
- Bend elbow: Both elbow pitches (joints 3 and 12) go POSITIVE.
- Symmetrical waving: Use wrist joint 5 (left) and 14 (right) alternating signs or moving in unison.

Design a sequence of 6 to 12 keyframes that represent the dance "{dance_name}".
Ensure the movements are expressive, range-limited, and safe.
For a continuous loop, the last keyframe should transition smoothly back to the first keyframe.

You MUST output your response EXACTLY in the following JSON format:
{{
  "dance_name": "{dance_name}",
  "loop": true,
  "transition_time": 0.6,
  "keyframes": [
    [q0, q1, ..., q17],
    [q0, q1, ..., q17],
    ...
  ],
  "reasoning": "Explain the choreography style, joint coordinates, and rhythm used for this dance."
}}
Do not write any markdown blocks or extra text outside the JSON.
"""

def main():
    urdf_path = "/home/shw/pinocchio/openarm_description/assets/robot/openarm_v2.0/urdf/example/v2.urdf"

    # Initialize Gemini Client
    client = genai.Client(api_key=api_key)

    print("\n" + "="*60)
    print("           OPENARM GEMINI DANCE TRAJECTORY GENERATOR")
    print("="*60)
    print("Select Gemini Model:")
    print(" 1. gemini-robotics-er-1.6-preview (Robotics VLA Model)")
    print(" 2. gemini-3.5-flash (Latest high-speed multimodal API)")
    print(" 3. gemini-2.5-flash (Standard model)")
    
    choice = input("Select model (1-3) [Default 1]: ").strip()
    if choice == "2":
        model_name = "gemini-3.5-flash"
    elif choice == "3":
        model_name = "gemini-2.5-flash"
    else:
        model_name = "gemini-robotics-er-1.6-preview"
        
    print(f"\nUsing model: {model_name}")

    print("\nEnter a dance style you want the robot to perform.")
    print("Examples:")
    print(" - 'Gangnam Style' (Riding horse dance)")
    print(" - 'Macarena' (Extending arms, hands to head/waist)")
    print(" - 'Disco Point' (Pointing arms diagonally up and down)")
    print(" - 'The Robot Dance' (Sharp, structured joint adjustments)")
    print(" - 'Arm Wave Dance' (Fluid left-to-right arm transitions)")
    
    dance_name = input("\nDance Name: ").strip()
    if not dance_name:
        dance_name = "Disco Point"
        print(f"Empty input. Using default: '{dance_name}'")

    prompt = get_dance_prompt(dance_name)
    
    print(f"\nQuerying {model_name} to choreograph the dance...")
    try:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
            ),
        )
        
        # Clean up code blocks if model ignores the prompt format rule
        resp_text = response.text.strip()
        if resp_text.startswith("```json"):
            resp_text = resp_text[7:]
        if resp_text.endswith("```"):
            resp_text = resp_text[:-3]
        resp_text = resp_text.strip()
        
        dance_data = json.loads(resp_text)
        
    except Exception as e:
        print(f"\nError calling Gemini API: {e}")
        print("Falling back to a hardcoded Disco Point dance...")
        # Fallback trajectory if API fails
        dance_data = {
            "dance_name": "Disco Point (Fallback)",
            "loop": True,
            "transition_time": 0.6,
            "keyframes": [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [-1.5, -0.5, 0.0, 1.2, 0.0, -0.4, 0.0, 0.03, -0.03, 1.5, 0.5, 0.0, 1.2, 0.0, 0.4, 0.0, 0.03, -0.03],
                [-2.0, -0.8, 0.0, 0.5, 0.0, 0.4, 0.0, 0.03, -0.03, 0.5, 0.2, 0.0, 1.8, 0.0, -0.4, 0.0, 0.03, -0.03],
                [-1.5, -0.5, 0.0, 1.2, 0.0, -0.4, 0.0, 0.03, -0.03, 1.5, 0.5, 0.0, 1.2, 0.0, 0.4, 0.0, 0.03, -0.03],
                [0.5, 0.2, 0.0, 1.8, 0.0, -0.4, 0.0, 0.03, -0.03, -2.0, -0.8, 0.0, 0.5, 0.0, 0.4, 0.0, 0.03, -0.03]
            ],
            "reasoning": "Simple fallback pointing motion where one arm points up while the other points down."
        }

    print("\n" + "="*50)
    print(f"Dance Choreography: {dance_data.get('dance_name')}")
    print("="*50)
    print(f"Reasoning:\n{dance_data.get('reasoning')}")
    print(f"Number of keyframes generated: {len(dance_data.get('keyframes'))}")
    print(f"Step transition time: {dance_data.get('transition_time')} seconds")
    print("="*50)

    # Save to a local json file for reference
    traj_path = "/home/shw/pinocchio/output/dance_trajectory.json"
    with open(traj_path, "w") as f:
        json.dump(dance_data, f, indent=2)
    print(f"Trajectory saved to: {traj_path}")

    # ========================================================
    # 2. RUN PYBULLET SIMULATION VISUALIZER
    # ========================================================
    print("\nLaunching PyBullet simulator to play the dance motion...")
    
    # Initialize PyBullet
    physicsClient = p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")
    
    # Load model in Pinocchio for mapping
    model = pin.buildModelFromUrdf(urdf_path)
    
    # Load Robot in PyBullet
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

    # Setup visualizer camera
    p.resetDebugVisualizerCamera(
        cameraDistance=1.2,
        cameraYaw=60,
        cameraPitch=-20,
        cameraTargetPosition=[0, 0, 0.35],
    )

    # Simulation parameters
    keyframes = dance_data["keyframes"]
    loop = dance_data.get("loop", True)
    transition_time = dance_data.get("transition_time", 0.6)
    
    # We want a smooth loop
    current_q = [0.0] * 18
    keyframe_idx = 0
    t_interp = 0.0
    dt = 0.01  # PyBullet control rate
    
    # Add target markers or floor lights for aesthetic wows
    floor_light_left_visual = p.createVisualShape(p.GEOM_CYLINDER, radius=0.15, length=0.01, rgbaColor=[1, 0, 1, 0.4])
    floor_light_left = p.createMultiBody(baseVisualShapeIndex=floor_light_left_visual, basePosition=[0.1, 0.25, 0.005])
    
    floor_light_right_visual = p.createVisualShape(p.GEOM_CYLINDER, radius=0.15, length=0.01, rgbaColor=[0, 1, 1, 0.4])
    floor_light_right = p.createMultiBody(baseVisualShapeIndex=floor_light_right_visual, basePosition=[0.1, -0.25, 0.005])

    # Run loop
    print("\nPlaying dance... Press Ctrl+C in terminal or close GUI to stop.")
    
    # Smooth start: transition from home (all zeros) to the first keyframe
    home_pose = [0.0] * 18
    first_kf = keyframes[0]
    
    for t_step in range(100):
        alpha = t_step / 100.0
        interpolated = [home_pose[i] + (first_kf[i] - home_pose[i]) * alpha for i in range(18)]
        target_positions = [interpolated[i] for i in pin_joint_indices]
        p.setJointMotorControlArray(
            bodyUniqueId=robot_id,
            jointIndices=pb_joint_indices,
            controlMode=p.POSITION_CONTROL,
            targetPositions=target_positions,
            forces=[50.0] * len(pb_joint_indices),
        )
        p.stepSimulation()
        time.sleep(dt)
        
    try:
        while p.getConnectionInfo(physicsClient)["isConnected"]:
            # Interpolate
            t_interp += dt / transition_time
            if t_interp >= 1.0:
                t_interp = 0.0
                keyframe_idx += 1
                if keyframe_idx >= len(keyframes):
                    if loop:
                        keyframe_idx = 0
                    else:
                        keyframe_idx = len(keyframes) - 1
                        print("Dance sequence completed.")
                        break

            curr_kf = keyframes[keyframe_idx]
            next_kf_idx = (keyframe_idx + 1) % len(keyframes) if loop else min(keyframe_idx + 1, len(keyframes) - 1)
            next_kf = keyframes[next_kf_idx]

            # Linear interpolation
            interpolated = []
            for i in range(18):
                interpolated.append(curr_kf[i] + (next_kf[i] - curr_kf[i]) * t_interp)

            # Control PyBullet motors
            target_positions = [interpolated[i] for i in pin_joint_indices]
            p.setJointMotorControlArray(
                bodyUniqueId=robot_id,
                jointIndices=pb_joint_indices,
                controlMode=p.POSITION_CONTROL,
                targetPositions=target_positions,
                forces=[50.0] * len(pb_joint_indices),
            )

            # Change floor light colors based on keyframe for dynamic stage lighting
            glow_left = [0.5 + 0.5 * np.sin(time.time() * 5), 0.0, 0.5 + 0.5 * np.cos(time.time() * 5), 0.4]
            glow_right = [0.0, 0.5 + 0.5 * np.cos(time.time() * 5), 0.5 + 0.5 * np.sin(time.time() * 5), 0.4]
            p.changeVisualShape(floor_light_left, -1, rgbaColor=glow_left)
            p.changeVisualShape(floor_light_right, -1, rgbaColor=glow_right)

            p.stepSimulation()
            time.sleep(dt)
            
    except KeyboardInterrupt:
        print("\nStopping simulation.")
    finally:
        p.disconnect()
        print("Disconnected from simulator.")

if __name__ == "__main__":
    main()
