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

def read_skeleton_coordinates(file_path):
    """
    Reads the skeleton coordinates from the text file and groups them by frame.
    """
    frames_data = {}
    fps = 30.0
    if not os.path.exists(file_path):
        print(f"Error: Coordinate log not found at {file_path}")
        sys.exit(1)
        
    with open(file_path, "r") as f:
        lines = f.readlines()
        
    for line in lines:
        if line.startswith("# FPS:"):
            try:
                fps = float(line.strip().split(":")[1].strip())
            except ValueError:
                pass
            continue
        parts = line.strip().split(",")
        if len(parts) < 9:
            continue
        try:
            frame = int(parts[0])
            joint = parts[1]
            x_w = float(parts[6])
            y_w = float(parts[7])
            z_w = float(parts[8])
            
            if frame not in frames_data:
                frames_data[frame] = {}
            frames_data[frame][joint] = [x_w, y_w, z_w]
        except ValueError:
            continue
            
    return frames_data, fps

def main():
    urdf_path = "/home/shw/pinocchio/openarm_description/assets/robot/openarm_v2.0/urdf/example/v2.urdf"
    coords_path = "/home/shw/pinocchio/video/Screencast_skeleton_coordinates.txt"

    # 1. Load and downsample skeleton coordinates
    print(f"Loading skeleton coordinates from {coords_path}...")
    all_frames, video_fps = read_skeleton_coordinates(coords_path)
    frame_indices = sorted(list(all_frames.keys()))
    
    if len(frame_indices) == 0:
        print("Error: No frame data found.")
        sys.exit(1)

    # 2. Upload video and query Gemini API
    client = genai.Client(api_key=api_key)
    
    # Use gemini-robotics-er-1.6-preview by default. Can switch model via command line args.
    model_name = "gemini-robotics-er-1.6-preview"
    if len(sys.argv) > 1 and "--flash" in sys.argv:
        model_name = "gemini-2.5-flash"
    elif len(sys.argv) > 1 and "--pro" in sys.argv:
        model_name = "gemini-2.5-pro"

    # Define video path to upload (using the 2x slowed-down video for high temporal resolution)
    video_path = "/home/shw/pinocchio/video/Screencast_skeleton_output_slowed_2x.mp4"
    if not os.path.exists(video_path):
        video_path = "/home/shw/pinocchio/video/Screencast_skeleton_output.mp4"

    print(f"Uploading video file to Gemini API: {video_path}...")
    uploaded_file = client.files.upload(file=video_path)
    print("Waiting for video to be processed by Gemini...")
    while uploaded_file.state.name == "PROCESSING":
        time.sleep(2)
        uploaded_file = client.files.get(name=uploaded_file.name)
        
    if uploaded_file.state.name == "FAILED":
        print(f"Error: Video processing failed: {uploaded_file.error.message}")
        sys.exit(1)
        
    print(f"Video uploaded successfully. URI: {uploaded_file.uri}")

    # Set keyframe count (defaults to 60 for high frequency ~7Hz tracking) or parse command line argument
    num_key_frames = 60
    for arg in sys.argv:
        if arg.startswith("--keyframes="):
            try:
                num_key_frames = int(arg.split("=")[1])
            except ValueError:
                pass

    # Calculate exact transition time to match the video speed
    video_duration = len(frame_indices) / video_fps
    computed_transition_time = video_duration / num_key_frames

    print(f"Computed transition time for {num_key_frames} keyframes over {video_duration:.3f}s: {computed_transition_time:.3f}s")

    prompt = f"""
You are a highly capable robot motion planner and VLA model for a bimanual OpenArm v2.0 robot.
I am providing a video of a human dancing. The video has skeleton overlay lines to make body postures clear.

NOTE: I have slowed down the uploaded video by exactly 2x (double the frames, half the speed) to help you analyze the postures and transitions with twice the detail.
You should generate keyframe joint angles to mimic this dance, but they must be played back at the ORIGINAL 1x speed. 
The transition time between your keyframes when played at 1x speed is {computed_transition_time:.3f} seconds (meaning {num_key_frames} keyframes will cover the original {video_duration:.3f}-second dance).

CRITICAL DIRECTIVES FOR ASYMMETRIC AND DIVERSE MOTION:
1. THE HUMAN'S LEFT AND RIGHT ARMS MOVE ASYNCHRONOUSLY AND INDEPENDENTLY! Do not force the left and right arms of the robot to move symmetrically, mirrored, or perform similar movements at the same time.
2. If the human's left arm is waving high while the right arm is bent near the chest, the robot's joint trajectories must reflect this exact asymmetry! Inspect the behavior of the left arm and right arm separately in the video.
3. The skeleton overlay lines use distinct colors for the left and right sides of the body. Use these visual indicators to track the independent trajectories of both arms.
4. Translate these asymmetric human arm gestures into corresponding OpenArm joints. Maintain smooth transitions, but ensure both arms move independently as shown in the video.

Core Directives for Natural and Fluid Motion:
1. Do NOT try to mathematically mirror or project joint coordinates exactly. Human body lengths and joint structures differ from the robot. Direct projection often looks robotic, awkward, or hits mechanical limits.
2. Coordinate the joints! For example, when raising an arm, both the shoulder pitch (joint 0/9) and the shoulder roll (joint 1/10) should move in harmony with the elbow pitch (joint 3/12) to form a natural, rounded human-like arm shape.
3. Ensure smooth, continuous transitions from keyframe to keyframe. Avoid sudden jumps or jerky movements.

Here are the robot joint specs (in radians):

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
10. openarm_right_joint2 (shoulder roll): [-0.17 to 3.31] (POSITIVE rolls arm inward across the chest, 0.0 is neutral/outward)
11. openarm_right_joint3 (shoulder yaw / upper arm roll): [-1.57 to 1.57]
12. openarm_right_joint4 (elbow pitch): [0.0 to 2.44] (POSITIVE bends elbow forward/up)
13. openarm_right_joint5 (forearm roll): [-1.57 to 1.57]
14. openarm_right_joint6 (wrist pitch/yaw - waving): [-0.78 to 0.78]
15. openarm_right_joint7 (wrist roll): [-1.57 to 1.57]
16. openarm_right_finger_joint1: [0.0 to 0.05] (gripper)
17. openarm_right_finger_joint2: [-0.05 to 0.0] (gripper)

Please generate exactly {num_key_frames} keyframes representing the full dance sequence from the beginning to the end of the video.
The transition time between keyframes is set to {computed_transition_time:.3f} seconds to match the speed of the video.

You MUST output your response in this exact JSON format (and no other text):
{{
  "dance_name": "mimic_skeleton_dance_vla",
  "loop": true,
  "transition_time": {computed_transition_time:.3f},
  "keyframes": [
    [q0, q1, ..., q17],
    ...
  ],
  "reasoning": "First, analyze the independent, asymmetric movements of the human's left arm versus right arm step-by-step through the video (e.g. frame ranges where one is high/moving while the other is low/stationary). Then, explain how you mapped this asymmetry to the robot's left and right joints."
}}
"""

    print(f"Querying {model_name}...")
    try:
        response = client.models.generate_content(
            model=model_name,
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
        
        # Ensure correct transition time
        dance_data["transition_time"] = computed_transition_time
        
        print("\nSuccessfully retargeted joint angles from video via Gemini!")
        print(f"Reasoning:\n{dance_data.get('reasoning')}")
        
        traj_path = "/home/shw/pinocchio/output/gemini_retargeted_trajectory.json"
        with open(traj_path, "w") as f:
            json.dump(dance_data, f, indent=2)
        print(f"Trajectory saved to: {traj_path}")
        
    except Exception as e:
        print(f"Error querying Gemini: {e}")
        sys.exit(1)
    finally:
        # Clean up uploaded file from Gemini storage
        try:
            print("Cleaning up uploaded video file from Gemini API storage...")
            client.files.delete(name=uploaded_file.name)
        except Exception as e:
            print(f"Failed to delete uploaded file: {e}")

    # 3. Play in PyBullet Simulation
    print("\nLaunching PyBullet simulator to play the Gemini retargeted trajectory...")
    physicsClient = p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")
    
    # Load Robot
    model = pin.buildModelFromUrdf(urdf_path)
    robot_id = p.loadURDF(urdf_path, basePosition=[0, 0, 0], useFixedBase=True)
    
    # Map Joint Indices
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

    keyframes = dance_data["keyframes"]
    loop = dance_data.get("loop", True)
    transition_time = dance_data.get("transition_time", 0.6)
    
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

            p.stepSimulation()
            time.sleep(dt)

    except KeyboardInterrupt:
        pass
    finally:
        p.disconnect()

if __name__ == "__main__":
    main()
