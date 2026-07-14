import cv2
import mediapipe as mp
import numpy as np
import os

def main():
    import sys
    # Default: newest dance video in the video/ folder
    input_path = "/home/shw/pinocchio/video/Screencast from 07-02-2026 05:58:19 PM.webm"
    if len(sys.argv) > 1:
        input_path = sys.argv[1]

    output_path = "/home/shw/pinocchio/video/Screencast_skeleton_output.mp4"
    coords_path = "/home/shw/pinocchio/video/Screencast_skeleton_coordinates.txt"
    if len(sys.argv) > 2:
        output_path = sys.argv[2]
    if len(sys.argv) > 3:
        coords_path = sys.argv[3]

    if not os.path.exists(input_path):
        print(f"Error: Input video not found at {input_path}")
        return

    # Initialize MediaPipe Pose
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    mp_drawing = mp.solutions.drawing_utils

    # MediaPipe Hands: dedicated 21-point hand model, far more stable than
    # the Pose model's 3 coarse hand landmarks. Used for wrist retargeting.
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.4,
        min_tracking_confidence=0.4
    )
    # Hand-model landmark ids to log (enough to build a palm frame)
    hand_points = {0: "HAND_WRIST", 5: "HAND_INDEX_MCP",
                   9: "HAND_MIDDLE_MCP", 17: "HAND_PINKY_MCP"}
    # Last known world landmarks per side, re-written when detection drops
    # (visibility column carries 0.0 then, so downstream can tell).
    last_hand = {"LEFT": None, "RIGHT": None}

    # Open video
    cap = cv2.VideoCapture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps == 0 or np.isnan(fps):
        fps = 30.0

    print(f"Processing video: {input_path}")
    print(f"Resolution: {width}x{height}, FPS: {fps:.2f}, Total Frames: {total_frames}")

    # Video Writer
    # Use mp4v for the intermediate file because opencv-python often lacks h264 encoder
    temp_output_path = output_path.replace(".mp4", "_raw.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(temp_output_path, fourcc, fps, (width, height))

    # Output Coordinate Log
    coords_file = open(coords_path, "w")
    coords_file.write(f"# FPS: {fps:.2f}\n")
    coords_file.write("Frame,Joint,X_2D,Y_2D,Z_2D,Visibility,X_World,Y_World,Z_World\n")

    frame_count = 0
    
    # Define joints of interest (hand landmarks enable wrist retargeting)
    target_joints = {
        11: "LEFT_SHOULDER",
        12: "RIGHT_SHOULDER",
        13: "LEFT_ELBOW",
        14: "RIGHT_ELBOW",
        15: "LEFT_WRIST",
        16: "RIGHT_WRIST",
        17: "LEFT_PINKY",
        18: "RIGHT_PINKY",
        19: "LEFT_INDEX",
        20: "RIGHT_INDEX",
        21: "LEFT_THUMB",
        22: "RIGHT_THUMB"
    }

    # Connection lines for upper limbs
    connections = [
        (11, 12),  # shoulder to shoulder
        (11, 13),  # left shoulder to left elbow
        (13, 15),  # left elbow to left wrist
        (12, 14),  # right shoulder to right elbow
        (14, 16)   # right elbow to right wrist
    ]

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Process with MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb_frame)
        hand_results = hands.process(rgb_frame)

        # Draw skeleton
        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            world_landmarks = results.pose_world_landmarks.landmark if results.pose_world_landmarks else None

            # Log coordinates
            for idx, name in target_joints.items():
                lm = landmarks[idx]
                w_lm = world_landmarks[idx] if world_landmarks else None
                w_x = w_lm.x if w_lm else 0.0
                w_y = w_lm.y if w_lm else 0.0
                w_z = w_lm.z if w_lm else 0.0
                coords_file.write(f"{frame_count},{name},{lm.x:.4f},{lm.y:.4f},{lm.z:.4f},{lm.visibility:.4f},{w_x:.4f},{w_y:.4f},{w_z:.4f}\n")

            # Match detected hands to body sides by image-space distance to
            # the Pose wrists (Hands' handedness label assumes a mirrored
            # selfie image, so it is unreliable for normal video).
            detected = {}
            if hand_results.multi_hand_landmarks and hand_results.multi_hand_world_landmarks:
                pose_wrists = {"LEFT": landmarks[15], "RIGHT": landmarks[16]}
                for hl, hwl in zip(hand_results.multi_hand_landmarks,
                                   hand_results.multi_hand_world_landmarks):
                    hw = hl.landmark[0]  # hand wrist, image coords
                    side = min(pose_wrists, key=lambda s: (pose_wrists[s].x - hw.x) ** 2
                               + (pose_wrists[s].y - hw.y) ** 2)
                    d2 = (pose_wrists[side].x - hw.x) ** 2 + (pose_wrists[side].y - hw.y) ** 2
                    if d2 < 0.01 and (side not in detected or d2 < detected[side][2]):
                        detected[side] = (hl, hwl, d2)

            for side in ("LEFT", "RIGHT"):
                if side in detected:
                    hl, hwl, _ = detected[side]
                    last_hand[side] = (hl, hwl)
                    vis = 1.0
                elif last_hand[side] is not None:
                    hl, hwl = last_hand[side]
                    vis = 0.0    # stale copy: flag as not visible
                else:
                    continue
                for pid, pname in hand_points.items():
                    lm = hl.landmark[pid]
                    w = hwl.landmark[pid]
                    coords_file.write(f"{frame_count},{side}_{pname},{lm.x:.4f},{lm.y:.4f},{lm.z:.4f},{vis:.4f},{w.x:.4f},{w.y:.4f},{w.z:.4f}\n")
                if vis > 0.5:
                    for pid in hand_points:
                        pt = (int(hl.landmark[pid].x * width), int(hl.landmark[pid].y * height))
                        cv2.circle(frame, pt, 4, (255, 200, 0), -1)

            # Draw lines
            for conn in connections:
                start_idx, end_idx = conn
                lm_start = landmarks[start_idx]
                lm_end = landmarks[end_idx]
                
                # Check visibility
                if lm_start.visibility > 0.5 and lm_end.visibility > 0.5:
                    pt_start = (int(lm_start.x * width), int(lm_start.y * height))
                    pt_end = (int(lm_end.x * width), int(lm_end.y * height))
                    cv2.line(frame, pt_start, pt_end, (0, 255, 0), 3)

            # Draw joint dots
            for idx, name in target_joints.items():
                lm = landmarks[idx]
                if lm.visibility > 0.5:
                    pt = (int(lm.x * width), int(lm.y * height))
                    cv2.circle(frame, pt, 6, (0, 0, 255), -1)
                    cv2.putText(frame, name.split('_')[1][:2], (pt[0] + 10, pt[1] - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        out.write(frame)
        frame_count += 1

        if frame_count % 30 == 0:
            print(f"Processed {frame_count}/{total_frames} frames...")

    cap.release()
    out.release()
    coords_file.close()

    # Post-process/transcode to H.264 for compatibility if ffmpeg is available
    transcoded = False
    try:
        import subprocess
        # Check imageio_ffmpeg first, then fallback to system ffmpeg
        ffmpeg_exe = None
        try:
            import imageio_ffmpeg
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            # Try system ffmpeg
            import shutil
            ffmpeg_exe = shutil.which("ffmpeg")

        if ffmpeg_exe:
            print("Transcoding video to H.264 (avc1) for compatibility...")
            cmd = [
                ffmpeg_exe, "-y",
                "-i", temp_output_path,
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                output_path
            ]
            # Run silently
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            if os.path.exists(temp_output_path):
                os.remove(temp_output_path)
            transcoded = True
    except Exception as e:
        print(f"Warning: Failed to transcode video to H.264: {e}")

    if not transcoded:
        # If transcoding failed or wasn't available, rename temp to final output
        if os.path.exists(temp_output_path):
            if os.path.exists(output_path):
                os.remove(output_path)
            os.rename(temp_output_path, output_path)

    print(f"Skeleton visualization video saved to: {output_path}")
    print(f"Landmark coordinates logged to: {coords_path}")

if __name__ == "__main__":
    main()
