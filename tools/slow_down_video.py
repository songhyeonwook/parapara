#!/usr/bin/env python3
import os
import cv2

def main():
    input_path = "/home/shw/pinocchio/video/Screencast_skeleton_output.mp4"
    output_path = "/home/shw/pinocchio/video/Screencast_skeleton_output_slowed_2x.mp4"
    
    if not os.path.exists(input_path):
        print(f"Error: Input video not found at {input_path}")
        return
        
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video {input_path}")
        return
        
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Duplicate each frame twice to slow down the motion 2x
        out.write(frame)
        out.write(frame)
        frame_count += 1
        
    cap.release()
    out.release()
    print(f"Successfully slowed down video. Processed {frame_count} frames into {frame_count * 2} frames.")
    print(f"Saved to: {output_path}")

if __name__ == "__main__":
    main()
