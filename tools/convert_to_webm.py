#!/usr/bin/env python3
import os
import cv2

def main():
    input_path = "/home/shw/pinocchio/video/Screencast_skeleton_output_slowed_2x.mp4"
    output_path = "/home/shw/pinocchio/video/Screencast_skeleton_output_slowed_2x.webm"
    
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
    
    print(f"Reading video: {width}x{height} at {fps} FPS")
    
    # Try VP8 codec first
    fourcc = cv2.VideoWriter_fourcc(*'VP80')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    if not out.isOpened():
        print("VP80 codec initialization failed. Trying VP90...")
        fourcc = cv2.VideoWriter_fourcc(*'VP90')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
    if not out.isOpened():
        print("VP90 failed as well. Trying standard XVID (.avi) or H264 (.mp4). WebM might not be supported directly by your OpenCV build.")
        # Try a different fallback just in case
        return
        
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        out.write(frame)
        frame_count += 1
        
    cap.release()
    out.release()
    print(f"Successfully converted video. Processed {frame_count} frames.")
    print(f"Saved WebM file to: {output_path}")

if __name__ == "__main__":
    main()
