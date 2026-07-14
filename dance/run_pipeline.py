#!/usr/bin/env python3
"""
One-shot dance mimicry pipeline: dance video -> OpenArm bimanual dance.

Stages:
  1. extract_skeleton.py       MediaPipe pose -> skeleton coordinate log (+ overlay video)
  2. slow_down_coordinates.py  duplicate frames to slow the motion (default 2x)
  3. retarget_dance.py         despike/filter -> Cartesian targets -> WBC IK -> smooth joint trajectory
  4. play_dance.py             play the trajectory on OpenArm in PyBullet

Usage:
    python3 run_pipeline.py --video /path/to/dance.webm
    python3 run_pipeline.py --video dance.mp4 --slow 2 --no-play
    python3 run_pipeline.py --skip-extract          # reuse existing coordinate log
"""
import argparse
import os
import subprocess
import sys

ROOT = "/home/shw/pinocchio"
DANCE = os.path.join(ROOT, "dance")
TOOLS = os.path.join(ROOT, "tools")
VIDEO_DIR = os.path.join(ROOT, "video")
OUTPUT_DIR = os.path.join(ROOT, "output")



def run_stage(title, cmd):
    print("\n" + "=" * 60)
    print(f"PIPELINE: {title}")
    print("=" * 60)
    print("  $", " ".join(cmd))
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"Stage '{title}' failed (exit {result.returncode}). Aborting.")
        sys.exit(result.returncode)


def main():
    parser = argparse.ArgumentParser(description="Video -> OpenArm dance pipeline")
    parser.add_argument("--video", default=os.path.join(VIDEO_DIR, "Screencast from 07-02-2026 05:58:19 PM.webm"),
                        help="Input dance video")
    parser.add_argument("--slow", type=int, default=2,
                        help="Slow-down factor for the motion (1 = original speed)")
    parser.add_argument("--skip-extract", action="store_true",
                        help="Reuse the existing skeleton coordinate log")
    parser.add_argument("--no-play", action="store_true",
                        help="Generate the trajectory but skip PyBullet playback")
    parser.add_argument("--headless", action="store_true",
                        help="Play back without GUI (verification mode)")
    args = parser.parse_args()

    py = sys.executable

    # All intermediate/output files are named after the video
    stem = os.path.splitext(os.path.basename(args.video))[0].replace(" ", "_")
    skeleton_video = os.path.join(VIDEO_DIR, f"{stem}_skeleton.mp4")
    coords_raw = os.path.join(VIDEO_DIR, f"{stem}_coordinates.txt")
    traj_out = os.path.join(OUTPUT_DIR, f"{stem}_trajectory.json")

    # Stage 1: video -> skeleton coordinates
    if args.skip_extract:
        print("Skipping skeleton extraction (reusing existing coordinate log).")
    else:
        if not os.path.exists(args.video):
            print(f"Error: video not found at {args.video}")
            sys.exit(1)
        run_stage("Extract skeleton (MediaPipe Pose + Hands)",
                  [py, os.path.join(DANCE, "extract_skeleton.py"),
                   args.video, skeleton_video, coords_raw])

    if not os.path.exists(coords_raw):
        print(f"Error: coordinate log not found at {coords_raw}")
        sys.exit(1)

    # Stage 2: optional slow-down
    coords = coords_raw
    if args.slow > 1:
        coords = os.path.join(VIDEO_DIR, f"{stem}_coordinates_slowed_{args.slow}x.txt")
        run_stage(f"Slow down coordinates {args.slow}x",
                  [py, os.path.join(TOOLS, "slow_down_coordinates.py"),
                   "--input", coords_raw, "--output", coords, "--factor", str(args.slow)])

    # Stage 3: retarget to joint trajectory (geometric v2: arm + wrist)
    run_stage("Retarget to OpenArm joint trajectory (geometric v2)",
              [py, os.path.join(DANCE, "retarget_dance_v2.py"),
               "--coords", coords, "--output", traj_out])

    # Stage 4: play in PyBullet
    if not args.no_play:
        play_cmd = [py, os.path.join(DANCE, "play_dance.py"), "--traj", traj_out]
        if args.headless:
            play_cmd += ["--headless", "--once"]
        run_stage("Play dance in PyBullet", play_cmd)

    print("\nPipeline finished. Trajectory:", traj_out)
    print("RViz playback:")
    print(f"  ros2 launch openarm_description play_dance.launch.py trajectory_path:={traj_out}")


if __name__ == "__main__":
    main()
