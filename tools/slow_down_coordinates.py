#!/usr/bin/env python3
"""Duplicate skeleton coordinate frames N times to slow the motion down N-fold."""
import argparse
import os


def slow_down(input_path, output_path, factor):
    with open(input_path, "r") as f:
        lines = f.readlines()

    header = lines[0]   # e.g. "# FPS: 60.00"
    columns = lines[1]  # "Frame,Joint,X_2D,..."

    # Group rows by their frame number
    frames_data = {}
    for line in lines[2:]:
        parts = line.strip().split(",")
        if len(parts) < 9:
            continue
        try:
            frame_idx = int(parts[0])
        except ValueError:
            continue
        frames_data.setdefault(frame_idx, []).append(line.strip())

    new_lines = [header, columns]
    new_frame_counter = 0
    for frame_idx in sorted(frames_data.keys()):
        rows = frames_data[frame_idx]
        for _ in range(factor):
            for row in rows:
                parts = row.split(",")
                parts[0] = str(new_frame_counter)
                new_lines.append(",".join(parts) + "\n")
            new_frame_counter += 1

    with open(output_path, "w") as f:
        f.writelines(new_lines)

    print(f"Slowed coordinates {factor}x: {len(frames_data)} frames -> {new_frame_counter} frames")
    print(f"Saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Slow down a skeleton coordinate log by duplicating frames")
    parser.add_argument("--input", default="/home/shw/pinocchio/video/Screencast_skeleton_coordinates.txt")
    parser.add_argument("--output", default="/home/shw/pinocchio/video/Screencast_skeleton_coordinates_slowed_2x.txt")
    parser.add_argument("--factor", type=int, default=2, help="Slow-down factor (frame duplication count)")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: Coordinates file not found at {args.input}")
        return

    slow_down(args.input, args.output, args.factor)


if __name__ == "__main__":
    main()
