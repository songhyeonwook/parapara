#!/usr/bin/env python3
"""
GVHMR output -> skeleton coordinate CSV adapter.
=================================================
Converts GVHMR's hmr4d_results.pt (SMPL-X params) into the coordinate log
format used by this repo's retargeting pipeline, so GVHMR can replace
MediaPipe with zero downstream changes.

Coordinate convention: we export the *in-camera* SMPL-X joints as-is
(CV camera frame: x right, y down, z away from camera). MediaPipe's z
uses the SAME sign convention (smaller z = closer to camera), verified
empirically: flipping z here inverts the robot's front/back. Metric units.

Run inside the `gvhmr` conda env, from the GVHMR repo root:
    python /home/shw/pinocchio/dance/gvhmr_to_coords.py \
        --results outputs/demo/parapara3/hmr4d_results.pt \
        --video /home/shw/pinocchio/video/parapara3.webm \
        --output /home/shw/pinocchio/video/parapara3_gvhmr_coordinates.txt
"""
import argparse

import cv2
import torch

# SMPL-X joint indices (standard ordering)
BODY = {
    "LEFT_SHOULDER": 16, "RIGHT_SHOULDER": 17,
    "LEFT_ELBOW": 18, "RIGHT_ELBOW": 19,
    "LEFT_WRIST": 20, "RIGHT_WRIST": 21,
}
HANDS = {
    "LEFT_HAND_WRIST": 20, "RIGHT_HAND_WRIST": 21,
    "LEFT_HAND_INDEX_MCP": 25, "RIGHT_HAND_INDEX_MCP": 40,
    "LEFT_HAND_MIDDLE_MCP": 28, "RIGHT_HAND_MIDDLE_MCP": 43,
    "LEFT_HAND_PINKY_MCP": 31, "RIGHT_HAND_PINKY_MCP": 46,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    W = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    H = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()

    pred = torch.load(args.results, map_location="cuda", weights_only=False)
    from hmr4d.utils.smplx_utils import make_smplx
    smplx = make_smplx("supermotion").cuda()
    params = {k: v.cuda() for k, v in pred["smpl_params_incam"].items()}
    with torch.no_grad():
        out = smplx(**params)
    joints = out.joints.cpu().numpy()          # (F, J, 3), camera frame
    K = pred["K_fullimg"][0].cpu().numpy()     # intrinsics for 2D projection
    n_frames = joints.shape[0]
    print(f"frames: {n_frames}, joints: {joints.shape[1]}, fps: {fps:.2f}")

    with open(args.output, "w") as f:
        f.write(f"# FPS: {fps:.2f}\n")
        f.write("Frame,Joint,X_2D,Y_2D,Z_2D,Visibility,X_World,Y_World,Z_World\n")
        for i in range(n_frames):
            for name, j in list(BODY.items()) + list(HANDS.items()):
                X, Y, Z = joints[i, j]
                if Z > 1e-6:
                    u = (K[0, 0] * X / Z + K[0, 2]) / W
                    v = (K[1, 1] * Y / Z + K[1, 2]) / H
                else:
                    u = v = 0.0
                f.write(f"{i},{name},{u:.4f},{v:.4f},0.0000,1.0000,"
                        f"{X:.4f},{Y:.4f},{Z:.4f}\n")
    print(f"saved -> {args.output}")


if __name__ == "__main__":
    main()
