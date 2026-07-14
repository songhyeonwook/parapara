#!/usr/bin/env python3
"""Batch-extract GVHMR coordinates (pipeline2 stages A-C) for the AIST++
upright-genre cross-view study. Run in the `wbc` env; GVHMR itself is
subprocessed into the `gvhmr` env by pipeline2 helpers."""
import glob
import os
import sys

sys.path.insert(0, "/home/shw/pinocchio/dance")
from pipeline2 import VIDEO_DIR, normalize_video, run_gvhmr  # noqa: E402

SRC = sorted(glob.glob("/home/shw/pinocchio/third_party/aistpp/g[PLWH]O*_ch01.mp4")
             + glob.glob("/home/shw/pinocchio/third_party/aistpp/gWA*_ch01.mp4")
             + glob.glob("/home/shw/pinocchio/third_party/aistpp/gHO*_ch01.mp4"))
SRC = sorted(set(SRC))

for i, src in enumerate(SRC):
    stem = os.path.splitext(os.path.basename(src))[0] + "_norm"
    coords = f"{VIDEO_DIR}/{stem}_gvhmr_coordinates.txt"
    print(f"\n===== [{i + 1}/{len(SRC)}] {stem} =====", flush=True)
    if os.path.exists(coords):
        print("cached:", coords)
        continue
    normalize_video(src, f"{VIDEO_DIR}/{stem}.mp4")
    run_gvhmr(f"{VIDEO_DIR}/{stem}.mp4", stem, coords)
print("\nALL DONE")
