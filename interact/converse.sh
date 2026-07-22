#!/bin/bash
# Converse with the OpenArm v1: a persistent RViz opens and you chat in the
# terminal -- the standing robot replies and performs what you ask, then
# settles back to rest and waits for the next thing you say.
#
#   ./converse.sh              # opens RViz + chat prompt
#   ./converse.sh --no-rviz    # chat only (RViz already running)
#
# text -> Gemini (with dialogue memory) -> v1 comfort-IK trajectory
#      -> hot-swapped into the running player.
set -e
cd "$(dirname "$0")"
source /home/shw/miniconda3/etc/profile.d/conda.sh
conda run --no-capture-output -n wbc python converse.py "$@"
