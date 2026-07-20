#!/bin/bash
# Speak a command -> the OpenArm interprets it (Gemini) and does it in RViz.
#
#   ./say.sh "wave hello with your right hand"
#   ./say.sh "왼손으로 앞에 있는 물건을 집어"
#
# One command: text -> action -> comfort-IK trajectory -> RViz playback.
set -e
cd "$(dirname "$0")"
source /home/shw/miniconda3/etc/profile.d/conda.sh
conda run --no-capture-output -n wbc python run_command.py "$@" --play
