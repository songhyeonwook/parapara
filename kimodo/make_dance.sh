#!/bin/bash
# One command: TEXT PROMPT -> Kimodo motion -> OpenArm v1 dance in RViz.
#
#   ./make_dance.sh "text describing the dance" NAME [DURATION_SEC]
#
# example:
#   ./make_dance.sh "wave both arms overhead like a cheering crowd" cheer 12
#
# Generates the motion, retargets it, and opens RViz playing the result.
# Pass --no-play as the last arg to stop after building the trajectory.
set -e
cd "$(dirname "$0")"

PROMPT="${1:?usage: ./make_dance.sh \"prompt\" NAME [DURATION]}"
NAME="${2:?usage: ./make_dance.sh \"prompt\" NAME [DURATION]}"
DUR="${3:-12}"
COORDS="../video/kimodo_${NAME}_gvhmr_coordinates.txt"

echo "==> [1/3] generating motion from text (Kimodo, GPU)"
source venv/bin/activate
export CHECKPOINT_DIR="$PWD/checkpoints" TEXT_ENCODERS_DIR="$PWD/text_encoders"
export TEXT_ENCODER_MODE=local LOCAL_CACHE=true TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
kimodo_gen "$PROMPT" --model Kimodo-SOMA-RP-v1.1 --duration "$DUR" \
    --num_samples 1 --diffusion_steps 100 --output "out/${NAME}/${NAME}"

echo "==> [2/3] converting to OpenArm coordinates"
NPZ="out/${NAME}/${NAME}.npz"
[ -f "$NPZ" ] || NPZ="out/${NAME}/${NAME}_00.npz"
python kimodo_to_coords.py --npz "$NPZ" --output "$COORDS"
deactivate

echo "==> [3/3] retargeting to robot trajectory (dense)"
source /home/shw/miniconda3/etc/profile.d/conda.sh
conda run --no-capture-output -n wbc python run_kimodo_dance.py \
    --coords "$COORDS" --name "kimodo_${NAME}" --vel-scale 1.0 --stride 2

TRAJ="/home/shw/pinocchio/output/kimodo_${NAME}_trajectory.json"

if [ "$3" = "--no-play" ] || [ "$4" = "--no-play" ]; then
    echo ""
    echo "built: $TRAJ  (--no-play, skipping RViz)"
    exit 0
fi

echo "==> [4/4] launching RViz (close the window to finish)"
# ROS needs a PATH without miniconda, or rclpy breaks; run it in a clean env.
pkill -9 -f play_trajectory_node 2>/dev/null || true
pkill -9 -f "rviz2 --display" 2>/dev/null || true
sleep 1
CLEAN_PATH=$(printf '%s' "$PATH" | tr ':' '\n' | grep -v miniconda | paste -sd:)
env -u PYTHONPATH -u CONDA_PREFIX PATH="$CLEAN_PATH" TRAJ="$TRAJ" bash -c '
  source /opt/ros/humble/setup.bash
  source /home/shw/pinocchio/ros2_ws/install/setup.bash
  ros2 launch openarm_description play_dance.launch.py \
    arm_type:=v10 trajectory_path:="$TRAJ"
'
