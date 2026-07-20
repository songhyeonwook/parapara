#!/bin/bash
# Text -> Kimodo SOMA motion -> coords CSV -> OpenArm v1 trajectory
set -e
cd "$(dirname "$0")"
source venv/bin/activate

export CHECKPOINT_DIR="$PWD/checkpoints"
export TEXT_ENCODERS_DIR="$PWD/text_encoders"
export TEXT_ENCODER_MODE=local
export LOCAL_CACHE=true
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

PROMPT="${1:-a person performs an energetic para para dance: standing in place, \
both arms swing rhythmically up and overhead, opening wide and crossing, \
pointing diagonally up to the left and right on a fast techno beat, \
sharp precise arm choreography, legs stay mostly still}"
DUR="${2:-14}"

kimodo_gen "$PROMPT" --model Kimodo-SOMA-RP-v1.1 --duration "$DUR" \
    --num_samples 3 --diffusion_steps 100 --output out/parapara

deactivate
# adapter runs on gvhmr env numpy (venv also fine)
for i in 00 01 02; do
  [ -f "out/parapara/parapara_$i.npz" ] || continue
  venv/bin/python kimodo_to_coords.py --npz "out/parapara/parapara_$i.npz" \
      --output "../video/kimodo_parapara${i}_gvhmr_coordinates.txt"
done
echo "next: conda run -n wbc python run_kimodo_dance.py --coords ../video/kimodo_parapara00_gvhmr_coordinates.txt --name kimodo_parapara"
