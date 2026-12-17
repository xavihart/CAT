#!/bin/bash
# The five ACWM-Phys environments used in the paper (~30 GB) -> data/ (or $ACWM_DATA_ROOT)
set -e
OUT=${ACWM_DATA_ROOT:-$(cd "$(dirname "$0")/.." && pwd)/data}
export HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1}
huggingface-cli download t1an/ACWM-Phys --repo-type dataset --local-dir "$OUT" \
  --include "deformable/clothmove/*" "deformable/push_rope/*" "particle/pour_water/*" "particle/push_sand/*" "kinematics/robot_arm_64/*"
echo "data -> $OUT"
