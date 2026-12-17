#!/bin/bash
# Evaluate a released world model:  ENV_NAME=robot_arm METHOD=cat bash scripts/eval_released.sh
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"; : "${ENV_NAME:?}" "${METHOD:?}"
CK=$(realpath -m "${CKPT_DIR:-$REPO/checkpoints}/${METHOD}_${ENV_NAME}")
[ -f "$CK/wm.pt" ] || python "$REPO/scripts/download_ckpts.py" --method "$METHOD" --env "$ENV_NAME" --out "$(dirname "$CK")"
OUT=$(realpath -m "${OUT:-runs/released_${METHOD}_${ENV_NAME}}"); mkdir -p "$OUT/cfgs"
python - "$CK" "$OUT/cfgs/wm.yaml" <<'PY'
import sys, os, yaml
ck, out = sys.argv[1:]; c = yaml.safe_load(open(os.path.join(ck, "wm.yaml")))
v = c["model_config"].get("vae_config") or []
c["model_config"]["vae_config"] = [os.path.join(ck, x) if isinstance(x, str) and not os.path.isabs(x) else x for x in v]
yaml.safe_dump(c, open(out, "w"), sort_keys=False)
PY
export WMVAE_PROJ="$OUT" ACWM_DATA_ROOT=$(realpath -m "${ACWM_DATA_ROOT:-$REPO/data}") CUDA_VISIBLE_DEVICES=${GPU:-0} NO_TRACKS=${NO_TRACKS:-1}
TAG="released_${METHOD}_${ENV_NAME}"
python "$REPO/eval/eval_wm_tracks.py" --cfg "$OUT/cfgs/wm.yaml" --ckpt "$CK/wm.pt" --env "$ENV_NAME" --n "${EVAL_N:-50}" \
  --tag "$TAG" --save_vids "$OUT/vids"
python "$REPO/eval/phys_metrics.py" --env "$ENV_NAME" --vids "$OUT/vids" --tag "$TAG" || true
[ "$ENV_NAME" = robot_arm ] && python "$REPO/eval/arm_pose.py" --vids "$OUT/vids" --out "$OUT/optical_flow/results_armpose_$TAG.json"
echo "results: $OUT/optical_flow/results_${TAG}.json"
