#!/bin/bash
# One tokenizer x environment, end to end:
#   frame cache -> tokenizer adaptation (+ decoder refinement) -> latent normalization -> offline latents ->
#   world model (ACWM-DiT-S) -> evaluation.
#
#   ENV_NAME=clothmove METHOD=cat bash scripts/run.sh
#
# ENV_NAME : robot_arm | clothmove | pour_water | push_rope | push_sand
# METHOD   : sdvae      original SD-VAE, as released
#            recon      recon + dec. ref.  (reconstruction fine-tune + decoder refinement, budget-matched control)
#            dino       recon + DINOv2 latent alignment (VA-VAE-style) + decoder refinement
#            cat        CAT: action-conditioned latent prediction + SIGReg, then decoder refinement   (ours)
# Optional : SEED=0 OUT=runs/<method>_<env>_s<seed> GPU=0 FT_STEPS=15000 DEC_STEPS=12000 WM_STEPS=60000 WM_BS=48 EVAL_N=50
#            ACWM_DATA_ROOT=data  SDVAE_PATH=stabilityai/sd-vae-ft-mse  DINO_PATH=<dinov2_vitb14 safetensors, dino only>
#            STAGE=all|tokenizer|wm|eval  (skip stages whose outputs already exist with STAGE=wm / eval)
#            VAE_CKPT=<released tokenizer .pt>  WHITEN=<released whiten .json>   (use released tokenizers, skip stage 1)
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
: "${ENV_NAME:?set ENV_NAME}" "${METHOD:?set METHOD}"
SEED=${SEED:-0}; FT_STEPS=${FT_STEPS:-15000}; WM_STEPS=${WM_STEPS:-60000}; WM_BS=${WM_BS:-48}
EVAL_N=${EVAL_N:-50}; GPU=${GPU:-0}; PY=${PY:-python}; STAGE=${STAGE:-all}
TAG="${METHOD}_${ENV_NAME}_s${SEED}"; OUT=$(realpath -m "${OUT:-runs/$TAG}")
export WMVAE_PROJ="$OUT" WMVAE_CKPT_ROOT="$OUT/checkpoints" WMVAE_EVAL_ROOT="$OUT/eval_videos"
export ACWM_DATA_ROOT=$(realpath -m "${ACWM_DATA_ROOT:-$REPO/data}")
export ACWM_FRAME_CACHE="${ACWM_FRAME_CACHE:-$OUT/frame_cache}" WANDB_MODE=${WANDB_MODE:-offline}
export CUDA_VISIBLE_DEVICES=$GPU NO_TRACKS=${NO_TRACKS:-1}   # NO_TRACKS=0: also CoTracker track error
mkdir -p "$OUT"/{tokenizer,latents,cfgs,logs,results}
log(){ echo "[$(date +%H:%M:%S)] [$TAG] $*"; }

case "$ENV_NAME" in                                   # world-model base config per environment
  clothmove)  BASE=clothmove_sdvae_anorm.yaml ;;
  pour_water) BASE=pour_water_sdvae_anorm.yaml ;;
  robot_arm)  BASE=robot_arm_sdvae_ronly.yaml ;;
  push_rope)  BASE=push_rope_sdvae.yaml ;;
  push_sand)  BASE=push_sand_sdvae.yaml ;;
  *) echo "unknown ENV_NAME $ENV_NAME" >&2; exit 2 ;;
esac
case "$METHOD" in                                     # stage-1 flags (Supp. Table S1)
  sdvae) FT_ARGS="" ;;
  recon) FT_ARGS="--w_pred 0 --dec_steps ${DEC_STEPS:-12000}" ;;
  dino)  FT_ARGS="--w_pred 0 --w_dino 0.1 --dec_steps ${DEC_STEPS:-12000}" ;;
  cat)   FT_ARGS="--sigreg 0.1 --dec_steps ${DEC_STEPS:-12000}" ;;
  *) echo "unknown METHOD $METHOD" >&2; exit 2 ;;
esac
case "$ENV_NAME" in reacher|push_rope|push_sand)      # absolute-position actions: o_t -> o_{t+1} is set by a_{t+1}
  FT_ARGS="$FT_ARGS --action_shift 1" ;; esac
LAT="$OUT/latents"; CFG="$OUT/cfgs/wm.yaml"

if [ "$STAGE" = all ] || [ "$STAGE" = tokenizer ]; then
  # ---- 0. pre-decoded frames (bit-identical to decoding the mp4s; only a speed-up)
  for s in ind_train ind_test ood_test; do
    $PY "$REPO/cat/cache_frames.py" --env "$ENV_NAME" --split $s --out "$ACWM_FRAME_CACHE" --procs "${PROCS:-16}"
  done
  # ---- 1. tokenizer adaptation + decoder refinement
  if [ "$METHOD" = sdvae ]; then CKPT=""
  elif [ -n "${VAE_CKPT:-}" ]; then CKPT=$(realpath "$VAE_CKPT")
  else
    CKPT="$OUT/tokenizer/best.pt"
    [ -f "$CKPT" ] || $PY "$REPO/cat/finetune_sdvae_lewm.py" --env "$ENV_NAME" $FT_ARGS --steps "$FT_STEPS" --seed "$SEED" \
      --workers "${WORKERS:-16}" --out "$OUT/tokenizer" 2>&1 | tee "$OUT/logs/tokenizer.log"
  fi
  # ---- 2. latent normalization: scalar rescale for the original SD-VAE, channel ZCA map for adapted tokenizers
  if [ "$METHOD" = sdvae ]; then R=1.0
  elif [ -n "${WHITEN:-}" ]; then R=$(realpath "$WHITEN")
  else
    R="$OUT/cfgs/whiten.json"
    $PY "$REPO/cat/measure_whiten.py" "$ENV_NAME" "$CKPT" "$R" > "$OUT/logs/whiten.log" 2>&1 || { tail -5 "$OUT/logs/whiten.log"; exit 1; }
  fi
  # ---- 3. offline latents of the training split
  $PY "$REPO/cat/extract_sdvae.py" --env "$ENV_NAME" --split ind_train ${CKPT:+--vae_ckpt "$CKPT"} --rescale "$R" --out "$LAT" \
    > "$OUT/logs/extract.log" 2>&1 || { tail -5 "$OUT/logs/extract.log"; exit 1; }
  $PY "$REPO/scripts/make_cfg.py" --base "$REPO/world_model/configs/envs/$BASE" --out "$CFG" --run_name "$TAG" \
    ${CKPT:+--vae_ckpt "$CKPT"} --rescale "$R" --latent_root "$LAT" --steps "$WM_STEPS" --seed "$SEED" \
    --batch_size "$WM_BS" --val_freq 1000000000 --ckpt_freq "$WM_STEPS"
  log "tokenizer done -> $CFG"
fi

if [ "$STAGE" = all ] || [ "$STAGE" = wm ]; then
  # ---- 4. world model (one GPU, global batch 48, fp32 with TF32)
  ( cd "$OUT" && $PY -m torch.distributed.run --nnodes 1 --nproc_per_node 1 --master_port $((29500 + RANDOM % 1000)) \
      "$REPO/world_model/train.py" --config "$CFG" 2>&1 | tee "$OUT/logs/wm.log" )
  log "world model done"
fi

if [ "$STAGE" = all ] || [ "$STAGE" = eval ]; then
  # ---- 5. evaluation (50 IND test trajectories, one middle-half window each, 50 denoising steps, GT actions)
  WMCK=${WM_CKPT:-$(ls "$OUT"/checkpoints/${TAG}_*/checkpoint_${WM_STEPS}.pt | head -1)}
  $PY "$REPO/eval/eval_wm_tracks.py" --cfg "$CFG" --ckpt "$WMCK" --env "$ENV_NAME" --n "$EVAL_N" --tag "$TAG" \
    --save_vids "$OUT/vids" 2>&1 | tee "$OUT/logs/eval.log"
  $PY "$REPO/eval/eval_wm_tracks.py" --cfg "$CFG" --ckpt "$WMCK" --env "$ENV_NAME" --n "$EVAL_N" --tag "${TAG}_zeroact" \
    --zero_actions > "$OUT/logs/eval_zeroact.log" 2>&1           # zero-action gap
  $PY "$REPO/eval/phys_metrics.py" --env "$ENV_NAME" --vids "$OUT/vids" --tag "$TAG" > "$OUT/logs/phys.log" 2>&1 \
    || tail -5 "$OUT/logs/phys.log"
  [ "$ENV_NAME" = robot_arm ] && $PY "$REPO/eval/arm_pose.py" --vids "$OUT/vids" --out "$OUT/optical_flow/results_armpose_$TAG.json"
  log "eval done: $(ls "$OUT"/optical_flow/results_*"$TAG"*.json 2>/dev/null | tr '\n' ' ')"
fi
