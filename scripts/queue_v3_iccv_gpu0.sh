#!/usr/bin/env bash
# ==============================================================================
# V3 ICCV GPU 0 Autonomous Queue
#   Stage 1 (~40 min): V3 Moving-Focused OHEM + Robot-Proximity E1 (Frozen vs Last-Dec)
#   Stage 2 (~35 min): V3 CE-ASC Probabilistic Showdown (lambda_vs=5.0, un-damped g_eff)
#   Stage 3 (~45 min): Full 8-Task `behavior_dev8_wds` E0 + V3 E1 Showdown
# ==============================================================================
set -uo pipefail
source /root/siton-data-95873922dc054c44bdb7101cec2c70bb/3D/adif/code/ADiF/scripts/env_h200_paths.sh

PY="${ADIF_PERSIST_ROOT}/envs/pw_venv/bin/python"
PW_CKPT="${ADIF_PERSIST_ROOT}/checkpoints/PointWorld_models/large-droid+behavior/model-best.pt"
WDS_T0="${ADIF_WDS_ROOT}/behavior_t0_wds"
WDS_DEV8="${ADIF_WDS_ROOT}/behavior_dev8_wds"
LOG_V3="${ADIF_PERSIST_ROOT}/logs/gpu0_v3_iccv"
mkdir -p "${LOG_V3}"
DEV8_DONE_FLAG="${WDS_DEV8}/.dev8_ready"

cd "${POINTWORLD_ROOT}"
export PYTHONPATH="${ADIF_CODE_ROOT}:${POINTWORLD_ROOT}:${PYTHONPATH:-}"
export WANDB_MODE=disabled

run_e1_v3() {
  local det_var="$1"
  local unfreeze="$2"
  local lr="$3"
  local steps="$4"
  local wds="$5"
  local tag="$6"
  local stage="e1_deterministic"
  local extra_flags=""
  if [ "${unfreeze}" = "true" ]; then
    stage="e4_joint"
    extra_flags="--unfreeze_last_ptv3_dec=true --lambda_prob_in_e4=0.0"
  fi
  local name="${tag}_${det_var}_s42"
  echo "=================================================================="
  echo "[V3 $(date +%H:%M:%S)] Training ${name} (stage=${stage}, unfreeze=${unfreeze}, lr=${lr}, steps=${steps})"
  echo "=================================================================="
  CUDA_VISIBLE_DEVICES=0 "${PY}" "${ADIF_CODE_ROOT}/train_adif.py" \
    --pointworld_root="${POINTWORLD_ROOT}" \
    --model_path="${PW_CKPT}" \
    --domains=behavior \
    --data_dirs="${wds}" \
    --norm_stats_path="stats/droid_behavior" \
    --distributed=false \
    --batch_size=16 \
    --base_lr="${lr}" \
    --max_train_steps="${steps}" \
    --eval_freq=500 \
    --num_eval_batches=50 \
    --seed=42 \
    --log_dir="${LOG_V3}" \
    --exp_name="${name}" \
    --adif_stage="${stage}" \
    --det_variant="${det_var}" \
    --stoch_variant=none \
    ${extra_flags} || { echo "[WARN] Train failed for ${name}"; return 0; }

  local best_ckpt="${LOG_V3}/${name}_adif_head_best.pt"
  [ -f "${best_ckpt}" ] || best_ckpt="${LOG_V3}/${name}_adif_head_last.pt"
  echo "[V3 Eval $(date +%H:%M:%S)] Evaluating ${name}..."
  CUDA_VISIBLE_DEVICES=0 "${PY}" "${ADIF_CODE_ROOT}/eval_adif.py" \
    --pointworld_root="${POINTWORLD_ROOT}" \
    --model_path="${PW_CKPT}" \
    --adif_ckpt="${best_ckpt}" \
    --domains=behavior \
    --data_dirs="${wds}" \
    --norm_stats_path="stats/droid_behavior" \
    --batch_size=8 \
    --eval_num_batches=100 \
    --adif_stage="${stage}" \
    --det_variant="${det_var}" \
    --stoch_variant=none \
    --unfreeze_last_ptv3_dec="${unfreeze}" \
    --log_dir="${LOG_V3}" \
    --exp_name="eval_${name}" || true
}

# Stage 1A: 100% Frozen Backbone + V3 Moving-Focused OHEM Loss (1500 steps)
run_e1_v3 "adif_det"     "false" "1e-4" "1500" "${WDS_T0}" "v3_frozen"
run_e1_v3 "se3_grouping" "false" "1e-4" "1500" "${WDS_T0}" "v3_frozen"
run_e1_v3 "residual_mlp" "false" "1e-4" "1500" "${WDS_T0}" "v3_frozen"

# Stage 1B: Last-Block PTv3 Decoder Adaptation + ADiF vs Residual MLP (1500 steps, lr=5e-5)
run_e1_v3 "adif_det"     "true"  "5e-5" "1500" "${WDS_T0}" "v3_lastdec"
run_e1_v3 "residual_mlp" "true"  "5e-5" "1500" "${WDS_T0}" "v3_lastdec"

# Stage 2: V3 CE-ASC Probabilistic Showdown (lambda_vs=5.0, un-damped g_eff)
DET_CKPT="${LOG_V3}/v3_frozen_adif_det_s42_adif_head_best.pt"
[ -f "${DET_CKPT}" ] || DET_CKPT="${LOG_V3}/v3_frozen_adif_det_s42_adif_head_last.pt"
if [ -f "${DET_CKPT}" ]; then
  for sv in ce_asc global_latent low_rank heteroscedastic_point; do
    name="v3_e2_${sv}_s42"
    echo "=================================================================="
    echo "[V3 E2/E3 $(date +%H:%M:%S)] Training ${name} (1000 steps, lambda_vs=5.0)"
    echo "=================================================================="
    CUDA_VISIBLE_DEVICES=0 "${PY}" "${ADIF_CODE_ROOT}/train_adif.py" \
      --pointworld_root="${POINTWORLD_ROOT}" \
      --model_path="${PW_CKPT}" \
      --det_head_ckpt="${DET_CKPT}" \
      --domains=behavior \
      --data_dirs="${WDS_T0}" \
      --norm_stats_path="stats/droid_behavior" \
      --distributed=false \
      --batch_size=8 \
      --base_lr=3e-4 \
      --max_train_steps=1000 \
      --eval_freq=500 \
      --num_eval_batches=30 \
      --seed=42 \
      --log_dir="${LOG_V3}" \
      --exp_name="${name}" \
      --adif_stage=e2_e3_stochastic \
      --det_variant=adif_det \
      --stoch_variant="${sv}" \
      --lambda_vs=5.0 \
      --num_train_samples=6 \
      --num_eval_samples=16 || continue

    best_e2="${LOG_V3}/${name}_adif_head_best.pt"
    [ -f "${best_e2}" ] || best_e2="${LOG_V3}/${name}_adif_head_last.pt"
    CUDA_VISIBLE_DEVICES=0 "${PY}" "${ADIF_CODE_ROOT}/eval_adif.py" \
      --pointworld_root="${POINTWORLD_ROOT}" \
      --model_path="${PW_CKPT}" \
      --adif_ckpt="${best_e2}" \
      --domains=behavior \
      --data_dirs="${WDS_T0}" \
      --norm_stats_path="stats/droid_behavior" \
      --batch_size=4 \
      --eval_num_batches=153 \
      --adif_stage=e2_e3_stochastic \
      --det_variant=adif_det \
      --stoch_variant="${sv}" \
      --num_eval_samples=16 \
      --log_dir="${LOG_V3}" \
      --exp_name="eval_${name}" || true
  done
fi

# Stage 3: Full 8-Task Dev-8 E0 + V3 E1 Showdown (once .dev8_ready exists)
if [ -f "${DEV8_DONE_FLAG}" ]; then
  echo "=================================================================="
  echo "[Dev-8 E0 $(date +%H:%M:%S)] Running Frozen PointWorld-Large on Dev-8"
  echo "=================================================================="
  CUDA_VISIBLE_DEVICES=0 "${PY}" "${ADIF_CODE_ROOT}/diagnose_e0.py" \
    --pointworld_root="${POINTWORLD_ROOT}" \
    --model_path="${PW_CKPT}" \
    --domains=behavior \
    --data_dirs="${WDS_DEV8}" \
    --norm_stats_path="stats/droid_behavior" \
    --batch_size=8 \
    --eval_num_batches=200 \
    --log_dir="${LOG_V3}" \
    --exp_name="e0_dev8_official_large" || true

  run_e1_v3 "adif_det"     "false" "1e-4" "2000" "${WDS_DEV8}" "v3_dev8_frozen"
  run_e1_v3 "se3_grouping" "false" "1e-4" "2000" "${WDS_DEV8}" "v3_dev8_frozen"
  run_e1_v3 "residual_mlp" "false" "1e-4" "2000" "${WDS_DEV8}" "v3_dev8_frozen"
fi

echo "=== [V3 ICCV GPU 0 QUEUE COMPLETE $(date +%H:%M:%S)] ==="
