#!/usr/bin/env bash
# ==============================================================================
# V4 ICCV GPU 0 Breakthrough Queue
#   Stage 1 (~38 min): Last-Dec PTv3 Adaptation (adif_det vs se3_grouping vs residual_mlp) on t0
#   Stage 2 (~82 min): Full 8-Task `behavior_dev8_wds` (275k clips) E0 Baseline + Last-Dec E1 Showdown
# ==============================================================================
set -uo pipefail
source /root/siton-data-95873922dc054c44bdb7101cec2c70bb/3D/adif/code/ADiF/scripts/env_h200_paths.sh

PY="${ADIF_PERSIST_ROOT}/envs/pw_venv/bin/python"
PW_CKPT="${ADIF_PERSIST_ROOT}/checkpoints/PointWorld_models/large-droid+behavior/model-best.pt"
WDS_T0="${ADIF_WDS_ROOT}/behavior_t0_wds"
WDS_DEV8="${ADIF_WDS_ROOT}/behavior_dev8_wds"
LOG_V4="${ADIF_PERSIST_ROOT}/logs/gpu0_v4_iccv"
mkdir -p "${LOG_V4}"

cd "${POINTWORLD_ROOT}"
export PYTHONPATH="${ADIF_CODE_ROOT}:${POINTWORLD_ROOT}:${PYTHONPATH:-}"
export WANDB_MODE=disabled

run_v4_lastdec() {
  local det_var="$1"
  local steps="$2"
  local wds="$3"
  local eval_b="$4"
  local tag="$5"
  local name="${tag}_${det_var}_s42"
  echo "=================================================================="
  echo "[V4 $(date +%H:%M:%S)] Training ${name} (last_dec=true, lr=5e-5, steps=${steps})"
  echo "=================================================================="
  CUDA_VISIBLE_DEVICES=0 "${PY}" "${ADIF_CODE_ROOT}/train_adif.py" \
    --pointworld_root="${POINTWORLD_ROOT}" \
    --model_path="${PW_CKPT}" \
    --domains=behavior \
    --data_dirs="${wds}" \
    --norm_stats_path="stats/droid_behavior" \
    --distributed=false \
    --batch_size=16 \
    --base_lr=5e-5 \
    --max_train_steps="${steps}" \
    --eval_freq=500 \
    --num_eval_batches=50 \
    --seed=42 \
    --log_dir="${LOG_V4}" \
    --exp_name="${name}" \
    --adif_stage=e1_deterministic \
    --det_variant="${det_var}" \
    --stoch_variant=none \
    --unfreeze_last_ptv3_dec=true || { echo "[WARN] Train failed for ${name}"; return 0; }

  local best_ckpt="${LOG_V4}/${name}_adif_head_best.pt"
  [ -f "${best_ckpt}" ] || best_ckpt="${LOG_V4}/${name}_adif_head_last.pt"
  echo "[V4 Eval $(date +%H:%M:%S)] Evaluating ${name}..."
  CUDA_VISIBLE_DEVICES=0 "${PY}" "${ADIF_CODE_ROOT}/eval_adif.py" \
    --pointworld_root="${POINTWORLD_ROOT}" \
    --model_path="${PW_CKPT}" \
    --adif_ckpt="${best_ckpt}" \
    --domains=behavior \
    --data_dirs="${wds}" \
    --norm_stats_path="stats/droid_behavior" \
    --batch_size=8 \
    --eval_num_batches="${eval_b}" \
    --adif_stage=e1_deterministic \
    --det_variant="${det_var}" \
    --stoch_variant=none \
    --unfreeze_last_ptv3_dec=true \
    --log_dir="${LOG_V4}" \
    --exp_name="eval_${name}" || true
}

# Stage 1: t0 Last-Dec Showdown (1500 steps each, full 612-clip eval)
run_v4_lastdec "adif_det"     "1500" "${WDS_T0}" "100" "v4_t0_lastdec"
run_v4_lastdec "se3_grouping" "1500" "${WDS_T0}" "100" "v4_t0_lastdec"
run_v4_lastdec "residual_mlp" "1500" "${WDS_T0}" "100" "v4_t0_lastdec"

# Stage 2: Full 8-Task Dev-8 E0 Baseline (skip if already done) + Scaled Last-Dec Showdown
if [ ! -f "${LOG_V4}/e0_dev8_official_large/e0_diagnosis_report.json" ]; then
  echo "=================================================================="
  echo "[V4 Dev-8 E0 $(date +%H:%M:%S)] Frozen Official PointWorld-Large on Dev-8 (2000 test clips)"
  echo "=================================================================="
  CUDA_VISIBLE_DEVICES=0 "${PY}" "${ADIF_CODE_ROOT}/diagnose_e0.py" \
    --pointworld_root="${POINTWORLD_ROOT}" \
    --model_path="${PW_CKPT}" \
    --domains=behavior \
    --data_dirs="${WDS_DEV8}" \
    --norm_stats_path="stats/droid_behavior" \
    --batch_size=8 \
    --eval_num_batches=250 \
    --log_dir="${LOG_V4}" \
    --exp_name="e0_dev8_official_large" || true
fi

run_v4_lastdec "adif_det"     "2500" "${WDS_DEV8}" "250" "v4_dev8_lastdec"
run_v4_lastdec "residual_mlp" "2500" "${WDS_DEV8}" "250" "v4_dev8_lastdec"
run_v4_lastdec "se3_grouping" "2500" "${WDS_DEV8}" "250" "v4_dev8_lastdec"

echo "=== [V4 ICCV GPU 0 QUEUE COMPLETE $(date +%H:%M:%S)] ==="
