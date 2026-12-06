#!/usr/bin/env bash
# ==============================================================================
# Single-GPU (GPU 0, 144GB H200 NVL) E0 Official Baseline + E1 Deterministic Showdown
# Priority: Prove ADiF-Det beats PointWorld, Residual MLP, and SE(3) Grouping on
# BEHAVIOR Moving-point L2 (-10% to -15% target) without degrading Static-point L2!
# ==============================================================================
set -euo pipefail
source /root/siton-data-95873922dc054c44bdb7101cec2c70bb/3D/adif/code/ADiF/scripts/env_h200_paths.sh

PY="${ADIF_PERSIST_ROOT}/envs/pw_venv/bin/python"
PW_CKPT="${ADIF_PERSIST_ROOT}/checkpoints/PointWorld_models/large-droid+behavior/model-best.pt"
WDS_DIR="${WDS_DIR:-${ADIF_WDS_ROOT}/behavior_t0_wds}"
NORM_DIR="stats/droid_behavior"
LOG_ROOT="${ADIF_PERSIST_ROOT}/logs/gpu0_e0_e1"
STEPS="${MAX_STEPS:-2000}"
BATCH="${BATCH_SIZE:-16}"
SEED="${SEED:-42}"

mkdir -p "${LOG_ROOT}"
cd "${POINTWORLD_ROOT}"
export PYTHONPATH="${ADIF_CODE_ROOT}:${POINTWORLD_ROOT}:${PYTHONPATH:-}"
export WANDB_MODE=disabled

if [ "${RUN_E0:-1}" = "1" ]; then
  echo "=================================================================="
  echo "[E0] Running Frozen Official PointWorld-Large Diagnosis on GPU 0"
  echo "=================================================================="
  CUDA_VISIBLE_DEVICES=0 "${PY}" "${ADIF_CODE_ROOT}/diagnose_e0.py" \
    --pointworld_root="${POINTWORLD_ROOT}" \
    --model_path="${PW_CKPT}" \
    --domains=behavior \
    --data_dirs="${WDS_DIR}" \
    --norm_stats_path="${NORM_DIR}" \
    --batch_size=8 \
    --eval_num_batches=100 \
    --log_dir="${LOG_ROOT}" \
    --exp_name="e0_official_large"
fi

run_e1_variant() {
  local det_var="$1"
  local name="e1_${det_var}_s${SEED}"
  echo "=================================================================="
  echo "[E1] Training ${name} on GPU 0 (steps=${STEPS}, bs=${BATCH})"
  echo "=================================================================="
  CUDA_VISIBLE_DEVICES=0 "${PY}" "${ADIF_CODE_ROOT}/train_adif.py" \
    --pointworld_root="${POINTWORLD_ROOT}" \
    --model_path="${PW_CKPT}" \
    --domains=behavior \
    --data_dirs="${WDS_DIR}" \
    --norm_stats_path="${NORM_DIR}" \
    --distributed=false \
    --batch_size="${BATCH}" \
    --base_lr=3e-4 \
    --max_train_steps="${STEPS}" \
    --eval_freq=250 \
    --num_eval_batches=50 \
    --seed="${SEED}" \
    --log_dir="${LOG_ROOT}" \
    --exp_name="${name}" \
    --adif_stage=e1_deterministic \
    --det_variant="${det_var}" \
    --stoch_variant=none

  echo "[E1 Eval] Evaluating best checkpoint for ${name}..."
  CUDA_VISIBLE_DEVICES=0 "${PY}" "${ADIF_CODE_ROOT}/eval_adif.py" \
    --pointworld_root="${POINTWORLD_ROOT}" \
    --model_path="${PW_CKPT}" \
    --adif_ckpt="${LOG_ROOT}/${name}_adif_head_best.pt" \
    --domains=behavior \
    --data_dirs="${WDS_DIR}" \
    --norm_stats_path="${NORM_DIR}" \
    --batch_size=8 \
    --eval_num_batches=100 \
    --adif_stage=e1_deterministic \
    --det_variant="${det_var}" \
    --stoch_variant=none \
    --log_dir="${LOG_ROOT}" \
    --exp_name="eval_${name}"
}

run_e1_variant "adif_det"
run_e1_variant "residual_mlp"
run_e1_variant "se3_grouping"
run_e1_variant "odf_static_graph"

echo "=== [GPU 0 E0 + E1 COMPLETE] Results under ${LOG_ROOT} ==="
