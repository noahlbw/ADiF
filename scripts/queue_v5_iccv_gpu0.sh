#!/usr/bin/env bash
# ==============================================================================
# V5 ICCV GPU 0 Queue (Full 8-Task Dev-8 Ablation + 5k Scaling + Dev-8 CE-ASC)
#   0. Wait cleanly (zombie-safe!) for PID 954712 (v4_dev8_lastdec_se3_grouping)
#   1. Exact Apple-to-Apple Dev-8 E0 Baseline via eval_adif.py (2000 test clips)
#   2. Dev-8 Ablations (2500 steps, lr=5e-5, post-CPE last-block):
#        - none (Last-Block-Only ablation)
#        - residual_mlp (clean rerun)
#        - odf_static_graph (TAG-Graph ablation)
#   3. Dev-8 Scaled ADiF-Det (5000 steps, push toward -15% Moving L2!)
#   4. Dev-8 E2/E3 CE-ASC vs Global Latent vs Low-Rank vs Heteroscedastic Point
# ==============================================================================
set -uo pipefail
source /root/siton-data-95873922dc054c44bdb7101cec2c70bb/3D/adif/code/ADiF/scripts/env_h200_paths.sh

PY="${ADIF_PERSIST_ROOT}/envs/pw_venv/bin/python"
PW_CKPT="${ADIF_PERSIST_ROOT}/checkpoints/PointWorld_models/large-droid+behavior/model-best.pt"
WDS_DEV8="${ADIF_WDS_ROOT}/behavior_dev8_wds"
LOG_V5="${ADIF_PERSIST_ROOT}/logs/gpu0_v5_dev8_iccv"
mkdir -p "${LOG_V5}"

WAIT_PID="${1:-954712}"
echo "[V5 Queue $(date +%H:%M:%S)] Waiting cleanly for PID=${WAIT_PID}..."
while ps -p "${WAIT_PID}" -o stat= 2>/dev/null | grep -vq '^Z'; do
  sleep 20
done
echo "[V5 Queue $(date +%H:%M:%S)] PID=${WAIT_PID} finished! Starting V5 Dev-8 ICCV Suite..."

cd "${POINTWORLD_ROOT}"
export PYTHONPATH="${ADIF_CODE_ROOT}:${POINTWORLD_ROOT}:${PYTHONPATH:-}"
export WANDB_MODE=disabled

# 1. Exact Apple-to-Apple Dev-8 E0 Official Baseline via eval_adif.py (250 batches = 2000 test clips)
echo "=================================================================="
echo "[V5 E0 $(date +%H:%M:%S)] Exact eval_adif.py E0 Frozen PointWorld-Large on Dev-8"
echo "=================================================================="
CUDA_VISIBLE_DEVICES=0 "${PY}" "${ADIF_CODE_ROOT}/eval_adif.py" \
  --pointworld_root="${POINTWORLD_ROOT}" \
  --model_path="${PW_CKPT}" \
  --domains=behavior \
  --data_dirs="${WDS_DEV8}" \
  --norm_stats_path="stats/droid_behavior" \
  --batch_size=8 \
  --eval_num_batches=250 \
  --adif_stage=e0_frozen_pw \
  --det_variant=none \
  --stoch_variant=none \
  --log_dir="${LOG_V5}" \
  --exp_name="eval_e0_dev8_frozen_pw" || true

run_dev8_v5() {
  local det_var="$1"
  local steps="$2"
  local seed="$3"
  local name="v5_dev8_${det_var}_${steps}st_s${seed}"
  echo "=================================================================="
  echo "[V5 Dev-8 $(date +%H:%M:%S)] Training ${name} (last_dec=true, lr=5e-5, steps=${steps})"
  echo "=================================================================="
  CUDA_VISIBLE_DEVICES=0 "${PY}" "${ADIF_CODE_ROOT}/train_adif.py" \
    --pointworld_root="${POINTWORLD_ROOT}" \
    --model_path="${PW_CKPT}" \
    --domains=behavior \
    --data_dirs="${WDS_DEV8}" \
    --norm_stats_path="stats/droid_behavior" \
    --distributed=false \
    --batch_size=16 \
    --base_lr=5e-5 \
    --max_train_steps="${steps}" \
    --eval_freq=500 \
    --num_eval_batches=50 \
    --seed="${seed}" \
    --log_dir="${LOG_V5}" \
    --exp_name="${name}" \
    --adif_stage=e1_deterministic \
    --det_variant="${det_var}" \
    --stoch_variant=none \
    --unfreeze_last_ptv3_dec=true || { echo "[WARN] Train failed for ${name}"; return 0; }

  local best_ckpt="${LOG_V5}/${name}_adif_head_best.pt"
  [ -f "${best_ckpt}" ] || best_ckpt="${LOG_V5}/${name}_adif_head_last.pt"
  echo "[V5 Dev-8 Eval $(date +%H:%M:%S)] Evaluating ${name} (2000 test clips)..."
  CUDA_VISIBLE_DEVICES=0 "${PY}" "${ADIF_CODE_ROOT}/eval_adif.py" \
    --pointworld_root="${POINTWORLD_ROOT}" \
    --model_path="${PW_CKPT}" \
    --adif_ckpt="${best_ckpt}" \
    --domains=behavior \
    --data_dirs="${WDS_DEV8}" \
    --norm_stats_path="stats/droid_behavior" \
    --batch_size=8 \
    --eval_num_batches=250 \
    --adif_stage=e1_deterministic \
    --det_variant="${det_var}" \
    --stoch_variant=none \
    --unfreeze_last_ptv3_dec=true \
    --log_dir="${LOG_V5}" \
    --exp_name="eval_${name}" || true
}

# 2. Dev-8 Ablations (2500 steps each)
run_dev8_v5 "none"             "2500" "42"
run_dev8_v5 "residual_mlp"     "2500" "43"
run_dev8_v5 "odf_static_graph" "2500" "42"

# 3. Dev-8 Scaled ADiF-Det (5000 steps)
run_dev8_v5 "adif_det"         "5000" "42"

# 4. Dev-8 E2/E3 CE-ASC Probabilistic Showdown on top of Best Dev-8 ADiF Center
DET_CKPT="${LOG_V5}/v5_dev8_adif_det_5000st_s42_adif_head_best.pt"
[ -f "${DET_CKPT}" ] || DET_CKPT="${ADIF_PERSIST_ROOT}/logs/gpu0_v4_iccv/v4_dev8_lastdec_adif_det_s42_adif_head_best.pt"
if [ -f "${DET_CKPT}" ]; then
  for sv in ce_asc global_latent low_rank heteroscedastic_point; do
    name="v5_dev8_e2_${sv}_s42"
    echo "=================================================================="
    echo "[V5 Dev-8 E2/E3 $(date +%H:%M:%S)] Training ${name} (1000 steps, lambda_vs=5.0)"
    echo "=================================================================="
    CUDA_VISIBLE_DEVICES=0 "${PY}" "${ADIF_CODE_ROOT}/train_adif.py" \
      --pointworld_root="${POINTWORLD_ROOT}" \
      --model_path="${PW_CKPT}" \
      --det_head_ckpt="${DET_CKPT}" \
      --domains=behavior \
      --data_dirs="${WDS_DEV8}" \
      --norm_stats_path="stats/droid_behavior" \
      --distributed=false \
      --batch_size=8 \
      --base_lr=3e-4 \
      --max_train_steps=1000 \
      --eval_freq=500 \
      --num_eval_batches=30 \
      --seed=42 \
      --log_dir="${LOG_V5}" \
      --exp_name="${name}" \
      --adif_stage=e2_e3_stochastic \
      --det_variant=adif_det \
      --stoch_variant="${sv}" \
      --unfreeze_last_ptv3_dec=true \
      --lambda_vs=5.0 \
      --num_train_samples=6 \
      --num_eval_samples=16 || continue

    best_e2="${LOG_V5}/${name}_adif_head_best.pt"
    [ -f "${best_e2}" ] || best_e2="${LOG_V5}/${name}_adif_head_last.pt"
    CUDA_VISIBLE_DEVICES=0 "${PY}" "${ADIF_CODE_ROOT}/eval_adif.py" \
      --pointworld_root="${POINTWORLD_ROOT}" \
      --model_path="${PW_CKPT}" \
      --adif_ckpt="${best_e2}" \
      --domains=behavior \
      --data_dirs="${WDS_DEV8}" \
      --norm_stats_path="stats/droid_behavior" \
      --batch_size=4 \
      --eval_num_batches=150 \
      --adif_stage=e2_e3_stochastic \
      --det_variant=adif_det \
      --stoch_variant="${sv}" \
      --unfreeze_last_ptv3_dec=true \
      --num_eval_samples=16 \
      --log_dir="${LOG_V5}" \
      --exp_name="eval_${name}" || true
  done
fi

echo "=== [V5 DEV-8 ICCV QUEUE COMPLETE $(date +%H:%M:%S)] ==="
